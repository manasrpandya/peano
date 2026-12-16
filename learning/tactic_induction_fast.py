#!/usr/bin/env python3
"""Exact, signature-grouped tactic induction (research extension; upstream `tactics.py` untouched).

`tactics.induce_tactics` (upstream) does three quadratic things:

  1. LGG generation: `t1.generalize(t2)` for every ordered pair i < j of solution slices.
  2. Scoring: for every unique LGG, `lgg.is_generalization_of(s)` for every slice s.
  3. Selection: greedy independence filter with `is_comparable_to`.

Exactness argument (read `Tactic.generalize` / `Tactic.is_generalization_of`):

  * `t1.generalize(t2)` returns None  <=>  len(t1.steps) != len(t2.steps) or some step has
    `s1.arrows != s2.arrows`. Otherwise it always returns a tactic: argument unification
    cannot fail, and result names are index-based (`?i`) in every slice, so the assertion
    holds. Hence the *arrow signature* `tuple(s.arrows for s in steps)` is a necessary and
    sufficient condition, and comparing only pairs inside a signature group yields exactly
    the same non-None LGGs. We visit, for each i, the members j > i of i's group in
    increasing j, so the LGG *list* is produced in exactly the original order (same
    insertion order into the dedup `set`, hence the same iteration order and tie-breaking).

  * `g.is_generalization_of(s)` requires equal length and `set(g_k.arrows) <= set(s_k.arrows)`
    for every step k. Slices built by `from_solution_slice` have exactly one arrow per step,
    and every arrow set is non-empty, so for slices this is equivalent to signature equality
    *when g's steps are single-arrow too*. LGGs inherit `s1.arrows` (single arrow) from
    slices, so occurrence counting can be restricted to the LGG's signature group.
    If any step ever has several arrows (not produced by upstream code), we fall back to the
    general superset test over all groups of the same length, so the result stays exact.

  * Everything downstream (existing-tactic filter, `make_recursive`, stable sort by the
    original score, greedy selection, `min_score`) is executed by the same code as upstream.

Optional, *not* order-exact: `dedup_slices=True` additionally collapses identical slices
(same steps, different names) before pairing. It yields the same set of unique LGGs and the
same occurrence counts, but the insertion order into the set may differ, so ties in the
final sort could be broken differently. Reported separately in the benchmark.
"""
from collections import defaultdict
import time
from typing import Optional

from tactics import Tactic, MAX_SLICES


def signature(t: Tactic):
    return tuple(s.arrows for s in t.steps)


def build_slices(episodes):
    'Identical to the slice construction in tactics.induce_tactics.'
    episodes = [e for e in episodes if e.success]
    out = []
    for i, e in enumerate(episodes):
        arrows, arguments = e.actions[::2], e.arguments[1::2]
        for start in range(len(arrows) - 1):
            for length in range(2, len(arrows) - start + 1):
                t = Tactic.from_solution_slice(f't_{i}_{start}_{length}', start,
                                               arrows[start:start+length],
                                               arguments[start:start+length],
                                               True)
                if t.is_connected():
                    out.append(t)
    if len(out) > MAX_SLICES:
        out = out[-MAX_SLICES:]
    return out


def lggs_original(slices, stats=None):
    lggs = []
    calls = 0
    for i, t1 in enumerate(slices):
        for t2 in slices[i+1:]:
            calls += 1
            lgg = t1.generalize(t2, t1.name)
            if lgg is not None:
                lggs.append(lgg)
    if stats is not None:
        stats['generalize_calls'] = calls
        stats['nonnull_lggs'] = len(lggs)
    return lggs


def lggs_grouped(slices, stats=None):
    groups = defaultdict(list)
    sigs = []
    for i, t in enumerate(slices):
        sg = signature(t)
        sigs.append(sg)
        groups[sg].append(i)
    pos_in_group = {}
    for sg, idx in groups.items():
        for p, i in enumerate(idx):
            pos_in_group[i] = p
    lggs = []
    calls = 0
    for i, t1 in enumerate(slices):
        g = groups[sigs[i]]
        for j in g[pos_in_group[i] + 1:]:
            calls += 1
            lgg = t1.generalize(slices[j], t1.name)
            # By the exactness argument this is never None; keep the check anyway.
            if lgg is not None:
                lggs.append(lgg)
    if stats is not None:
        stats['generalize_calls'] = calls
        stats['nonnull_lggs'] = len(lggs)
        stats['n_groups'] = len(groups)
        stats['largest_group'] = max((len(v) for v in groups.values()), default=0)
    return lggs, groups


def _count_occurrences(t, slices, groups, by_len):
    if all(len(s.arrows) == 1 for s in t.steps):
        cand = groups.get(signature(t), ())
    else:  # general (never produced by upstream code): superset test on same-length groups
        cand = [i for sg in by_len.get(len(t.steps), ()) for i in groups[sg]]
    return sum(1 for i in cand if t.is_generalization_of(slices[i])[0])


def score_and_select(lggs, slices, max_n, min_score, existing_tactics, induce_loops,
                     occurrence_fn, verbose=False):
    'Upstream scoring/selection code, with a pluggable occurrence counter.'
    scored_lggs = []
    for t in lggs:
        if any(map(lambda e_t: e_t.is_comparable_to(t), existing_tactics)):
            continue
        occurrences = occurrence_fn(t)
        if induce_loops and t.potentially_recursive_step(existing_tactics) is not None:
            t = t.make_recursive(existing_tactics)
        scored_lggs.append((t, occurrences))

    scored_lggs.sort(key=(lambda ts: ts[1] * ((ts[0].number_of_steps) - 1) /
                          max(1, ts[0].number_of_parameters)), reverse=True)

    candidates = []
    total_score = 0
    for i in range(len(scored_lggs)):
        is_independent = True
        for t, _s in candidates:
            if t.is_comparable_to(scored_lggs[i][0]):
                is_independent = False
                break
        if is_independent:
            candidates.append(scored_lggs[i])
            total_score += scored_lggs[i][1]

    induced = []
    for t, s in candidates:
        if len(induced) == max_n:
            break
        if verbose:
            print(f'=== Score {s} / {s / total_score}\n', t, '\n', sep='')
        if s >= min_score:
            induced.append(t)
    return induced, scored_lggs, candidates


def induce_tactics_grouped(episodes, max_n: int, min_score: float,
                           existing_tactics: list = [], induce_loops: bool = False,
                           stats: Optional[dict] = None, dedup_slices: bool = False):
    'Drop-in replacement for tactics.induce_tactics with identical output.'
    st = stats if stats is not None else {}
    t0 = time.perf_counter()
    slices = build_slices(episodes)
    st['n_slices'] = len(slices)
    t1 = time.perf_counter()
    if dedup_slices:
        lggs, occ = _dedup_lggs_exact(slices, st)
    else:
        lggs, _ = lggs_grouped(slices, st)
        # groups over ALL slices for occurrence counting (multiplicities matter)
        groups = defaultdict(list)
        for i, t in enumerate(slices):
            groups[signature(t)].append(i)
        by_len = defaultdict(list)
        for sg in groups:
            by_len[len(sg)].append(sg)
        calls = [0]

        def occ(t):
            calls[0] += len(groups.get(signature(t), ()))
            return _count_occurrences(t, slices, groups, by_len)
        st['_occ_calls'] = calls
    t2 = time.perf_counter()
    lggs = list(set(lggs))
    st['unique_lggs'] = len(lggs)
    induced, scored, cands = score_and_select(lggs, slices, max_n, min_score,
                                              existing_tactics, induce_loops, occ)
    t3 = time.perf_counter()
    st.update({'occurrence_calls': st.pop('_occ_calls')[0], 'seconds_slices': t1 - t0,
               'seconds_lgg': t2 - t1, 'seconds_score_select': t3 - t2,
               'seconds_total': t3 - t0, 'n_candidates': len(cands)})
    st['_scored'] = scored
    return induced


def _dedup_lggs_exact(slices, st):
    '''LGGs over classes of identical slices, emitted in the order in which upstream would
    first produce each of them, plus a multiplicity-weighted occurrence counter.

    Order argument: inserting an element equal to one already in a CPython set leaves the
    table unchanged, and set(list) does not presize, so `list(set(lggs))` depends only on the
    sequence of first occurrences of distinct values. Upstream enumerates pairs (i, j), i < j,
    lexicographically; for classes U != V (first occurrences fU < fV) the first pair is
    (fU, fV), and for U with itself it is (fU, second occurrence of U). We compute one LGG per
    class pair, call generalize with the same argument order (slices[min], slices[other])
    so the LGG keeps the same name, and sort by that first-pair key.
    '''
    first, second, mult, order = {}, {}, {}, []
    for i, s in enumerate(slices):
        k = s.steps
        if k not in first:
            first[k] = i
            mult[k] = 0
            order.append(k)
        elif k not in second:
            second[k] = i
        mult[k] += 1
    st['n_unique_slices'] = len(order)
    groups = defaultdict(list)          # signature -> unique class keys (in first-occurrence order)
    for k in order:
        groups[tuple(x.arrows for x in k)].append(k)
    keyed = []
    calls = 0
    for sg, ks in groups.items():
        for a, ka in enumerate(ks):
            if ka in second:
                calls += 1
                keyed.append(((first[ka], second[ka]), slices[first[ka]].generalize(slices[second[ka]],
                                                                                      slices[first[ka]].name)))
            for kb in ks[a + 1:]:
                calls += 1
                i, j = first[ka], first[kb]   # ka precedes kb in first-occurrence order => i < j
                keyed.append(((i, j), slices[i].generalize(slices[j], slices[i].name)))
    keyed.sort(key=lambda x: x[0])
    st['generalize_calls'] = calls
    st['nonnull_lggs'] = len(keyed)
    st['n_groups'] = len(groups)
    st['largest_group'] = max((len(v) for v in groups.values()), default=0)
    lggs = [g for _, g in keyed]
    calls_occ = [0]
    by_len = defaultdict(list)
    for sg in groups:
        by_len[len(sg)].append(sg)

    def occ(t):
        if all(len(x.arrows) == 1 for x in t.steps):
            cand = groups.get(signature(t), ())
        else:
            cand = [k for sg in by_len.get(len(t.steps), ()) for k in groups[sg]]
        calls_occ[0] += len(cand)
        return sum(mult[k] for k in cand if t.is_generalization_of(slices[first[k]])[0])
    st['_occ_calls'] = calls_occ
    return lggs, occ


def induce_tactics_reference(episodes, max_n: int, min_score: float,
                             existing_tactics: list = [], induce_loops: bool = False,
                             stats: Optional[dict] = None):
    '''Re-statement of upstream induce_tactics with counters (same loops, same order).
    The tests also check it against the untouched upstream function itself.'''
    st = stats if stats is not None else {}
    t0 = time.perf_counter()
    slices = build_slices(episodes)
    st['n_slices'] = len(slices)
    t1 = time.perf_counter()
    lggs = lggs_original(slices, st)
    t2 = time.perf_counter()
    lggs = list(set(lggs))
    st['unique_lggs'] = len(lggs)
    calls = [0]

    def occ(t):
        calls[0] += len(slices)
        return sum(1 for s in slices if t.is_generalization_of(s)[0])
    induced, scored, cands = score_and_select(lggs, slices, max_n, min_score,
                                              existing_tactics, induce_loops, occ)
    t3 = time.perf_counter()
    st.update({'occurrence_calls': calls[0], 'seconds_slices': t1 - t0,
               'seconds_lgg': t2 - t1, 'seconds_score_select': t3 - t2,
               'seconds_total': t3 - t0, 'n_candidates': len(cands)})
    st['_scored'] = scored
    return induced
