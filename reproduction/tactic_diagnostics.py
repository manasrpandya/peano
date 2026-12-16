#!/usr/bin/env python3
"""Diagnostics on the ORIGINAL tactic-induction algorithm (no modification of the method).

Motivating questions for the planned extensions:
 (1) Signature-based grouping: `Tactic.generalize` returns None unless both slices have the
     same length and identical arrow sequence. How many of the O(N^2) pairs evaluated by
     `induce_tactics` can possibly yield an LGG? What would grouping save, and does it yield
     exactly the same LGG set (semantics preserved)?
 (2) Compute-aware induction: how costly are induced tactics to execute (wall time,
     number of traces = branching) compared with base axioms, relative to the compression
     they buy?

Usage: .venv/bin/python reproduction/tactic_diagnostics.py --run reproduction/runs/pilot_R2 \
           --iteration 5 [--max-slices 3000] --out reproduction/results/diagnostics
"""
import argparse
import collections
import json
import os
import pickle
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))

from domain import make_domain  # noqa: E402
from solution import Solution  # noqa: E402
from tactics import Tactic  # noqa: E402

DOMAINS = ['subst-eval', 'comb-like', 'one-step-add-eq', 'one-step-mul-eq', 'two-step-eq']


def slices_of(episodes):
    'Exactly the slice construction of tactics.induce_tactics.'
    out = []
    for i, e in enumerate(episodes):
        arrows, arguments = e.actions[::2], e.arguments[1::2]
        for start in range(len(arrows) - 1):
            for length in range(2, len(arrows) - start + 1):
                t = Tactic.from_solution_slice(f't_{i}_{start}_{length}', start,
                                               arrows[start:start + length],
                                               arguments[start:start + length], True)
                if t.is_connected():
                    out.append(t)
    return out


def pairwise_lggs(slices):
    lggs, calls = [], 0
    for i, t1 in enumerate(slices):
        for t2 in slices[i + 1:]:
            calls += 1
            g = t1.generalize(t2, t1.name)
            if g is not None:
                lggs.append(g)
    return lggs, calls


def grouped_lggs(slices):
    groups = collections.defaultdict(list)
    for t in slices:
        groups[tuple(s.arrows for s in t.steps)].append(t)
    lggs, calls = [], 0
    for g in groups.values():
        l, c = pairwise_lggs(g)
        lggs += l
        calls += c
    return lggs, calls, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--iteration', type=int, required=True)
    ap.add_argument('--max-slices', type=int, default=3000,
                    help='use the LAST k slices (original keeps the last 10^4)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    eps = pickle.load(open(os.path.join(args.run, f'episodes-{args.iteration}.pkl'), 'rb'))
    succ = [e for e in eps if e.success]
    res = {'run': args.run, 'iteration': args.iteration, 'episodes': len(eps),
           'successful': len(succ),
           'solution_steps_mean': statistics.mean(len(e.actions) // 2 for e in succ) if succ else None}

    sl = slices_of(succ)
    res['slices_total'] = len(sl)
    sl = sl[-args.max_slices:]
    res['slices_used'] = len(sl)

    t0 = time.time()
    lggs_a, calls_a = pairwise_lggs(sl)
    res['pairwise_seconds'] = time.time() - t0
    res['pairwise_calls'] = calls_a
    res['pairwise_nonnull_lggs'] = len(lggs_a)

    t0 = time.time()
    lggs_b, calls_b, groups = grouped_lggs(sl)
    res['grouped_seconds'] = time.time() - t0
    res['grouped_calls'] = calls_b
    res['n_signature_groups'] = len(groups)
    res['largest_group'] = max(map(len, groups.values())) if groups else 0
    res['fraction_pairs_that_can_generalize'] = calls_b / max(1, calls_a)
    res['same_unique_lgg_set'] = set(lggs_a) == set(lggs_b) and len(lggs_a) == len(lggs_b)
    res['unique_lggs'] = len(set(lggs_a))

    # Occurrence counting (second O(lggs x slices) loop of the original).
    uniq = list(set(lggs_a))[:500]
    t0 = time.time()
    for t in uniq:
        sum(1 for s in sl if t.is_generalization_of(s)[0])
    res['occurrence_count_seconds_per_lgg'] = (time.time() - t0) / max(1, len(uniq))

    # Tactic execution cost (direction 2).
    tp = os.path.join(args.run, f'tactics-{args.iteration}.pkl')
    tactics = pickle.load(open(tp, 'rb')) if os.path.exists(tp) else []
    exec_stats = {}
    for dname in DOMAINS:
        d = make_domain(dname, tactics)
        probs = [d.generate_derivation(s) for s in range(20)]
        for name in ['eval', 'rewrite'] + [t.name for t in tactics]:
            times, branches = [], []
            for p in probs:
                sol = Solution.from_problem(p)
                arrows = {a.value: a for a in sol.successors(d)}
                if name not in arrows:
                    continue
                s2 = sol.push_action(arrows[name], d)
                t0 = time.time()
                outs = s2.successors(d)
                times.append(time.time() - t0)
                branches.append(len(outs))
            if times:
                st = exec_stats.setdefault(name, {'ms': [], 'branching': []})
                st['ms'] += [1000 * x for x in times]
                st['branching'] += branches
    res['execution'] = {k: {'mean_ms': statistics.mean(v['ms']),
                            'mean_branching': statistics.mean(v['branching']),
                            'n': len(v['ms'])} for k, v in exec_stats.items()}
    res['tactics'] = [{'name': t.name, 'steps': t.number_of_steps,
                       'params': t.number_of_parameters, 'text': str(t)} for t in tactics]
    out = os.path.join(args.out, f'diagnostics-{os.path.basename(args.run)}-it{args.iteration}.json')
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('tactics',)}, indent=1))


if __name__ == '__main__':
    main()
