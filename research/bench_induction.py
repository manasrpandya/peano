#!/usr/bin/env python3
"""Benchmark: upstream tactic induction vs exact signature-grouped induction.

Part A (replay): reconstructs the exact inputs of every induce_tactics call made by the R2
  pilot run (episodes-(k-1) + this iteration's searcher rollouts rewritten with the tactics
  known at that point) and checks that upstream and grouped select the same tactics as the
  run did (tactic names/bodies in tactics-k.pkl).
Part B (scaling): builds inputs of increasing size from the pool of *real* successful
  episodes of all saved runs (sampled with replacement once the pool is exhausted; a long
  run with accumulate=true repeats many solutions too), and times both implementations,
  each with several repeats. Upstream = the untouched tactics.induce_tactics.

Usage: cd learning && PYTHONHASHSEED=0 ../.venv/bin/python ../research/bench_induction.py \
          --out ../results/induction_bench [--sizes 250 1000 ...] [--repeats 3]
"""
import argparse
import contextlib
import glob
import io
import json
import os
import pickle
import platform
import random
import statistics
import sys
import time
import tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))

import tactics as T  # noqa: E402
import tactic_induction_fast as F  # noqa: E402
from domain import make_domain  # noqa: E402

RUNS = os.path.join(HERE, '..', 'reproduction', 'runs')


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def key(ts):
    return [(t.steps) for t in ts]


def replay(run, out, fname='replay_R2.json'):
    'Part A.'
    res = []
    k = 1
    while os.path.exists(f'{run}/episodes-{k}.pkl'):
        prev = pickle.load(open(f'{run}/episodes-{k-1}.pkl', 'rb'))
        tac_prev = pickle.load(open(f'{run}/tactics-{k-1}.pkl', 'rb'))
        tac_now = pickle.load(open(f'{run}/tactics-{k}.pkl', 'rb'))
        new = []
        for f in sorted(glob.glob(f'{run}/rollouts/it{k}/searcher*.pt')):
            r = pickle.load(open(f, 'rb'))
            for e in r.episodes:
                new.append(T.rewrite_episode_using_tactics(e, make_domain(e.domain, tac_prev), tac_prev))
        episodes = prev + new
        tactics = list(tac_prev)
        calls = []
        for _ in range(3):  # trainer: n_tactics=3 induction calls
            st_u, st_g = {}, {}
            t0 = time.perf_counter()
            up = quiet(T.induce_tactics, episodes, 3, 50, tactics, None)
            tu = time.perf_counter() - t0
            gr = F.induce_tactics_grouped(episodes, 3, 50, tactics, None, stats=st_g)
            st_d = {}
            dd = F.induce_tactics_grouped(episodes, 3, 50, tactics, None, stats=st_d, dedup_slices=True)
            F.induce_tactics_reference(episodes, 3, 50, tactics, None, stats=st_u)
            same = key(up) == key(gr) == key(dd)
            calls.append({'n_slices': st_g['n_slices'], 'pairs_upstream': st_u['generalize_calls'],
                          'pairs_grouped': st_g['generalize_calls'], 'unique_lggs': st_g['unique_lggs'],
                          'n_groups': st_g['n_groups'], 'upstream_s': tu,
                          'grouped_s': st_g['seconds_total'], 'same_selection': same,
                          'n_unique_slices': st_d['n_unique_slices'], 'pairs_dedup': st_d['generalize_calls'],
                          'occ_calls_upstream': st_u['occurrence_calls'], 'occ_calls_grouped': st_g['occurrence_calls'],
                          'occ_calls_dedup': st_d['occurrence_calls'], 'dedup_s': st_d['seconds_total'],
                          'selected': [t.to_compact_str() for t in gr]})
            if not up:
                break
            nt = up[0].rename(f'tactic{len(tactics):03d}')
            tactics.append(nt)
            episodes = [nt.rewrite_episode(e, make_domain(e.domain, tactics)) for e in episodes]
        run_tactics = [t.to_compact_str() for t in tac_now]
        replay_tactics = [t.to_compact_str() for t in tactics]
        res.append({'iteration': k, 'calls': calls, 'run_tactics': run_tactics,
                    'replayed_tactics': replay_tactics, 'matches_run': run_tactics == replay_tactics})
        print('replay it', k, 'matches run:', run_tactics == replay_tactics, calls[0]['n_slices'], 'slices', flush=True)
        k += 1
    json.dump(res, open(os.path.join(out, fname), 'w'), indent=1)
    return res


def episode_pool():
    pool = []
    seen = set()
    for f in sorted(glob.glob(f'{RUNS}/pilot_R*/episodes-3.pkl') + glob.glob(f'{RUNS}/aborted/*/episodes-0.pkl')):
        for e in pickle.load(open(f, 'rb')):
            if e.success:
                k = (f.split('/')[-2], e.problem, tuple(e.actions))
                if k not in seen:
                    seen.add(k)
                    pool.append(e)
    return pool


def scaling(out, sizes, repeats, skip_upstream_above, impls=('grouped', 'upstream', 'grouped_dedup'), fname='scaling.json'):
    pool = episode_pool()
    rng = random.Random(0)
    n_slices_per = [len(F.build_slices([e])) for e in pool]
    print('pool:', len(pool), 'successful episodes,', sum(n_slices_per), 'slices', flush=True)
    rows = []
    for target in sizes:
        # sample episodes until the slice count reaches target (no MAX_SLICES truncation effects)
        eps, n = [], 0
        order = list(range(len(pool)))
        rng.shuffle(order)
        i = 0
        while n < target:
            j = order[i % len(order)] if i < len(order) else rng.randrange(len(pool))
            eps.append(pool[j]); n += n_slices_per[j]; i += 1
        row = {'target_slices': target, 'episodes': len(eps)}
        for impl in impls:
            if impl == 'upstream' and target > skip_upstream_above:
                continue
            times = []
            for r in range(repeats):
                st = {}
                t0 = time.perf_counter()
                if impl == 'upstream':
                    sel = quiet(T.induce_tactics, eps, 3, 50, [], None)
                    F.induce_tactics_reference(eps, 3, 50, [], None, stats=st) if r == 0 else None
                elif impl == 'grouped':
                    sel = F.induce_tactics_grouped(eps, 3, 50, [], None, stats=st)
                else:
                    sel = F.induce_tactics_grouped(eps, 3, 50, [], None, stats=st, dedup_slices=True)
                times.append(time.perf_counter() - t0)
                if r == 0:
                    st.pop('_scored', None)
                    row[impl + '_stats'] = st
                    row[impl + '_selected'] = [str(t.steps) for t in sel]
            # peak memory (separate run, tracemalloc slows execution so not timed)
            tracemalloc.start()
            if impl == 'upstream':
                quiet(T.induce_tactics, eps, 3, 50, [], None)
            else:
                F.induce_tactics_grouped(eps, 3, 50, [], None, dedup_slices=(impl == 'grouped_dedup'))
            row[impl + '_peak_mb'] = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.stop()
            row[impl + '_seconds'] = times
            print(target, impl, [round(t, 3) for t in times], flush=True)
        if 'upstream_selected' in row:
            row['same_selection_grouped'] = row['upstream_selected'] == row['grouped_selected']
            row['same_selection_dedup'] = row['upstream_selected'] == row['grouped_dedup_selected']
            row['speedup_dedup_median'] = (statistics.median(row['upstream_seconds']) /
                                           statistics.median(row['grouped_dedup_seconds']))
            row['speedup_median'] = (statistics.median(row['upstream_seconds']) /
                                     statistics.median(row['grouped_seconds']))
        rows.append(row)
        json.dump({'machine': platform.processor() or platform.machine(), 'python': platform.python_version(),
                   'pythonhashseed': os.environ.get('PYTHONHASHSEED'), 'rows': rows},
                  open(os.path.join(out, fname), 'w'), indent=1)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--sizes', type=int, nargs='*', default=[250, 500, 1000, 2000, 4000, 7000, 10000])
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--replay-fname', default='replay_R2.json')
    ap.add_argument('--skip-upstream-above', type=int, default=10**9)
    ap.add_argument('--no-replay', action='store_true')
    ap.add_argument('--impls', nargs='*', default=['grouped', 'upstream', 'grouped_dedup'])
    ap.add_argument('--fname', default='scaling.json')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.no_replay:
        replay(os.path.join(RUNS, 'pilot_R2'), a.out, a.replay_fname)
    scaling(a.out, a.sizes, a.repeats, a.skip_upstream_above, a.impls, a.fname)
