#!/usr/bin/env python3
"""Phase 4: execution cost / branching of candidate tactics, and whether a compute-aware
selection objective would change Peano's tactic choices.

Calibration data: intermediate states of *training* solutions (the same successful episodes
tactic induction sees) -- never evaluation problems. For each candidate tactic (all unique
LGGs scored by induction) we execute it, as beam search does when the policy picks it, on
up to N calibration states and record:
  prim_calls : primitive `universe.apply` calls made inside the tactic (execution cost)
  outcomes   : number of distinct results returned (branching of the outcome choice)
  fail       : execution returned no result
  ms         : wall-clock time

Objectives (U_orig is upstream's sort key, occurrences*(steps-1)/max(1,params)):
  U_exec   = U_orig / (1 + alpha * (mean_prim_calls / steps - 1))   # overhead per primitive step saved
  U_branch = U_orig / (1 + beta  * log2(1 + mean_outcomes_when_applicable))
  U_comb   = U_orig / (1 + alpha*(...) + beta*log2(...))
`mean_prim_calls/steps` = 1 for a tactic that costs exactly one primitive call per step it
replaces; extra calls come from failed branches and enumeration.

Usage: cd learning && PYTHONHASHSEED=0 ../.venv/bin/python ../research/tactic_costs.py --out ../results/tactic_costs
"""
import argparse
import contextlib
import io
import json
import math
import os
import pickle
import random
import statistics
import sys
import time
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))

import tactics as T  # noqa: E402
import tactic_induction_fast as F  # noqa: E402
import domain as D  # noqa: E402
from domain import make_domain  # noqa: E402
from solution import Solution  # noqa: E402

RUNS = os.path.join(HERE, '..', 'reproduction', 'runs')

# --- instrumentation: count primitive applications made through Domain.apply
COUNT = {'prim': 0}
_orig_apply = D.Domain.apply


def counting_apply(self, arrow, universe, toplevel=True, scope=None, args=None):
    if arrow not in self.tactics:
        COUNT['prim'] += 1
    return _orig_apply(self, arrow, universe, toplevel, scope, args)


D.Domain.apply = counting_apply


def calibration_states(episodes, n, rng):
    'Derivations at every arrow-decision point of successful training solutions.'
    states = []
    eps = [e for e in episodes if e.success]
    rng.shuffle(eps)
    for e in eps:
        d = make_domain(e.domain, [])
        try:
            p = d.start_derivation(e.problem, e.goal)
        except Exception:
            continue
        sol = Solution.from_problem(p)
        states.append((e.domain, e.problem, e.goal, []))
        prefix = []
        for a in e.actions:
            prefix.append(a)
            if len(prefix) % 2 == 0:
                states.append((e.domain, e.problem, e.goal, list(prefix)))
        if len(states) >= n:
            break
    return states[:n]


def materialize(state, tactics):
    dom, prob, goal, prefix = state
    d = make_domain(dom, tactics)
    p = d.start_derivation(prob, goal)
    sol = Solution.from_problem(p)
    sol = sol.push_actions_by_name(prefix, d)
    return d, sol


def measure(t, existing, states):
    rows = []
    for st in states:
        try:
            d, sol = materialize(st, existing + [t])
        except Exception:
            continue
        COUNT['prim'] = 0
        t0 = time.perf_counter()
        traces = t.execute(sol.derivation, d)
        ms = (time.perf_counter() - t0) * 1000
        rows.append({'prim_calls': COUNT['prim'], 'outcomes': len(traces), 'ms': ms})
    n = len(rows)
    app = [r for r in rows if r['outcomes'] > 0]
    return {'n_states': n,
            'mean_prim_calls': statistics.mean(r['prim_calls'] for r in rows) if rows else None,
            'mean_ms': statistics.mean(r['ms'] for r in rows) if rows else None,
            'fail_rate': 1 - len(app) / n if n else None,
            'mean_outcomes_applicable': statistics.mean(r['outcomes'] for r in app) if app else 0.0,
            'mean_outcomes': statistics.mean(r['outcomes'] for r in rows) if rows else None}


def u_orig(t, occ):
    return occ * (t.number_of_steps - 1) / max(1, t.number_of_parameters)


def objective(c, alpha, beta):
    overhead = max(0.0, c['mean_prim_calls'] / c['steps'] - 1)
    br = math.log2(1 + c['mean_outcomes_applicable'])
    return c['u_orig'] / (1 + alpha * overhead + beta * br)


def select(cands, key, existing, max_n=3, min_score=50):
    'Upstream greedy independent selection with a different sort key.'
    order = sorted(cands, key=key, reverse=True)
    chosen = []
    for c in order:
        if all(not x['tactic'].is_comparable_to(c['tactic']) for x in chosen):
            chosen.append(c)
    return [c['text'] for c in chosen[:max_n] if c['occ'] >= min_score]


def analyze_input(label, episodes, existing, states, out_rows, grid):
    st = {}
    F.induce_tactics_grouped(episodes, 3, 50, existing, None, stats=st)
    cands = []
    for t, occ in st['_scored']:
        c = {'tactic': t, 'text': t.to_compact_str().split(': ', 1)[1], 'occ': occ,
             'steps': t.number_of_steps, 'params': t.number_of_parameters, 'u_orig': u_orig(t, occ)}
        c.update(measure(t, existing, states))
        cands.append(c)
    res = {'input': label, 'n_candidates': len(cands), 'n_calibration_states': len(states),
           'existing_tactics': [e.to_compact_str() for e in existing],
           'candidates': [{k: v for k, v in c.items() if k != 'tactic'} for c in cands],
           'selection': {}}
    # upstream order uses stable sort over set order; ours sorts the same list, so ties match
    res['selection']['original'] = select(cands, lambda c: c['u_orig'], existing)
    for a, b in grid:
        res['selection'][f'alpha={a},beta={b}'] = select(cands, lambda c: objective(c, a, b), existing)
    out_rows.append(res)
    print(label, 'candidates', len(cands), 'original:', res['selection']['original'], flush=True)
    for k, v in res['selection'].items():
        if v != res['selection']['original']:
            print('   differs', k, v)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-states', type=int, default=150)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(0)
    grid = [(al, be) for al in (0, 0.5, 1, 2) for be in (0, 0.5, 1, 2) if (al, be) != (0, 0)]
    rows = []
    # Real induction inputs of R2 (replayed exactly as in bench_induction.replay, first call per iteration)
    run = os.path.join(RUNS, 'pilot_R2')
    for k in range(1, 4):
        prev = pickle.load(open(f'{run}/episodes-{k-1}.pkl', 'rb'))
        tac_prev = pickle.load(open(f'{run}/tactics-{k-1}.pkl', 'rb'))
        new = []
        for f in sorted(glob.glob(f'{run}/rollouts/it{k}/searcher*.pt')):
            for e in pickle.load(open(f, 'rb')).episodes:
                new.append(T.rewrite_episode_using_tactics(e, make_domain(e.domain, tac_prev), tac_prev))
        eps = prev + new
        states = calibration_states(eps, a.n_states, random.Random(k))
        analyze_input(f'R2-it{k}-call1', eps, list(tac_prev), states, rows, grid)
    # Candidate set induced from bare-agent (R1) solutions: longer primitive solutions.
    eps = pickle.load(open(os.path.join(RUNS, 'pilot_R1', 'episodes-3.pkl'), 'rb'))
    states = calibration_states(eps, a.n_states, random.Random(9))
    analyze_input('R1-ep3-from-scratch', eps, [], states, rows, grid)
    json.dump(rows, open(os.path.join(a.out, 'tactic_costs.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
