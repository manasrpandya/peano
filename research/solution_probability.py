#!/usr/bin/env python3
"""Reproduces the paper's solution-probability statistic (Sec. 3 / Fig. 4 / Fig. 6): probability that
a uniformly random two-stage policy (choose an arrow uniformly, then an outcome uniformly) produces
a given solution. Paper: ~1e-12 for one-step addition with axioms only; 1.28e-6 with axioms + the
18 tactics learned at that point.

We compute it for solutions actually found by our agents (not necessarily the shortest), with the
action space they were found in: R1 = axioms only, R2 = axioms + the tactics known at that
checkpoint. Solutions found by R2 that do not use tactics are also re-scored without tactics.

Usage: cd learning && ../.venv/bin/python ../research/solution_probability.py --k1 K --k2 K --out ../results/solution_probability
"""
import argparse
import json
import math
import os
import pickle
import statistics as S
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))
from domain import make_domain  # noqa: E402
from solution import Solution  # noqa: E402

RUNS = os.path.join(HERE, '..', 'reproduction', 'runs')
DOMAINS = ['subst-eval', 'comb-like', 'one-step-add-eq', 'one-step-mul-eq', 'two-step-eq']


def log10_prob(e, tactics):
    d = make_domain(e.domain, tactics)
    sol = Solution.from_problem(d.start_derivation(e.problem, e.goal))
    lp = 0.0
    for a in e.actions:
        succ = sol.successors(d)
        match = [s for s in succ if s.value == a]
        if not match:
            return None
        lp -= math.log10(len(succ))
        sol = sol.push_action(match[0], d)
    return lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k1', type=int, required=True, help='R1 eval iteration index (eval-episodes-<d>-<k>.pkl)')
    ap.add_argument('--k2', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for name, k in [('pilot_R1', a.k1), ('pilot_R2', a.k2)]:
        tp = os.path.join(RUNS, name, f'tactics-{k-1}.pkl')   # eval at it k uses tactics of it k-1
        tac = pickle.load(open(tp, 'rb')) if (k > 0 and os.path.exists(tp)) else []
        for d in DOMAINS:
            p = os.path.join(RUNS, name, f'eval-episodes-{d}-{k}.pkl')
            if not os.path.exists(p):
                continue
            eps = [e for e in pickle.load(open(p, 'rb')) if e.success]
            vals = [v for v in (log10_prob(e, tac) for e in eps) if v is not None]
            lens = [len(e.actions) // 2 for e in eps]
            res[f'{name}/{d}'] = {'eval_iteration': k, 'n_tactics': len(tac), 'solved': len(eps),
                                  'median_log10_p': S.median(vals) if vals else None,
                                  'max_log10_p': max(vals) if vals else None,
                                  'median_steps': S.median(lens) if lens else None}
            print(name, d, res[f'{name}/{d}'], flush=True)
    json.dump(res, open(os.path.join(a.out, 'solution_probability.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
