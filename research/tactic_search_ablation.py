#!/usr/bin/env python3
"""Controlled search experiment for Phase 4: does the choice of tactic (compression-optimal vs
cheaper-to-execute alternative) change search success / cost, with the policy held fixed?

Policy: RandomPolicy (the iteration-0 policy of Peano), reseeded identically per problem for
every tactic set, so differences come only from the action space. Problems: seeds 100-199 of
each domain -- disjoint from evaluation (0-99) and training (500+) seeds.
Budget: identical to training search (policy beam search, 1000 nodes, depth 18).

Usage: cd learning && PYTHONHASHSEED=0 ../.venv/bin/python ../research/tactic_search_ablation.py --out ../results/tactic_search
"""
import argparse
import json
import os
import random
import sys
import time
import math

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))

import torch  # noqa: E402
import domain as D  # noqa: E402
from domain import make_domain  # noqa: E402
from policy import RandomPolicy  # noqa: E402
from tactics import Tactic  # noqa: E402

COUNT = {'prim_in_tactics': 0, 'tactic_exec': 0}
_orig_apply = D.Domain.apply


def counting_apply(self, arrow, universe, toplevel=True, scope=None, args=None):
    if arrow in self.tactics:
        if toplevel:
            COUNT['tactic_exec'] += 1
    else:
        COUNT['prim_in_tactics'] += 1
    return _orig_apply(self, arrow, universe, toplevel, scope, args)


D.Domain.apply = counting_apply

SETS = {
    'none': [],
    # selected by upstream (compression) objective at R2 iteration 1 (and on R1 data)
    'compression': ['tactic000: ?0 <- eval ?a@*; ?1 <- rewrite ?0, ?a@*'],
    # what a strongly branching-penalised objective selects instead (see tactic_costs flip analysis)
    'cost_aware_beta5': ['tactic000: ?0 <- *1_id ?a@*; ?1 <- rewrite ?0, ?a@*'],
}
DOMAINS = ['subst-eval', 'comb-like', 'one-step-add-eq', 'one-step-mul-eq', 'two-step-eq']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, nargs=2, default=[100, 200])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = RandomPolicy()
    rows = []
    for name, tac_strs in SETS.items():
        tactics = [Tactic.from_compact_str(s) for s in tac_strs]
        for dname in DOMAINS:
            d = make_domain(dname, tactics)
            for seed in range(*a.seeds):
                problem = d.generate_derivation(seed)
                torch.manual_seed(seed)
                random.seed(seed)
                COUNT.update(prim_in_tactics=0, tactic_exec=0)
                t0 = time.perf_counter()
                with torch.no_grad():
                    ep = m.beam_search(problem, depth=18, beam_size=math.ceil(1000 / 18), epsilon=0)
                rows.append({'set': name, 'domain': dname, 'seed': seed, 'success': bool(ep.success),
                             'n_steps': len(ep.actions) // 2 if ep.success else None,
                             'uses_tactic': bool(ep.success and any(x.startswith('tactic') for x in ep.actions[::2])),
                             'seconds': time.perf_counter() - t0, **COUNT})
            sub = [r for r in rows if r['set'] == name and r['domain'] == dname]
            print(name, dname, sum(r['success'] for r in sub), '/', len(sub),
                  'mean s %.3f' % (sum(r['seconds'] for r in sub) / len(sub)), flush=True)
            json.dump(rows, open(os.path.join(a.out, 'random_policy_search.json'), 'w'))


if __name__ == '__main__':
    main()
