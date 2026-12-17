#!/usr/bin/env python3
"""Phase 6: fixed benchmark of unseen problem structures + solvability check + evaluation.

Families (each a subclass of the upstream domain it varies, with the SAME axioms/action set
and goal test; only the problem templates / number ranges change):
  subst-large     : subst-eval templates, numbers ~10x larger (unseen numeric range)
  subst-deep      : 3 nested operations (training has at most 2 levels)
  comb-reordered  : constant before the variable term, e.g. (+ d2 (- x d1))
  add-reordered   : (= (+ d1 x) d2)   (this template is commented out upstream)
  add-large       : one-step +/- equations with ~10x larger numbers
  mul-reordered   : (= d2 (* x nz1)) -- variable on the right-hand side
  two-reordered   : (= (+- d2 (*/ x d1)) d3)

Problems: seeds 0..N-1 per family (fixed), checked against every training/eval problem string
in reproduction/runs (no overlap allowed).

Solvability ("environment limit" vs "neural failure"): a problem counts as solvable if a
large-budget search with the uniform random policy finds a solution (20,000 nodes, depth 30,
with 3 random restarts), or if any evaluated agent solves it. Unsolved by all = "not shown
solvable" (could be an environment limit or simply too deep for the budget).

Usage:
  cd learning && ../.venv/bin/python ../research/generalization.py check --out ../results/generalization
  cd learning && ../.venv/bin/python ../research/generalization.py eval --out ../results/generalization \
       --agent R1=../reproduction/runs/pilot_R1:K --agent R2=../reproduction/runs/pilot_R2:K --device cuda
"""
import argparse
import glob
import json
import math
import os
import pickle
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import domain as D  # noqa: E402
from domain import make_domain, parse_sexp, randomize_atoms, format_sexp  # noqa: E402
from policy import RandomPolicy  # noqa: E402
from memguard import MemGuard, MemoryLimitExceeded, release  # noqa: E402

RUNS = os.path.join(HERE, '..', 'reproduction', 'runs')


def _variant(base_cls, templates, scale=1):
    class V(base_cls):
        def __init__(self):
            super().__init__()
            self.templates = templates

        def generate_derivation(self, seed):
            random.seed(seed)
            np.random.seed(seed)
            sexp, _ = parse_sexp(random.choice(self.templates))
            sexp = randomize_atoms(sexp, lambda s: s.startswith('d'),
                                   lambda: int(np.random.randn() * 5 * scale), {})
            sexp = randomize_atoms(sexp, lambda s: s.startswith('nz'),
                                   lambda: ((abs(int(np.random.randn() * scale)) + 1) * random.choice([1, -1])), {})
            sexp = randomize_atoms(sexp, lambda s: s == 'op', lambda: random.choice("+-*/"), {})
            sexp = randomize_atoms(sexp, lambda s: s == '+-', lambda: random.choice("+-"), {})
            sexp = randomize_atoms(sexp, lambda s: s == '*/', lambda: random.choice("*/"), {})
            return self.start_derivation(format_sexp(sexp), '(= x ?)')
    return V


FAMILIES = {
    'gen-subst-large': (D.SubstitutionAndEvaluatingExpressions, D.SubstitutionAndEvaluatingExpressions().templates, 10),
    'gen-subst-deep': (D.SubstitutionAndEvaluatingExpressions,
                       ["(= x (op (op (op d1 nz2) nz3) nz4))", "(= x (op d1 (op nz2 (op nz3 nz4))))"], 1),
    'gen-comb-reordered': (D.CombiningLikeTerms,
                           ["(= answer (+ d2 (- x d1)))", "(= answer (- (+ d1 x) d2))",
                            "(= answer (* nz1 (/ x nz1)))", "(= answer (/ (* d1 x) d2))"], 1),
    'gen-add-reordered': (D.OneStepAdditionAndSubtractionEquations, ["(= (+ d1 x) d2)"], 1),
    'gen-add-large': (D.OneStepAdditionAndSubtractionEquations, D.OneStepAdditionAndSubtractionEquations().templates, 10),
    'gen-mul-reordered': (D.OneStepMultiplicationAndDivisionEquations, ["(= d2 (* x nz1))", "(= d2 (/ x nz1))"], 1),
    'gen-two-reordered': (D.TwoStepEquations, ["(= (+- d2 (*/ x d1)) d3)"], 1),
}
for name, (cls, tpl, sc) in FAMILIES.items():
    D.DOMAINS[name] = _variant(cls, tpl, sc)


def seen_problems():
    s = set()
    for f in glob.glob(f'{RUNS}/**/*.pkl', recursive=True):
        if 'episodes' not in os.path.basename(f):
            continue
        try:
            for e in pickle.load(open(f, 'rb')):
                s.add(e.problem)
        except Exception:
            pass
    return s


def beam(model, problem, max_nodes, depth, seed):
    torch.manual_seed(seed); random.seed(seed)
    with torch.no_grad():
        return model.beam_search(problem, depth=depth, beam_size=math.ceil(max_nodes / depth), epsilon=0)


def check(a):
    seen = set() if a.skip_overlap else seen_problems()
    rows = []
    m = RandomPolicy()
    fams = a.families or list(FAMILIES)
    for fam in fams:
        d = make_domain(fam)
        for seed in range(a.n):
            p = d.generate_derivation(seed)
            row = {'family': fam, 'seed': seed, 'problem': p.description,
                   'overlaps_seen': None if a.skip_overlap else p.description in seen}
            sol = None
            t0 = time.time()
            for r in range(3):
                ep = beam(m, d.generate_derivation(seed), 20000, 30, 1000 * seed + r)
                if ep.success:
                    sol = ep
                    break
            row.update({'random_large_solved': sol is not None, 'seconds': time.time() - t0,
                        'random_solution_steps': (len(sol.actions) // 2) if sol else None})
            rows.append(row)
        sub = [r for r in rows if r['family'] == fam]
        print(fam, 'random-large solved', sum(r['random_large_solved'] for r in sub), '/', len(sub),
              'overlap', sum(r['overlaps_seen'] for r in sub), flush=True)
        json.dump(rows, open(os.path.join(a.out, f'solvability{a.suffix}.json'), 'w'), indent=1)


def evaluate(a):
    rows = []
    path = os.path.join(a.out, 'agents.json')
    for spec in a.agent:
        name, rest = spec.split('=')
        run, k = rest.rsplit(':', 1)
        dev = torch.device(a.device)
        m = torch.load(os.path.join(run, f'{k}.pt'), map_location=dev, weights_only=False).to(dev)
        m.eval()
        tp = os.path.join(run, f'tactics-{k}.pkl')
        tac = pickle.load(open(tp, 'rb')) if os.path.exists(tp) else []
        for fam in (a.families or FAMILIES):
            d = make_domain(fam, tac)
            for seed in range(a.n):
                t0 = time.time()
                if a.mem_limit_mb is None:
                    ep = beam(m, d.generate_derivation(seed), 1000, 18, seed)
                else:
                    g = MemGuard(a.mem_limit_mb)
                    ep = None
                    try:
                        with g:
                            ep = beam(m, d.generate_derivation(seed), 1000, 18, seed)
                    except (MemoryLimitExceeded, KeyboardInterrupt):
                        if not g.tripped:
                            raise
                    release()
                rows.append({'agent': name, 'checkpoint': f'{run}/{k}.pt', 'family': fam, 'seed': seed,
                             'success': bool(ep is not None and ep.success), 'seconds': time.time() - t0,
                             'memory_aborted': ep is None,
                             'steps': (len(ep.actions) // 2) if (ep is not None and ep.success) else None})
            sub = [r for r in rows if r['agent'] == name and r['family'] == fam]
            print(name, fam, sum(r['success'] for r in sub), '/', len(sub), flush=True)
            json.dump(rows, open(path, 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['check', 'eval'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--agent', action='append', default=[])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--families', nargs='*', default=None)
    ap.add_argument('--suffix', default='')
    ap.add_argument('--skip-overlap', action='store_true')
    ap.add_argument('--mem-limit-mb', type=float, default=None, help='per-problem RSS growth limit (research/memguard.py)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    check(a) if a.cmd == 'check' else evaluate(a)
