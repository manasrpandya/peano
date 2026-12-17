#!/usr/bin/env python3
"""Explicit evaluation of a saved checkpoint, identical to trainer.py's in-loop evaluation.

trainer.py evaluates at the *start* of iteration `it`, i.e. it evaluates checkpoint
`(it-1).pt` together with `tactics-(it-1).pkl` (iteration 0 evaluates the random-init
model with no tactics). The checkpoint written at the last iteration is therefore never
evaluated by the trainer; this script does that (and can re-evaluate any checkpoint on a
larger seed range).

Search settings default to the trainer's: policy-beam-search, max_nodes=1000,
max_depth=18, epsilon=0.

Usage:
  .venv/bin/python reproduction/eval_checkpoint.py --run reproduction/runs/pilot_R2 \
      --checkpoint 9 --seeds 0 20 [--device cuda] [--domains subst-eval ...]
Writes <run>/posthoc-eval/eval-episodes-<domain>-ckpt<k>-seeds<a>_<b>.pkl and a JSON summary.
"""
import argparse
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))

import torch  # noqa: E402
from domain import make_domain  # noqa: E402
from search import run_search_on_batch, SearcherAgent  # noqa: E402
sys.path.insert(0, os.path.join(HERE, '..', 'research'))
from memguard import MemGuard, MemoryLimitExceeded, release  # noqa: E402

DOMAINS = ['subst-eval', 'comb-like', 'one-step-add-eq', 'one-step-mul-eq', 'two-step-eq']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--checkpoint', type=int, required=True)
    ap.add_argument('--seeds', type=int, nargs=2, default=[0, 100])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--domains', nargs='*', default=DOMAINS)
    ap.add_argument('--max-nodes', type=int, default=1000)
    ap.add_argument('--max-depth', type=int, default=18)
    ap.add_argument('--mem-limit-mb', type=float, default=None,
                    help='abort a single problem whose search grows RSS by more than this; counted as unsolved '
                         'and listed as memory_aborted (see research/memguard.py)')
    ap.add_argument('--tag', default='', help='suffix for output file names')
    args = ap.parse_args()

    k = args.checkpoint
    dev = torch.device(args.device)
    m = torch.load(os.path.join(args.run, f'{k}.pt'), map_location=dev, weights_only=False).to(dev)
    m.eval()
    tactics_path = os.path.join(args.run, f'tactics-{k}.pkl')
    tactics = pickle.load(open(tactics_path, 'rb')) if os.path.exists(tactics_path) else []

    out_dir = os.path.join(args.run, 'posthoc-eval')
    os.makedirs(out_dir, exist_ok=True)
    a, b = args.seeds
    summary = {'run': os.path.abspath(args.run), 'checkpoint': f'{k}.pt',
               'tactics': f'tactics-{k}.pkl' if tactics else None, 'n_tactics': len(tactics),
               'seeds': [a, b], 'max_nodes': args.max_nodes, 'max_depth': args.max_depth,
               'device': str(dev), 'domains': {}}

    for d in args.domains:
        t0 = time.time()
        out_pkl = os.path.join(out_dir, f'eval-episodes-{d}-ckpt{k}-seeds{a}_{b}{args.tag}.pkl')
        if args.mem_limit_mb is None:
            r = run_search_on_batch(make_domain(d, tactics), range(a, b), m, 'policy-beam-search',
                                    args.max_nodes, args.max_depth, epsilon=0,
                                    output_path=out_pkl, debug=False)
            summary['domains'][d] = {'solved': r.successes(), 'attempted': len(r.episodes),
                                     'seconds': time.time() - t0}
        else:
            dom = make_domain(d, tactics)
            agent = SearcherAgent(dom, m, args.max_nodes, args.max_depth, 0, 'policy-beam-search')
            episodes, aborted = [], []
            for seed in range(a, b):
                g = MemGuard(args.mem_limit_mb)
                try:
                    with g:
                        episodes.extend(agent.run_batch([seed]).episodes)
                except (MemoryLimitExceeded, KeyboardInterrupt):
                    if not g.tripped:
                        raise
                    aborted.append(seed)
                    print('memory_aborted seed', seed, flush=True)
                release()
            with open(out_pkl, 'wb') as f:
                pickle.dump(episodes, f)
            summary['domains'][d] = {'solved': sum(e.success for e in episodes), 'attempted': b - a,
                                     'memory_aborted': aborted, 'mem_growth_limit_mb': args.mem_limit_mb,
                                     'seconds': time.time() - t0}
        print(d, summary['domains'][d], flush=True)

    with open(os.path.join(out_dir, f'summary-ckpt{k}-seeds{a}_{b}{args.tag}.json'), 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
