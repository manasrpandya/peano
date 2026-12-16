#!/usr/bin/env python3
"""Verifies that a run directory contains a complete, loadable state for resumption.

Checks: latest checkpoint k.pt loads and has finite parameters; episodes-k.pkl and tactics-k.pkl
load; metrics.jsonl has a record for iteration k; lists partial (k+1) cache files that the
trainer will reuse on resume. Writes <run>/STATE.json with SHA-256 of every file.

Usage: .venv/bin/python reproduction/verify_state.py reproduction/runs/pilot_R1 [...]
"""
import glob
import hashlib
import json
import math
import os
import pickle
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))
import torch  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify(run):
    ks = sorted(int(os.path.basename(p)[:-3]) for p in glob.glob(os.path.join(run, '[0-9]*.pt')))
    k = ks[-1]
    m = torch.load(os.path.join(run, f'{k}.pt'), map_location='cpu', weights_only=False)
    finite = all(torch.isfinite(p).all().item() for p in m.parameters())
    n_params = sum(p.numel() for p in m.parameters())
    eps = pickle.load(open(os.path.join(run, f'episodes-{k}.pkl'), 'rb'))
    tac = pickle.load(open(os.path.join(run, f'tactics-{k}.pkl'), 'rb'))
    metrics = [json.loads(l) for l in open(os.path.join(run, 'metrics.jsonl')) if l.strip()]
    its = [x['iteration'] for x in metrics]
    partial = sorted(os.path.relpath(p, run) for p in
                     glob.glob(os.path.join(run, f'eval-episodes-*-{k + 1}.pkl')) +
                     glob.glob(os.path.join(run, 'rollouts', f'it{k + 1}', '*')))
    for p in partial:
        if p.endswith('.pkl') or p.endswith('.pt'):
            pickle.load(open(os.path.join(run, p), 'rb'))  # must be loadable to be reused
    files = {}
    for p in sorted(glob.glob(os.path.join(run, '**', '*'), recursive=True)):
        if os.path.isfile(p) and '/wandb/' not in p:
            files[os.path.relpath(p, run)] = sha256(p)
    state = {
        'run': os.path.abspath(run), 'latest_checkpoint': f'{k}.pt', 'checkpoints': ks,
        'next_iteration_on_resume': k + 1, 'params_finite': finite, 'n_params': n_params,
        'episodes_in_latest': len(eps), 'successful_episodes': sum(e.success for e in eps),
        'tactics': [t.name for t in tac], 'metrics_iterations': its,
        'metrics_complete_for_latest': k in its,
        'partial_next_iteration_cache_files': partial,
        'not_saved_by_trainer': ['Python/NumPy/Torch RNG state (not part of the original '
                                 'checkpoint format)', 'Adam state (re-created by every fit() call '
                                 'in the original code, so nothing is lost)'],
        'sha256': files,
    }
    json.dump(state, open(os.path.join(run, 'STATE.json'), 'w'), indent=1)
    ok = finite and k in its and len(eps) > 0
    print(f'{run}: latest {k}.pt, finite={finite}, params={n_params}, episodes={len(eps)} '
          f'({state["successful_episodes"]} solved), tactics={state["tactics"]}, '
          f'metrics iterations={its}, partial next-iteration cache={partial} -> {"OK" if ok else "PROBLEM"}')
    return ok


if __name__ == '__main__':
    sys.exit(0 if all(verify(r) for r in sys.argv[1:]) else 1)
