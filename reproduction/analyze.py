#!/usr/bin/env python3
"""Reproducible analysis of R1/R2 runs. Uses ONLY measured artifacts in the run directories:
metrics.jsonl, eval-episodes-<domain>-<it>.pkl, posthoc-eval/*, losses-<it>.json,
tactics-<it>.pkl, rollouts/it*/searcher*.pt.timing.json.

Evaluation bookkeeping (see trainer.py): eval-episodes-<d>-<it>.pkl is produced at the start
of iteration <it>, BEFORE that iteration's update, i.e. it evaluates checkpoint (it-1).pt with
tactics-(it-1).pkl. We plot it at x = <it> = "number of completed training iterations".
A post-hoc evaluation of checkpoint k.pt is plotted at x = k+1.

Usage: .venv/bin/python reproduction/analyze.py --runs R1=reproduction/runs/pilot_R1 \
          R2=reproduction/runs/pilot_R2 --out reproduction/results/pilot [--eval-seeds 0 20]
"""
import argparse
import glob
import json
import os
import pickle
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DOMAINS = ['subst-eval', 'comb-like', 'one-step-add-eq', 'one-step-mul-eq', 'two-step-eq']
DOMAIN_TITLES = {
    'subst-eval': 'Substituting & evaluating',
    'comb-like': 'Combining like terms',
    'one-step-add-eq': 'One-step +/- equations',
    'one-step-mul-eq': 'One-step ×/÷ equations',
    'two-step-eq': 'Two-step equations',
}
COLORS = {'R1': '#257de0', 'R2': '#f47230', 'R4': '#00b894'}       # categorical slots 1-3 (validated palette)
LABELS = {'R1': 'R1: bare ConPoLe (no tactics)', 'R2': 'R2: ConPoLe + tactic induction', 'R4': 'R4: 2nd-generation agent, induced curriculum'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'

plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TEXT2,
    'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.titlecolor': TEXT,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'legend.frameon': False,
    'figure.dpi': 150, 'savefig.bbox': 'tight',
})


def load_pickle(p):
    with open(p, 'rb') as f:
        return pickle.load(f)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def load_run(path, eval_seeds=None):
    run = {'path': path, 'metrics': [], 'curve': {d: [] for d in DOMAINS}, 'posthoc': {}}
    mp = os.path.join(path, 'metrics.jsonl')
    if os.path.exists(mp):
        run['metrics'] = [json.loads(l) for l in open(mp) if l.strip()]
    # In-loop evaluations.
    for d in DOMAINS:
        for p in glob.glob(os.path.join(path, f'eval-episodes-{d}-*.pkl')):
            it = int(re.search(r'-(\d+)\.pkl$', p).group(1))
            eps = load_pickle(p)
            run['curve'][d].append((it, sum(e.success for e in eps), len(eps), 'in-loop'))
        run['curve'][d].sort()
    # Keep only iterations whose in-loop evaluation finished for ALL domains
    # (an iteration in progress has only some eval files).
    complete = set.intersection(*[{p[0] for p in run['curve'][d]} for d in DOMAINS])
    for d in DOMAINS:
        run['curve'][d] = [p for p in run['curve'][d] if p[0] in complete]
    # Post-hoc evaluations (explicit checkpoint evaluation).
    for p in glob.glob(os.path.join(path, 'posthoc-eval', 'summary-ckpt*-seeds*.json')):
        s = json.load(open(p))
        k = int(re.search(r'ckpt(\d+)', p).group(1))
        a, b = s['seeds']
        run['posthoc'][(k, a, b)] = s
        if eval_seeds is None or (a, b) == tuple(eval_seeds):
            for d, r in s['domains'].items():
                # a post-hoc evaluation of the same checkpoint on more problems replaces the in-loop point
                same = [x for x in run['curve'][d] if x[0] == k + 1]
                if not same or (same[0][3] == 'in-loop' and same[0][2] < r['attempted']):
                    run['curve'][d] = [x for x in run['curve'][d] if x[0] != k + 1]
                    run['curve'][d].append((k + 1, r['solved'], r['attempted'], 'post-hoc'))
                    run['curve'][d].sort()
    run['checkpoints'] = sorted(int(os.path.basename(p)[:-3])
                                for p in glob.glob(os.path.join(path, '[0-9]*.pt')))
    run['losses'] = {}
    for p in glob.glob(os.path.join(path, 'losses-*.json')):
        run['losses'][int(re.search(r'losses-(\d+)', p).group(1))] = json.load(open(p))
    run['tactics'] = {}
    for p in glob.glob(os.path.join(path, 'tactics-*.pkl')):
        run['tactics'][int(re.search(r'tactics-(\d+)', p).group(1))] = load_pickle(p)
    run['searchers'] = [json.load(open(p))
                        for p in glob.glob(os.path.join(path, 'rollouts', 'it*', '*.timing.json'))]
    return run


def plot_learning_curves(runs, out):
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), sharey=True)
    for ax, d in zip(axes, DOMAINS):
        finals = {n: (r['curve'][d][-1][1] / r['curve'][d][-1][2]) for n, r in runs.items()
                  if r['curve'][d]}
        order = sorted(finals, key=lambda n: finals[n])  # lowest first
        for name, run in runs.items():
            pts = run['curve'][d]
            if not pts:
                continue
            x = [p[0] for p in pts]
            y = [p[1] / p[2] for p in pts]
            lo_hi = [wilson(p[1], p[2]) for p in pts]
            ax.fill_between(x, [l for l, _ in lo_hi], [h for _, h in lo_hi],
                            color=COLORS[name], alpha=0.12, linewidth=0)
            ax.plot(x, y, color=COLORS[name], linewidth=2, marker='o', markersize=4,
                    label=LABELS[name])
            ph = [(p[0], p[1] / p[2]) for p in pts if p[3] == 'post-hoc']
            if ph:
                ax.plot([p[0] for p in ph], [p[1] for p in ph], linestyle='none', marker='D',
                        markersize=7, markerfacecolor='white', markeredgecolor=COLORS[name],
                        markeredgewidth=2)
            # Higher final value labelled above, lower below, so labels never cross.
            above = (order.index(name) == len(order) - 1) and len(order) > 1
            ax.annotate(f'{name} {y[-1]:.0%}', (x[-1], y[-1]), textcoords='offset points',
                        xytext=(5, 5 if above else -12), fontsize=8, color=TEXT)
        ax.set_title(DOMAIN_TITLES[d], fontsize=10)
        ax.set_xlabel('training iterations completed')
        ax.set_ylim(-0.03, 1.05)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlim(left=-0.3)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel('evaluation success rate')
    n = {name: max((p[2] for d in DOMAINS for p in r['curve'][d]), default=0)
         for name, r in runs.items()}
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.5, -0.06, 'Reduced-budget reproduction (OUR measurements, one training seed per agent). '
             'Lines: in-loop evaluation on 20 fixed held-out problems per section; '
             '◇: post-hoc evaluation of the final checkpoint on 100 problems per section; shaded: 95% Wilson interval.',
             ha='center', fontsize=8, color=TEXT2)
    fig.savefig(out)
    plt.close(fig)


def common_final_x(runs):
    xs = []
    for r in runs.values():
        xs.append(min(max((p[0] for p in r['curve'][d]), default=-1) for d in DOMAINS))
    return min(xs)


def plot_domain_comparison(runs, out):
    x_final = common_final_x(runs)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.38
    idx = np.arange(len(DOMAINS))
    rows = []
    for i, (name, run) in enumerate(runs.items()):
        vals, ks, ns = [], [], []
        for d in DOMAINS:
            p = [q for q in run['curve'][d] if q[0] == x_final][0]
            vals.append(p[1] / p[2]); ks.append(p[1]); ns.append(p[2])
            rows.append((name, d, x_final, p[1], p[2]))
        bars = ax.bar(idx + (i - 0.5) * width, vals, width - 0.04, color=COLORS[name],
                      label=LABELS[name])
        for b, k, n in zip(bars, ks, ns):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f'{k}/{n}',
                    ha='center', fontsize=8, color=TEXT)
    ax.set_xticks(idx, [DOMAIN_TITLES[d].replace(' ', '\n', 1) for d in DOMAINS], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel('success rate')
    ax.grid(axis='x', visible=False)
    ax.set_title(f'Success rate per domain after {x_final} training iterations '
                 '(preliminary, our measurements)', fontsize=10)
    ax.legend(loc='upper right', fontsize=8)
    fig.savefig(out)
    plt.close(fig)
    return x_final, rows


def plot_losses(runs, out):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for name, run in runs.items():
        its = sorted(run['losses'])
        if not its:
            continue
        mean = [np.mean(run['losses'][i]) for i in its]
        first = [np.mean(run['losses'][i][:100]) for i in its]
        last = [np.mean(run['losses'][i][-100:]) for i in its]
        ax.plot(its, mean, color=COLORS[name], linewidth=2, marker='o', markersize=4,
                label=f'{LABELS[name]}: mean over 2048 steps')
        ax.vlines(its, last, first, color=COLORS[name], alpha=0.35, linewidth=2)
    ax.set_xlabel('iteration')
    ax.set_ylabel('contrastive cross-entropy loss')
    ax.set_title('Training loss per iteration (bar = first-100 → last-100 step mean)', fontsize=10)
    ax.legend(fontsize=8)
    fig.savefig(out)
    plt.close(fig)


PHASES = [('eval (concurrent with search)', 't_eval_start', 't_eval_end', '#9c9c9c'),
          ('waiting for searchers + rewrite', 't_eval_end', 't_search_end', '#257de0'),
          ('tactic induction', 't_search_end', 't_induce_end', '#f47230'),
          ('recompute negatives', 't_induce_end', 't_negatives_end', '#00b894'),
          ('gradient updates (2048)', 't_fit_start', 't_fit_end', '#6a4ce2')]


def runtime_table(run):
    rows = []
    for m in run['metrics']:
        r = {'iteration': m['iteration'], 'total': m['t_end'] - m['t_start']}
        for label, a, b, _ in PHASES:
            r[label] = (m[b] - m[a]) if (a in m and b in m) else 0.0
        rows.append(r)
    return rows


def plot_runtime(runs, out):
    fig, axes = plt.subplots(1, len(runs), figsize=(12, 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, run) in zip(axes, runs.items()):
        rows = runtime_table(run)
        if not rows:
            continue
        x = [r['iteration'] for r in rows]
        bottom = np.zeros(len(rows))
        for label, _, _, color in PHASES:
            v = np.array([r[label] for r in rows]) / 60
            ax.bar(x, v, bottom=bottom, color=color, label=label, edgecolor='white', linewidth=1)
            bottom += v
        ax.set_title(LABELS[name], fontsize=10)
        ax.set_xlabel('iteration')
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('wall-clock minutes')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.savefig(out)
    plt.close(fig)


def plot_tactics(runs, out):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for name, run in runs.items():
        its = sorted(run['tactics'])
        if not its:
            continue
        ax.step(its, [len(run['tactics'][i]) for i in its], where='post', color=COLORS[name],
                linewidth=2, label=LABELS[name])
    ax.set_xlabel('iteration')
    ax.set_ylabel('number of induced tactics')
    ax.legend(fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def example_tactics_text(run):
    its = sorted(run['tactics'])
    if not its or not run['tactics'][its[-1]]:
        return 'No tactics were induced in this run (yet).\n'
    out = []
    first_seen = {}
    for i in its:
        for t in run['tactics'][i]:
            first_seen.setdefault(t.name, i)
    for t in run['tactics'][its[-1]]:
        out.append(f'# {t.name}  (first added at iteration {first_seen[t.name]}; '
                   f'{t.number_of_steps} steps, {t.number_of_parameters} parameters)')
        out.append(str(t))
        out.append('')
    return '\n'.join(out)


def example_proofs_text(run, max_per_domain=1):
    'Longest successful eval solution per domain from the latest in-loop/post-hoc evaluation.'
    from solution import Solution  # noqa: F401
    out = []
    for d in DOMAINS:
        files = sorted(glob.glob(os.path.join(run['path'], f'eval-episodes-{d}-*.pkl')),
                       key=lambda p: int(re.search(r'-(\d+)\.pkl$', p).group(1)))
        files += sorted(glob.glob(os.path.join(run['path'], 'posthoc-eval', f'eval-episodes-{d}-*.pkl')))
        best = None
        for p in files[::-1]:
            eps = [e for e in load_pickle(p) if e.success]
            if eps:
                best = (p, max(eps, key=lambda e: len(e.actions)))
                break
        out.append(f'=== {DOMAIN_TITLES[d]} ({d}) ===')
        if best is None:
            out.append('No successful evaluation episode in this domain.\n')
            continue
        p, e = best
        out.append(f'source: {os.path.relpath(p, run["path"])}')
        out.append(f'problem: {e.problem}')
        for i in range(0, len(e.actions), 2):
            arrow = e.actions[i]
            res = e.actions[i + 1] if i + 1 < len(e.actions) else '?'
            args = e.arguments[i + 1] if e.arguments and i + 1 < len(e.arguments) else []
            out.append(f'  {i // 2 + 1}. {arrow:<10} {res}    [args: {", ".join(map(str, args or []))}]')
        out.append('')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--eval-seeds', type=int, nargs=2, default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = {}
    for spec in args.runs:
        name, path = spec.split('=')
        runs[name] = load_run(path, args.eval_seeds)

    plot_learning_curves(runs, os.path.join(args.out, 'learning_curves.png'))
    x_final, rows = plot_domain_comparison(runs, os.path.join(args.out, 'domain_comparison.png'))
    plot_losses(runs, os.path.join(args.out, 'training_loss.png'))
    plot_runtime(runs, os.path.join(args.out, 'runtime_breakdown.png'))
    plot_tactics(runs, os.path.join(args.out, 'tactics_over_time.png'))

    summary = {'common_final_x': x_final, 'runs': {}}
    for name, run in runs.items():
        cfgp = os.path.join(run['path'], '.hydra', 'config.yaml')
        ms = run['metrics']
        summary['runs'][name] = {
            'path': run['path'],
            'config': open(cfgp).read() if os.path.exists(cfgp) else None,
            'iterations_completed': len(ms),
            'checkpoints': run['checkpoints'],
            'training_attempts': sum(m.get('new_episodes', 0) for m in ms),
            'training_successes': sum(m.get('new_successes', 0) for m in ms),
            'gradient_updates': sum(m.get('gradient_steps', 0) for m in ms),
            'wall_clock_hours': ((ms[-1]['t_end'] - ms[0]['t_start']) / 3600) if ms else 0,
            'n_tactics_final': ms[-1]['n_tactics'] if ms else 0,
            'curve': {d: run['curve'][d] for d in DOMAINS},
            'per_iteration': [{k: m.get(k) for k in ('iteration', 'eval_model_checkpoint',
                                                    'eval', 'new_episodes', 'new_successes',
                                                    'train_episodes', 'train_successful',
                                                    'n_tactics', 'gradient_steps', 'loss_mean',
                                                    'loss_first100', 'loss_last100',
                                                    'trainer_maxrss_mb',
                                                    'trainer_cuda_peak_fit_mb')} for m in ms],
            'runtime_seconds': runtime_table(run),
            'searchers': run['searchers'],
            'posthoc': {f'ckpt{k}_seeds{a}_{b}': v for (k, a, b), v in run['posthoc'].items()},
        }
        with open(os.path.join(args.out, f'example_tactics_{name}.txt'), 'w') as f:
            f.write(example_tactics_text(run))
        with open(os.path.join(args.out, f'example_proofs_{name}.txt'), 'w') as f:
            f.write(example_proofs_text(run))
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, default=str)

    # Plain-text table of the final comparison.
    lines = [f'Final comparison at x = {x_final} completed training iterations', '',
             '| domain | ' + ' | '.join(runs) + ' |', '|---|' + '---|' * len(runs)]
    for d in DOMAINS:
        cells = []
        for name in runs:
            p = [q for q in rows if q[0] == name and q[1] == d][0]
            cells.append(f'{p[3]}/{p[4]} ({p[3] / p[4]:.0%})')
        lines.append(f'| {d} | ' + ' | '.join(cells) + ' |')
    open(os.path.join(args.out, 'final_table.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
