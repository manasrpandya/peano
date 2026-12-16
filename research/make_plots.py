#!/usr/bin/env python3
"""Plots for the original-contribution experiments (static PNGs in results/plots/).

Palette: validated categorical slots 1-3 (blue, orange, aqua) on a white surface; text in
neutral inks; thin marks; one y-axis per chart. Missing inputs are skipped.
Usage: .venv/bin/python research/make_plots.py
"""
import collections
import json
import math
import os
import statistics as S

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = os.path.join(ROOT, 'results')
OUT = os.path.join(R, 'plots')
os.makedirs(OUT, exist_ok=True)
C = ['#257de0', '#f47230', '#00b894']
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'axes.axisbelow': True, 'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'legend.frameon': False,
                     'text.color': INK})


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def induction_scaling():
    p = os.path.join(R, 'induction_bench', 'scaling.json')
    if not os.path.exists(p):
        return
    rows = json.load(open(p))['rows']
    big = os.path.join(R, 'induction_bench', 'scaling_dedup_large.json')
    big = json.load(open(big))['rows'] if os.path.exists(big) else []
    impls = [('upstream', 'upstream (original)'), ('grouped', 'signature grouping (exact)'),
             ('grouped_dedup', 'grouping + slice dedup (exact)')]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (k, lab), col in zip(impls, C):
        xs = [r['target_slices'] for r in rows if k + '_seconds' in r]
        med = [S.median(r[k + '_seconds']) for r in rows if k + '_seconds' in r]
        lo = [m - min(r[k + '_seconds']) for m, r in zip(med, [r for r in rows if k + '_seconds' in r])]
        hi = [max(r[k + '_seconds']) - m for m, r in zip(med, [r for r in rows if k + '_seconds' in r])]
        ax.errorbar(xs, med, yerr=[lo, hi], color=col, lw=2, marker='o', ms=6, capsize=3, label=lab)
        dy = {'upstream': 7, 'grouped': -7}.get(k, 0)
        ax.annotate(f'{med[-1]:.2g} s', (xs[-1], med[-1]), xytext=(6, dy), textcoords='offset points',
                    va='center', color=INK2, fontsize=9)
    if big:
        xs = [r['target_slices'] for r in big if r['target_slices'] <= 10000]
        med = [S.median(r['grouped_dedup_seconds']) for r in big if r['target_slices'] <= 10000]
        ax.plot(xs, med, color=C[2], lw=1.5, ls='--', marker='o', mfc='white', ms=6,
                label='dedup, larger inputs (CPU shared with training)')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('candidate proof slices per induction call')
    ax.set_ylabel('wall-clock seconds per call (median of repeats)')
    ax.set_title('Tactic induction runtime (identical selected tactics)', loc='left', fontsize=11)
    ax.legend(loc='upper left', fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'induction_runtime.png'), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for (k, lab), col in zip(impls, C):
        xs = [r['target_slices'] for r in rows if k + '_peak_mb' in r]
        ys = [r[k + '_peak_mb'] for r in rows if k + '_peak_mb' in r]
        ax.plot(xs, ys, color=col, lw=5 if k == 'upstream' else 2, marker='o', ms=9 if k == 'upstream' else 6,
                label=lab + (' (same LGG list as upstream)' if k == 'grouped' else ''))
        if k == 'grouped':
            continue
        txt = f'{ys[-1]/1024:.1f} GB' if ys[-1] > 1024 else f'{ys[-1]:.1f} MB'
        ax.annotate(txt, (xs[-1], ys[-1]), xytext=(8, 0), textcoords='offset points',
                    va='center', color=INK2, fontsize=9)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('candidate proof slices per induction call')
    ax.set_ylabel('peak traced Python memory (MB)')
    ax.set_title('Tactic induction peak memory', loc='left', fontsize=11)
    ax.legend(loc='upper left', fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'induction_memory.png'), dpi=160); plt.close(fig)


def tactic_search():
    p = os.path.join(R, 'tactic_search', 'random_policy_search.json')
    if not os.path.exists(p):
        return
    rows = json.load(open(p))
    sets = [('none', 'no tactic'), ('compression', 'compression-selected: eval;rewrite'),
            ('cost_aware_beta5', 'cheapest runner-up: *1_id;rewrite')]
    doms = ['subst-eval', 'comb-like', 'one-step-add-eq', 'one-step-mul-eq', 'two-step-eq']
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    w = 0.26
    for si, ((k, lab), col) in enumerate(zip(sets, C)):
        for di, d in enumerate(doms):
            sub = [r for r in rows if r['set'] == k and r['domain'] == d]
            n, s = len(sub), sum(r['success'] for r in sub)
            lo, hi = wilson(s, n)
            x = di + (si - 1) * (w + 0.02)
            ax.bar(x, 100 * s / n, width=w, color=col, label=lab if di == 0 else None)
            ax.errorbar(x, 100 * s / n, yerr=[[100 * (s / n - lo)], [100 * (hi - s / n)]], color=INK2, capsize=2, lw=1)
            ax.text(x, 100 * hi + 1.5, str(s), ha='center', fontsize=8, color=INK2)
    ax.set_xticks(range(len(doms))); ax.set_xticklabels(doms)
    ax.set_ylabel('solved / 100 problems (%), 95% Wilson CI')
    ax.set_ylim(0, 100); ax.grid(axis='x', visible=False)
    ax.set_title('Fixed random policy, same search budget: effect of the tactic choice', loc='left', fontsize=11)
    ax.legend(loc='upper right', fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'tactic_choice_search.png'), dpi=160); plt.close(fig)


def offline_policy():
    p = os.path.join(R, 'offline_policy', 'results.jsonl')
    if not os.path.exists(p):
        return
    rows = [json.loads(l) for l in open(p)]
    conds = [('single', 'R2'), ('multi', 'R2'), ('single', 'R2+R1x'), ('multi', 'R2+R1x'), ('single_noaug', 'R2')]
    labels = ['single-positive\nR2 data', 'multi-positive\nR2 data', 'single-positive\nR2+R1 data',
              'multi-positive\nR2+R1 data', 'single-positive\nno augmentation']
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for i, (c, d) in enumerate(conds):
        v = [100 * r['heldout']['all']['acc_recorded'] for r in rows if r['condition'] == c and r['data'] == d]
        if not v:
            continue
        col = C[0] if c == 'single' else (C[1] if c == 'multi' else C[2])
        ax.scatter([i] * len(v), v, s=28, color=col, alpha=0.55, edgecolor='white', linewidth=1, zorder=3)
        m = S.mean(v); sd = S.stdev(v) if len(v) > 1 else 0
        ax.errorbar(i + 0.18, m, yerr=sd, color=INK, marker='D', ms=5, capsize=3, lw=1.2, zorder=4)
        ax.text(i + 0.28, m, f'{m:.1f}', va='center', fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(labels, fontsize=8.5)
    n = len({r['seed'] for r in rows})
    ax.set_ylabel('held-out top-1 accuracy (%)')
    ax.set_title(f'Contrastive policy, matched 2048 steps ({n} seeds; dots = seeds, diamond = mean ± SD)',
                 loc='left', fontsize=10.5)
    ax.grid(axis='x', visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'offline_policy.png'), dpi=160); plt.close(fig)


if __name__ == '__main__':
    induction_scaling(); tactic_search(); offline_policy()
    print(sorted(os.listdir(OUT)))
