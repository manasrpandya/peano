# Peano: reproduction and extensions (course project)

A reproduction study and three original experiments built on
**Peano: Learning Formal Mathematical Reasoning** (Poesia & Goodman, 2023;
[arXiv 2211.15864](https://arxiv.org/abs/2211.15864)). It is a fork of the authors' repository
[gpoesia/peano](https://github.com/gpoesia/peano) at commit `103c7d1`. The original README is kept
verbatim in [`README_UPSTREAM.md`](README_UPSTREAM.md).

Peano is a formal environment with a finite action space for school algebra. An agent learns from
scratch with a contrastive policy (ConPoLe), guided by beam search, and **induces tactics** (reusable
proof abstractions found by anti-unifying slices of its own solutions).

## What is in this fork

| Part | Where | Summary |
|---|---|---|
| Compatibility fixes | commits `676fd53`, `76b2ed7`, `reproduction/patches/01-*`, `03-*` | PyTorch ≥ 2.6 checkpoint loading, single-GPU device bug, a resume bug that skipped search after restarting from a checkpoint, curriculum script covering only 3 of 5 sections |
| Reproduction infrastructure | commits `551b7ac`, `ac7a2be`, `reproduction/` | instrumentation (`metrics.jsonl`), optional seeding so matched runs see identical problems, post-hoc evaluation, analysis, cloud runners |
| **C1: exact fast tactic induction** | `learning/tactic_induction_fast.py`, tests in `learning/test_tactic_induction_fast.py` | drop-in replacement for `induce_tactics` with **identical output** (selection, scores, order). Signature grouping plus order-preserving deduplication of identical slices: ≈270× faster and ≈500× less memory at 4,000 slices |
| C2: compute-aware tactic selection | `research/tactic_costs.py`, `research/tactic_search_ablation.py` | measured the execution cost and branching of candidate tactics. Negative result: compression already selects the most useful tactic |
| C3: multi-positive contrastive learning | `research/offline_policy.py` | matched-compute offline experiment with a data-vs-loss control and an augmentation ablation. Null result |
| Generalization benchmark | `research/generalization.py` | unseen problem structures, with a solvability check that separates environment limits from policy failures. Agents transfer to larger numbers and deeper nesting, not to reordered equations |
| Memory guard | `research/memguard.py` | the released tactic execution can grow to ≈9.5 GB on some problems; opt-in per-problem guard for evaluation |
| Results | [`results/README.md`](results/README.md), [`FINAL_HANDOFF.md`](FINAL_HANDOFF.md) | analysis and summary; every table is generated from raw files |

Reproduction scope and deviations from the paper and upstream configuration are documented in
[`REPRODUCTION.md`](REPRODUCTION.md). It is a **reduced-budget, single-seed reproduction**, not a full one.

**Headline results** (details in [`FINAL_HANDOFF.md`](FINAL_HANDOFF.md)):
- Tactic induction is what unlocks equations: at checkpoint 33, R2 (with tactics) solves 100/100
  one-step and 76/100 two-step equations; R1 (without) only degenerate ones (`x+0=k`): 18/100 and
  30/100 one-step, 1/100 two-step (`x·1+0=2`).
- The curriculum reconstructed from tactic dependencies is closer to the Khan Academy order than
  random (33% vs 50% of maximal inversions; 99% CIs disjoint). Reproduced.
- A second-generation agent trained on that curriculum did **not** learn faster (not reproduced).
- C1: ≈270× faster, ≈500× less memory at 4,000 slices, identical output; C2 negative; C3 null.

## Setup

Python 3.10, PyTorch 2.14.1 (CUDA 12.6 wheels), Rust 1.99. Exact package versions are in
`reproduction/requirements-lock.txt`.

```sh
uv python install 3.10 && uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
grep -v -E '^(torch|triton|nvidia-|cuda-)' reproduction/requirements-lock.txt > /tmp/req.txt
uv pip install --python .venv/bin/python -r /tmp/req.txt
cd environment && PYO3_PYTHON=$PWD/../.venv/bin/python cargo build --release && cd ..
ln -sf ../environment/target/release/libpeano.so learning/peano.so
```

## Reproducing our results

```sh
# tests (upstream + ours)
cd learning && ../.venv/bin/python -m pytest -q tactics.py solution.py policy.py domain.py test_tactic_induction_fast.py
# matched training runs (R1 = no tactic induction, R2 = with); resumable
reproduction/run_trainer.sh pilot_R2 '++trainer.seed=0' '++trainer.gpus=[0,0]' trainer.batch_size=250 \
    trainer.n_searchers=1 'eval_interval=[0,20]' trainer.induce_tactics=true   # R1: induce_tactics=false
# post-hoc evaluation of a checkpoint on the paper-size evaluation set (100 problems/section)
.venv/bin/python reproduction/eval_checkpoint.py --run reproduction/runs/pilot_R2 --checkpoint K --seeds 0 100
# original experiments (each script's docstring has its exact command)
cd learning && PYTHONHASHSEED=0 ../.venv/bin/python ../research/bench_induction.py --out ../results/induction_bench
# tables and plots
.venv/bin/python research/summarize_results.py && .venv/bin/python research/make_plots.py
```

To use the fast induction in training, set `trainer.induction_impl=exact_dedup`.

## License

MIT, as in the upstream repository (`LICENSE`).
