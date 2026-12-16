# Peano reproduction log

Course project reproduction of Poesia & Goodman, *Peano: Learning Formal Mathematical Reasoning*
(arXiv 2211.15864). Upstream: https://github.com/gpoesia/peano at commit
`103c7d15aaced1a12f3d4125cb0751ff1e847390` (the README states the repo is frozen at the paper version).

**Status (2026-12-09): preliminary, reduced-budget reproduction of R1 and R2 in progress.
No full reproduction has been performed yet.** Results live in `reproduction/results/` and
`progress_video/`; every number there is produced by `reproduction/analyze.py` from raw run files.

## 1. Environment

| Item | Value |
|---|---|
| Machine | Laptop, AMD Ryzen 5 5500H (4 cores / 8 threads), 13 GiB RAM (+8 GiB swap), NVIDIA RTX 2050 4 GB (sm_86), driver 615.71.09, Linux 6.18 |
| Python | 3.10.22 (uv-managed venv `.venv`) |
| PyTorch | 2.14.1+cu126 (CUDA 12.6 wheels) |
| Rust | rustc/cargo 1.99.0; crates from the committed `Cargo.lock` (PyO3 0.18.2) — no changes needed |
| Exact Python packages | `reproduction/requirements-lock.txt` |

Setup commands (from repo root):
```sh
uv python install 3.10 && uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python altair bottle hydra-core numpy omegaconf sympy tqdm wandb psutil matplotlib pandas pytest
# (or: uv pip install --python .venv/bin/python -r reproduction/requirements-lock.txt --index-url ... )
cd environment && PYO3_PYTHON=$PWD/../.venv/bin/python ~/.cargo/bin/cargo build --release && cd ..
ln -sf ../environment/target/release/libpeano.so learning/peano.so
.venv/bin/python -c "import sys; sys.path.insert(0,'learning'); import peano, torch; print(torch.cuda.is_available())"
# apply our patches to a clean upstream checkout:
git apply reproduction/patches/01-compat-and-resume-fix.patch reproduction/patches/02-instrumentation-and-seeding.patch reproduction/patches/03-curriculum-5-domains.patch
```
`transformers` (in `learning/requirements.txt`) is only needed by unused models (`DecisionTransformer`) and is not installed.

Tests: `cd learning && ../.venv/bin/python -m pytest -q tactics.py solution.py policy.py search.py domain.py`
→ 16 passed (the extra "error" is `search.py:test_search_heuristic_hyperparams`, a helper with
positional arguments that pytest mis-collects). `cargo test --lib` does **not compile** upstream:
`universe.rs:776-816` call a removed `EGraphUniverse::apply` (pre-existing; library unaffected).

## 2. Modifications (all as patches against upstream; none changes the mathematics, model, loss, search or tactic scoring)

### 01 — compatibility and bug fixes (`reproduction/patches/01-compat-and-resume-fix.patch`)
1. `torch.load(..., weights_only=False)` in `trainer.py` and `search.py`: PyTorch ≥ 2.6 refuses to unpickle the full-module checkpoints the trainer writes.
2. `TrainerAgent._get_searcher_device`: with a single GPU (`gpus=[0]`, as in the README) the original `x % (len(gpus)-1)` divides by zero. Now the single GPU is shared. (Repeated IDs such as `gpus=[0,0]` also work without the fix.)
3. Resume bug: `episodes_iteration = i` → `it`. With the original line, restarting from checkpoint *k* marked the previous iteration's episodes as belonging to the resumed iteration, so the trainer **skipped search and evaluation** and retrained on stale data. Verified fixed (smoke2 run).

### 02 — measurement and reproducibility (`02-instrumentation-and-seeding.patch`)
4. `learning/repro_instrument.py` + timing hooks in `trainer.py`: per-iteration `metrics.jsonl` (phase timestamps, eval counts, episodes, tactics, loss summary, peak RSS/VRAM), `losses-<it>.json` (every gradient step), and `rollouts/it*/searcher*.pt.timing.json` (per-searcher time, device, solved, seeds, RSS, VRAM). Measurement only.
5. Optional `trainer.seed`: seeds Python/NumPy/Torch before the model is created (original: unseeded), so R1 and R2 start from identical weights.
6. When `trainer.seed` is set, training seeds are drawn (uniformly with replacement from the same range, like the original `random.choices`) from a dedicated RNG keyed by (seed, iteration, searcher). The original used the global `random` module, which `domain.generate_derivation` reseeds on every problem and evaluation/training consume, so matched runs would train on different problems after iteration 0.

### Environment variable (no code change)
7. `PYTHONHASHSEED=0` (set in `reproduction/run_trainer.sh`) as a precaution. The first pilot launch (R1 29 vs R2 32 solved at iteration 0 on identical problems) was aborted and archived in `reproduction/runs/aborted/`; we first attributed the difference to hash randomization, but the actual cause was unseeded torch RNG in spawned searchers (7b).

### Searcher seeding (part of patch 02)
7b. **Finding:** `torch.initial_seed()` differs in every new process in this PyTorch version, so the
iteration-0 `RandomPolicy` searchers (which use `torch.rand`) gave different episodes for identical
problems (R1 vs R2: 99 of 125 episodes differed; second aborted launch, `runs/aborted/pilot_v2_*`).
`spawn_searcher` now calls `torch.manual_seed(seed·1000003 + iteration·1000 + rank)` when
`trainer.seed` is set. **Verified:** R1 and R2 then produced identical iteration-0 episodes
(32/250 solved each) and identical iteration-0 evaluations.

### Confound in the original ablation (not changed)
With `induce_tactics: false` the trainer also skips `recompute_negatives`, so R1 trains on the
negatives recorded during beam search, while R2 recomputes them after rewriting. After
`Episode.cleanup` drops unnecessary steps, the recorded negatives can be stale. Measured on our
identical iteration-0 data: 7 of 142 solution steps (3 of 32 episodes) have different negative sets
(688 vs 626 negatives in total). Hence R1 and R2 checkpoints already differ after iteration 0
even though R2 induced no tactic yet. We keep the original behaviour (it is what the released
code compares) and report it.

### 03 — curriculum script (`03-curriculum-5-domains.patch`, for R3)
8. `compute_tactics_dependencies` used `s.arrow`; `Step` stores `arrows` → AttributeError. Fixed to iterate `s.arrows`.
9. The section order map had only 3 of the 5 domains used by the released trainer config → KeyError. Extended to the 5 sections of paper Table 1. Hard-coded `/mnt/fs5/...` paths in `config/curriculum.yaml` must be overridden on the command line.

## 3. Hardware benchmarks (measured)

| Workload | Measurement |
|---|---|
| Random-policy beam search (iteration-0 searchers) | 0.24 s / problem (CPU) |
| Neural policy beam search, 1000 nodes / depth 18, GPU, 1 process | 4.3–5.1 s / problem (unsolved), 87 MB VRAM allocated |
| Same on CPU (1, 2, 4 threads) | 21.7 / 20.8 / 17.5–21.8 s / problem |
| 2 / 4 concurrent GPU processes | each 2× / 4× slower; GPU util 98% with ONE process → aggregate throughput fixed at ≈0.22 unsolved problems/s |
| Gradient updates (`fit`), GPU | 17.6 ms / step → ≈36 s per 2048 steps; peak 100 MB allocated |
| Process memory | trainer ≈1.0–1.3 GB RSS; searcher ≈0.55–0.97 GB RSS; CUDA context ≈300 MB VRAM each, trainer reserves up to ≈1.35 GB VRAM |
| Tactic induction, iteration 0 (36 slices) | < 0.01 s (grows O(slices²)) |

Consequence: the network is small but evaluated sequentially at every beam node (latency-bound
GRU kernels), so a faster/larger GPU will not automatically help; more GPUs (or more CPU
cores) would. Estimated cost of the released configuration on this laptop: ≈350–750 neural
searches per iteration × ≈4.5 s ≈ 30–55 min/iteration while most problems fail → 50 iterations
× 2 conditions is infeasible before the deadline.

## 4. Experiments

### Reproduction matrix (from the paper)

| ID | Experiment | Paper reference | Status |
|---|---|---|---|
| R1 | Bare ConPoLe agent on the 5-section mixture, success per section over iterations | Fig. 2(a), §6.1 | preliminary pilot running |
| R2 | ConPoLe + tactic induction | Fig. 2(b), §7.2 | preliminary pilot running |
| R3 | Tactic dependency graph → induced curriculum; inversions vs Khan Academy order vs random orderings (99% bootstrap CIs) | §8, Fig. 7 | script fixed (patch 03); needs a finished R2 run |
| R4 | Second-generation agent trained on the reconstructed curriculum (3 sections, advance at 90%) | Fig. 2(c), §8.1 | needs R3 outputs (`load(...)` domains) |

### R3 / R4 commands (prepared; verified end-to-end on smoke-test data only)

```sh
# R3: curriculum reconstruction from a finished R2 run at iteration K (patch 03 required)
cd learning && PYTHONHASHSEED=0 ../.venv/bin/python curriculum.py \
   tactics=../reproduction/runs/<R2>/tactics-K.pkl episodes=../reproduction/runs/<R2>/episodes-K.pkl \
   inversions_plot=../reproduction/results/r3/inversions.png curriculum_plot=../reproduction/results/r3/curriculum.png \
   "output_sections='../reproduction/results/r3/induced-section-{}.pkl'"
# prints: tactic dependencies, #sections, max inversions, 99% CI of inversions (induced vs random shuffles)
# (needs vl-convert-python for PNG export; it is in requirements-lock.txt)

# R4: second-generation agent on the induced curriculum (advance when train success >= 0.9)
reproduction/run_trainer.sh R4 '++trainer.seed=0' '++trainer.gpus=[cpu,0,0]' \
   'trainer.train_domains=[load(<abs>/induced-section-0.pkl),load(<abs>/induced-section-1.pkl),load(<abs>/induced-section-2.pkl)]' \
   trainer.passing_grade=0.9 trainer.induce_tactics=true ...same budget as the R2 run it is compared with...
```
The paper compares the R4 learning curve with R2 (Fig. 2c vs 2b): "learns to solve the last
section significantly earlier" (§8.1, paraphrased by our paper extraction; verify against the PDF).

### Pilot (preliminary) configuration — identical for R1 and R2 except `induce_tactics`

```sh
reproduction/run_trainer.sh pilot_R1 '++trainer.seed=0' '++trainer.gpus=[cpu,0,0]' trainer.iterations=50 \
   trainer.batch_size=125 trainer.n_searchers=2 'eval_interval=[0,20]' trainer.induce_tactics=false
reproduction/run_trainer.sh pilot_R2 ... trainer.induce_tactics=true
```

| Setting | Released config | Pilot | Why |
|---|---|---|---|
| Training problems / iteration | 5 searchers × 50 = 250 (paper text: 500) | 2 searchers × 125 = **250** | RAM allows ≈6 processes for two concurrent runs |
| Searcher devices | one GPU each | searcher 0 on CPU, searcher 1 + trainer on the GPU | GPU is saturated by one process; CPU adds throughput |
| Evaluation problems | seeds 0–99 per domain (500) | seeds **0–19** per domain (100) | evaluation is the dominant cost |
| Iterations | 50 | run concurrently until the deadline; compared at the last common iteration | time |
| Seeds | unseeded | `seed=0`, deterministic training-seed schedule, `PYTHONHASHSEED=0` | matched comparison |
| Everything else (model, loss, lr, 2048 steps, beam 56 × depth 18, ε=0.1, tactics 3/iter, min score 50, accumulate) | — | unchanged | — |

**Mid-run configuration changes (logged in `runs/pilot_R*/commands.log`, Hydra configs of each
launch kept in `.hydra-launch-*`).** Applied identically to R1 and R2; problems per iteration,
model, search budget and gradient budget unchanged:
1. Iterations 0–1: `gpus=[cpu,0,0]`, 2 searchers × 125 (searcher 0 on CPU). Measured: CPU searcher
   26 s/problem vs GPU searcher 12.6 s/problem → the CPU searcher was the straggler (iteration 1
   took 55–57 min, GPU idle for the last ~30 min).
2. From iteration 2: resumed from `1.pt` with `gpus=[0,0]`, **1 searcher × 250** problems, and
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. (A brief launch with 2 GPU searchers was
   stopped after ~1 min because 6 CUDA processes approached the 4 GB VRAM limit: 3.46 GB used,
   trainers previously grew to 1.35 GB each.) The training-seed schedule is keyed by
   (seed, iteration, searcher index), so from iteration 2 the problems differ from what a 2-searcher
   schedule would have drawn, but remain identical between R1 and R2. The completed
   `eval-episodes-subst-eval-2.pkl` computed before the switch (same checkpoint `1.pt`) was reused.

Remaining non-determinism: CPU vs GPU floating point and cuDNN; checkpoint restoration does not
restore RNG states (Adam state is re-created at every `fit` by design, so nothing else is lost).

## 5. Results

See `reproduction/results/pilot/` (generated) and `progress_video/results_summary.md`.
Original-paper results are qualitative (paper §6.1, §7.2): the bare agent eventually solves the
first two sections but stagnates on the three equation sections; with tactic induction the agent
eventually solves all five. These are the paper's claims, **not** our measurements.

## 6. Known issues

* Empty training set crash: if no searched problem is solved before the first `fit` (possible with tiny batches), `ContrastivePolicy.get_loss` calls `torch.stack([])` → RuntimeError (seen in `runs/smoke`). Not hit with 250 problems/iteration.
* In-loop evaluation at iteration `it` measures checkpoint `(it-1).pt`; the last checkpoint is never evaluated by the trainer → `reproduction/eval_checkpoint.py`.
* `config/analysis.yaml`, `config/curriculum.yaml` contain hard-coded `/mnt/fs5/...` paths.
* Rust unit tests do not compile (see §1).
* Embedding depends on batch padding (see ARCHITECTURE.md §4) — original behaviour, kept.
