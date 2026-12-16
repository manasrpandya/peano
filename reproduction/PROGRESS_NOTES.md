# Progress notes (checkpoint before laptop suspend, 2026-12-09 ~09:40)

Upstream commit: 103c7d15aaced1a12f3d4125cb0751ff1e847390 (gpoesia/peano, branch `reproduction`).

## Done
- Env: `.venv` (Python 3.10.22, uv), torch 2.14.1+cu126, CUDA OK on RTX 2050 (sm_86).
  Rust 1.99 at ~/.cargo/bin (not on PATH). `cargo build --release` OK with locked PyO3 0.18.2.
  `learning/peano.so -> ../environment/target/release/libpeano.so`.
- Tests: Python 16/16 pass (search.py::test_search_heuristic_hyperparams is a helper, not a test).
  Rust test module does not compile (stale `EGraphUniverse::apply`, universe.rs:776-816) - upstream rot.
- Patch 01 (staged): torch.load weights_only=False; single-GPU searcher device; resume bug
  (`episodes_iteration = i` -> `it`).
- Patch 02 (unstaged): learning/repro_instrument.py + timing/metrics.jsonl/losses-<it>.json + optional `trainer.seed`.
- Phase 2 validation: reproduction/results/validation (all 5 domains replay-verified;
  random policy @1000 nodes: 27/12/18/18/0 of 100).
- Smoke test reproduction/runs/smoke: crashed in fit with 0/10 successes (empty batch -> torch.stack error).

## Benchmarks
- Neural beam search (1000 nodes, depth 18): GPU ~4-5 s/problem, CPU ~20 s/problem (threads don't help).
- GPU saturated by ONE process (98% util); N concurrent processes each run N x slower -> fixed throughput
  ~0.22 failed-problems/s. VRAM per process: 87 MB allocated + ~300 MB context. RAM ~750 MB/process.
- Random-policy search (iteration 0) ~0.2 s/problem.
- Full original config estimate: ~50 min/iteration/condition -> infeasible locally; need reduced pilot.

## Paper vs repo
- Paper Sec 6.1: train after every batch of 500 problems; repo config: 5 searchers x 50 = 250.

## Next
1. Gradient-step timing (bench_fit.py was interrupted).
2. Decouple training seed schedule from global RNG (eval/generate_derivation reseed `random`) so R1/R2 match.
3. Launch R1 (induce_tactics=false) and R2 concurrently, gpus=[0,0], reduced iterations / eval seeds.
4. Post-hoc final-checkpoint eval script, analysis script, ARCHITECTURE.md, REPRODUCTION.md, progress_video/.

# Update 2026-12-09 ~11:15 (usage limit reached)

## Running now (detached, survive the Claude session; NOT a laptop suspend)
- reproduction/runs/pilot_R1 (induce_tactics=false) and pilot_R2 (true), launched 11:11.
  Command: reproduction/run_trainer.sh pilot_R{1,2} ++trainer.seed=0 '++trainer.gpus=[cpu,0,0]'
  trainer.iterations=50 trainer.batch_size=125 trainer.n_searchers=2 'eval_interval=[0,20]' trainer.induce_tactics=...
  Deviations from released config: 2 searchers x 125 (=250/iter, same total) instead of 5 x 50;
  in-loop eval 20 seeds/domain (0-19) instead of 100; seeded (seed=0) with deterministic training-seed schedule.
  Verified: R1 and R2 drew identical iteration-0 training seeds.
- reproduction/monitor.sh -> reproduction/results/resources.csv (every 30 s). Stop: pkill -f monitor.sh
- Stop pilots: pkill -f "trainer.py hydra.run.dir=.*pilot_R"

## Verified since last note
- fit: 17.6 ms/step on GPU (2048 steps ~ 36 s), ~100 MB VRAM. Random-policy search 0.24 s/problem.
- Smoke test smoke2 (2 iterations + resume) passed: search, tactic induction, finite loss, params updated,
  checkpoint save/load, resume performs fresh search/eval (resume fix works).
- Restoration audit: restores weights, episodes, tactics, seed schedule; Adam is re-created every fit anyway;
  Python/NumPy/Torch RNG states NOT restored -> resumed runs statistically equivalent, not bit-identical.
- curriculum.py bugs confirmed: `s.arrow` (Step has `.arrows`), 3-domain khan_academy_order, hardcoded paths.
- Embedding quirk: ContrastivePolicy.embed_raw pads batches without packing and reads position 0 of a
  bidirectional GRU, so an arrow's embedding depends on the other strings in its batch (original behaviour).

## Scripts ready
- reproduction/eval_checkpoint.py  (explicit eval of k.pt + tactics-k.pkl; trainer never evaluates the last ckpt)
- reproduction/analyze.py  (learning curves, domain comparison, loss, runtime, tactics, examples, summary.json)
  .venv/bin/python reproduction/analyze.py --runs R1=reproduction/runs/pilot_R1 R2=reproduction/runs/pilot_R2 \
      --out reproduction/results/pilot --eval-seeds 0 20
  (analyze.py not yet executed on real data - test it first.)

## Still to do
1. When both pilots have >= N common iterations: stop or keep going; run eval_checkpoint.py on the last common
   checkpoint with --seeds 0 20 (and 0 100 if time), then analyze.py.
2. ARCHITECTURE.md, REPRODUCTION.md, progress_video/ (results_summary, experiment_configurations,
   learning_curves.png, domain_comparison.png, example_proof.txt, example_tactics.txt, limitations.md).
3. Phase 6: fix curriculum.py for 5 domains (R3), R4 config; tactic-induction diagnostics (slice/LGG counts,
   pairs sharing arrow signature) from saved episodes for the future-work decision.

# Update 2026-12-09 13:05
- Pilots restarted twice (archived in runs/aborted/): v1 (hash seed suspicion), v2 (torch RNG unseeded in
  spawned searchers -> fixed with torch_seed in spawn_searcher). v3 = current pilot_R1/pilot_R2, started 11:50.
  Verified identical iteration-0 episodes/evals in R1 and R2.
- From iteration 2: 1 searcher x 250 on GPU, gpus=[0,0], expandable_segments (see REPRODUCTION.md).
  Iterations 0-1 took 14 and 55-57 min.
- R2 induced tactic000 = eval;rewrite at iteration 1.
- Docs written: ARCHITECTURE.md, REPRODUCTION.md, progress_video/{experiment_configurations,limitations,results_summary(partial)}.md
- Stop runs ONLY with reproduction/stop_runs.sh (pkill -f matches the calling shell).
- Analysis: .venv/bin/python reproduction/analyze.py --runs R1=reproduction/runs/pilot_R1 R2=reproduction/runs/pilot_R2 --out reproduction/results/pilot
