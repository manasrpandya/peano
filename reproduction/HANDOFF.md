# HANDOFF — Peano reproduction (updated 2026-12-09 evening)

Read this first, then `REPRODUCTION.md`, `ARCHITECTURE.md`, `reproduction/PROGRESS_NOTES.md`.

## Where things stand
- **Local training is STOPPED** (user needs the laptop). No Peano processes running; GPU free.
- R1 (bare ConPoLe, `induce_tactics=false`) and R2 (+ tactic induction) are **matched at 4 completed
  iterations**: latest complete checkpoint `3.pt` in both `reproduction/runs/pilot_R1` and `pilot_R2`.
  Verified with `reproduction/verify_state.py` (writes `STATE.json` with SHA-256 of every file):
  R1 1000 episodes / 222 solved / 0 tactics; R2 1000 episodes / 272 solved / tactics
  `tactic000 = eval;rewrite`, `tactic001 = tactic000;tactic000`. Metrics for iterations 0–3 in both.
  R2 also has a valid reusable cache `eval-episodes-subst-eval-4.pkl` (evaluation of 3.pt).
- **Immutable backup:** `reproduction/backups/local-state-at-stop-20261209T1424.tar.gz` (+ `.sha256`, read-only;
  contains `runs/` and `results/`).
- Eval so far (n=20/domain, eval at iteration *it* measures checkpoint *it-1*): after 2 completed iterations
  R1 vs R2 = subst-eval 15 vs 20, comb-like 3 vs 5, add-eq 5 vs 5, mul-eq 9 vs 8, two-step 0 vs 0;
  R2 at iteration 3 (ckpt 2.pt): subst 20, comb-like 12. Run `analyze.py` for the full table.
- Pilot config (identical R1/R2): seed=0, 250 training problems/iteration (from iteration 2: 1 searcher × 250,
  `gpus=[0,0]`), eval seeds 0–19 per domain, everything else = released config. Iterations 0–1 used
  2 × 125 with one CPU searcher (documented in REPRODUCTION.md "Mid-run configuration changes").
- Iteration time on the laptop (both runs sharing the RTX 2050): 37–45 min.

## Modal status update (latest)
- Upload fixed: single small files and tarballs upload fine (36 MB in ~2 min). The earlier hang was the
  directory upload. Tarballs `/upload/pilot_R1.tar.gz` (sha256 353e03aa…66dd5) on `peano-r1` and
  `/upload/pilot_R2.tar.gz` on `peano-r2` (created). Not yet extracted:
  `modal run reproduction/cloud/modal_app.py::restore --cond R1 --sha <sha>` (CPU function, verifies STATE.json).
  R2 sha256 f51fa5e73d126b077a09157cb9158410b67c70afb3f80145058a2b3605ae1e4b;
  R1 sha256 353e03aa4b21e5ffff7ce09a2a4436d99bae550fdab8ea92da14bd25ad066dd5.
  (Tarballs were built in the session scratchpad; rebuild with `tar -C reproduction/cloud/stage/<C> -czf … runs/pilot_<C>` if needed.)
- Modal client 1.7.0 refuses Python 3.10 images → dedicated venv pinned to **modal==1.6.4** (keeps Python 3.10
  = local; 3.11 changed the str hash algorithm, which could change set ordering vs iterations 0–3).
- **Image builds succeed** (Rust lib compiles, `import peano, torch` OK).
- **BLOCKER:** `InvalidError: Please add a payment method to use L4 GPU functions.` The user must add a payment
  method to hesse-research (and ideally set a workspace spend limit) before any GPU run. Nothing GPU billed.
- progress_video/ completed from the matched local state (eval after 3 completed iterations).

## Modal migration (original plan)
- **Workspace: hesse-research ONLY** (never the manasrpandya workspace, never `~/.modal.toml`).
  Always: `export MODAL_CONFIG_PATH=$HOME/.config/modal-peano/config.toml` and use
  `~/.venvs/modal-peano/bin/modal` (client 1.7.0). Verified `modal profile current` → `hesse-research`.
  Never print tokens; don't activate profiles or edit config files.
- Budget: ≤ $30 credits (user must confirm the real balance in the dashboard; the CLI cannot show it);
  keep ≈ $5 in reserve. Prices (modal.com/pricing, 2026-12-09): L4 $0.000206/s, CPU $0.0000131/physical core/s,
  memory $0.00000222/GiB/s → **≈ $1.03/h per container** (L4 + 4 cores + 12 GiB). Functions are preemptible
  (retries + resume needed); Sandboxes are 3× (don't use).
- App: `reproduction/cloud/modal_app.py` (written, **not yet built or run**). Image compiles Rust 1.99.0 +
  exact pinned Python deps; per-condition volumes `peano-r1`/`peano-r2` mounted at `/vol`, run dir
  `/vol/runs/pilot_<cond>`; watcher commits the volume after each complete checkpoint, stops at a checkpoint
  boundary after `max_hours`, lock file per condition, `retries=2`, `timeout=6h`, `max_containers=1`.
  Entry: `modal run --detach reproduction/cloud/modal_app.py::launch --conds R1,R2 --target-iterations 5 --max-hours 1.0`
  (`--target-iterations` is the total iteration count: resuming after 3.pt the trainer runs
  `range(4, target)`, so `--target-iterations 5` = exactly one benchmark iteration, writing 4.pt).
- Upload state: staged copies (without wandb dirs) in `reproduction/cloud/stage/{R1,R2}/runs/pilot_*`.
  **`modal volume put peano-r1 ... /runs` hung for 2 h with zero files transferred** (killed). Volume
  `peano-r1` exists but is empty; `peano-r2` not created yet.
  Next attempt: tar each stage dir into ONE file and `volume put` that single file (with a `timeout`),
  then extract inside a cheap CPU-only Modal function; or first test with a tiny file to diagnose
  network/hang (`timeout 120 modal volume put peano-r1 <small file> /test.txt`).
- Then: build image (`modal run` builds it), run 1-iteration benchmark per condition on L4, record
  search/eval/fit/induction times, peak VRAM/RAM (`modal_resources.csv`, `metrics.jsonl`), cost/iteration,
  compare with local; then project how many matched iterations fit in ≈ $25 and launch detached.

## For the progress video (deadline 2026-12-10)
- `reproduction/analyze.py --runs R1=<dir> R2=<dir> --out reproduction/results/pilot` → learning curves,
  domain comparison, loss, runtime, tactics, example proofs/tactics, `summary.json`, `final_table.md`.
- Final-checkpoint evaluation (trainer never evaluates the last checkpoint):
  `reproduction/eval_checkpoint.py --run <dir> --checkpoint K --seeds 0 20` (or Modal `eval_r1/eval_r2`).
- Still to write: `progress_video/{learning_curves.png, domain_comparison.png, example_proof.txt,
  example_tactics.txt}` (copy from analysis output) and fill sections 3–4 of `progress_video/results_summary.md`.
  Already written: `experiment_configurations.md`, `limitations.md`, sections 1–2 of `results_summary.md`.

## Gotchas
- Never `pkill -f <pattern>`: it matches the invoking shell. Use `reproduction/stop_runs.sh` or kill PIDs.
- The `rtk` hook rewrites `ps`/`grep`/`git diff` output; use `rtk proxy <cmd>` for raw output and
  regenerate patches with `rtk proxy git diff`.
- zsh: quote hydra list overrides (`'++trainer.gpus=[0,0]'`); `$var` with spaces isn't word-split.
- Patches 01–03 in `reproduction/patches/` apply cleanly to upstream 103c7d1 (verified).
