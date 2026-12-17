# Session state (written 2026-12-16 ~23:00 EAT, before context compaction)

Read with: results/README.md, REPRODUCTION.md, results/RESULTS_TABLES.md, results/reproduction/summary.md.

## Deadline / permissions
- Final submission & presentation 2026-12-18. User approved local RTX 2050 use until 2026-12-17 ~18:00.
- No paid compute (Modal) without permission. Kaggle GPU/CPU kernels sat QUEUED for hours (max 2 concurrent
  batch GPU sessions, queued ones count). Backup kernel `manasrajanpandya/peano-eval-ckpt3` (eval of 3.pt, seeds 0-100) still queued; delete it if it never matters.
- Public fork: https://github.com/manasrpandya/peano (branch `reproduction` = default). Push with
  `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push fork reproduction`
  (remote `fork` is HTTPS; SSH not set up). Commits use the GitHub no-reply email
  149749384+manasrpandya@users.noreply.github.com (personal email must not be published):
  run future commits with `-c user.name="Manas Pandya" -c user.email=149749384+manasrpandya@users.noreply.github.com`.
- User asked: no final slides/report yet (requested separately).

## Running now
- Local training R1 (pilot_R1, induce_tactics=false) + R2 (pilot_R2, true), resumed 17:45 Dec 16 from 3.pt,
  identical config: seed 0, 1 searcher x 250 problems/iter, gpus=[0,0], eval seeds 0-19.
  At ~22:45: R1 ckpt 0..6 (~37 min/iter), R2 ckpt 0..8 (~15 min/iter, 9 tactics).
- `reproduction/stop_trainers_at.sh "2026-12-17 15:30"` (nohup) stops trainer process trees then.
- CPU throttle on owner request (via ATS session): all Peano procs nice 19 + pinned to cores 2-3;
  `reproduction/restore_affinity_at.sh "2026-12-16 23:00"` restores all cores.
- Watcher logging reproduction/results/thermal_log.csv (GPU/CPU temp, avail memory). Earlier a
  memory-pressure reaper killed background shell tasks: don't rely on them; trainers are nohup'd.
- ATS (another project, Claude session "ladder-engine-g2-freeze-audit") shares the laptop & Kaggle; coordinate via SendMessage.

## Findings so far (details in results/README.md)
- Reproduction: R2 solves NON-degenerate one-step +/- equations (6/20) from eval it 6 on; R1 only degenerate
  (x+0=k, 1*x=k) — matches paper's qualitative claim. Two-step: 0 for both so far.
- C1 exact fast induction: ~270x faster, 2 GB -> 3.7 MB at 4000 slices, identical output (31 tests).
  Induction <0.04% of iteration time at our scale: no end-to-end training speedup claim.
- C2 compute-aware selection: negative (min_score=50 threshold binds; compression-selected tactic is most useful).
- C3 multi-positive ConPoLe: null (5 GPU seeds). Seeds 5-9 still TO RUN on GPU (CPU run was stopped).
- R3 prelim (2 tactics): induced order has MORE inversions than random (degenerate tactic set) — rerun on final R2.
- Generalization solvability: all 7 families done (results/generalization/solvability*.json).

## TODO after 15:30 Dec 17 (GPU free), in order
1. Final common checkpoint K = min(last ckpt R1, R2). Post-hoc eval 100 seeds/section for R1 K and R2 K
   (and R2's last ckpt separately), concurrently:
   `.venv/bin/python reproduction/eval_checkpoint.py --run reproduction/runs/pilot_R1 --checkpoint K --seeds 0 100`
2. Generalization agents: `cd learning && ../.venv/bin/python ../research/generalization.py eval --out ../results/generalization --agent R1=../reproduction/runs/pilot_R1:K --agent R2=../reproduction/runs/pilot_R2:K`
3. Offline policy seeds 5-9 on GPU: `cd learning && PYTHONHASHSEED=0 ../.venv/bin/python ../research/offline_policy.py --out ../results/offline_policy --seeds 5 6 7 8 9`
4. R3 on final R2: curriculum.py (command in REPRODUCTION.md §4), into results/r3/.
5. Solution probabilities: `research/solution_probability.py --k1 <R1 last eval it> --k2 <R2 last eval it>`.
6. `reproduction/analyze.py --runs R1=... R2=... --out results/reproduction/plots`; `research/repro_summary.py`;
   `research/summarize_results.py`; `research/make_plots.py`; `research/profile_summary.py`.
7. Update results/README.md §2/§5/§6 with final numbers (check C3 text: "single/R2 has highest mean" must still hold),
   REPRODUCTION.md status + reproduction matrix (R1, R2 reduced-budget done; R3 done-on-reduced; R4 second-gen
   NOT done; Fig.6 probability statistic), then write FINAL_HANDOFF.md (Phase 9: paper summary, what reproduced,
   contributions, formulas, plots, limitations, likely professor Q&A, resume bullets backed by results).
8. Commit (no-reply identity) and push to the fork.

## Update 2026-12-17 ~00:45
- Offline policy seeds 5-9 DONE (10 seeds/condition): single/R2 65.0±1.4 (still highest), multi/R2 63.8±3.5,
  single/R2+R1x 62.4±3.5, multi/R2+R1x 62.1±2.9, single_noaug 61.3±10.0.
- R2 STOPPED manually 00:37: a searcher in iteration 34 grew to 9.7 GB RSS (system avail 0.4 GB). Final R2 = 33.pt
  (in-loop evals: all one-step 20/20, two-step 15/20 from it 17 on). R1 continues (14 ckpts at 00:37).
  => K = min(R1 last, 33).
- R3 DONE on R2 tactics-33/episodes-33 -> results/r3/ (curriculum_stdout.txt, inversions.png, induced-section-*.pkl):
  induced 4.75M inversions (99% CI 4.24-5.31M) vs random 7.17M (7.15-7.19M), max 14.33M; 9 layers -> 3 sections.
- R4 RUNNING (reproduction/runs/R4) in systemd user scope peano-R4b (MemoryMax=5G), same config as R2 but
  train_domains = 3 induced sections, passing_grade 0.9. Stop timer peano-R4-stop.timer at 15:30.
  Caveat: trainer resets curriculum_steps to 0 on resume -> do not resume R4.
- R4 OOM-killed by its 5G guard at 07:10 Dec 17 during eval of it 22; final R4 = 21.pt (22 ckpts). Not resumed. R1 unaffected (25.pt at 07:56).
- 09:20 resume after suspend: R1 alive; old sleep-based stop replaced by systemd timer peano-R1-stop.timer (15:30, wall clock).
- R2 33.pt post-hoc eval (100 seeds, no guard needed): see reproduction/runs/pilot_R2/posthoc-eval/summary-ckpt33-seeds0_100.json
  (one-step add/mul 100/100, two-step 76/100).
- MEMORY BLOW-UP ROOT CAUSE: tactics.py Tactic._run_trace enumerates all traces of nested tactics (universe clone per
  trace) -> some problems reach ~9.5 GB (R4 21.pt one-step-add-eq seed 5 reproduces it). earlyoom killed the first R4
  eval + generalization eval at 09:34. Added research/memguard.py (per-problem RSS-growth guard; aborted problem =
  unsolved, listed as memory_aborted) and opt-in --mem-limit-mb to eval_checkpoint.py (+ --tag) and generalization.py.
  Final evals with tactics use --mem-limit-mb 2500. R4 eval + gen(R2:33, R4:21) rerunning with guard ->
  results/generalization/agents_R2_R4/agents.json.
- R4 (in-loop 20-seed) did NOT learn the last sections earlier than R2 (it 21: add 13, mul 14, two 3 vs R2 20/20/15).
  Curriculum advanced only once (05:19, it ~14).
