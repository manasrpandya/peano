# Project explanation: reproducing *Peano: Learning Formal Mathematical Reasoning*

A study guide to read before recording. Every number comes from our run files
(`reproduction/runs/pilot_R1`, `pilot_R2`), the analysis outputs (`reproduction/results/`), or the
paper (Poesia & Goodman, arXiv 2211.15864v1). Labels used throughout:

* **[PAPER]**: claimed by the paper. These are not our results.
* **[CODE]**: what the released code actually does, at upstream commit `103c7d1`.
* **[OURS]**: something we did or measured.
* **[PROPOSED]**: future work that has not been done yet.
* **⚠**: an uncertainty or discrepancy to be aware of.

---

## 1. Problem and motivation

### What Peano tries to achieve
The goal is an agent that **learns to solve school algebra by itself**: no human-written solutions,
in a fully formal system where a computer checks every step. Beyond solving problems, the paper
asks whether the agent can **discover reusable higher-level steps ("tactics")** and whether the
dependencies between those tactics **recover a sensible teaching order** for the topics, like the
order Khan Academy uses.

### Why mathematical reasoning is hard for a computer
* **Long chains of tiny steps.** A formal system only knows axioms such as "a + b = b + a",
  "add c to both sides", and "evaluate 2 + 3". A step that is trivial for a human, like
  "subtract 8 from both sides and simplify", becomes 6–8 formal steps.
* **Huge branching.** At each step many axioms apply, and each can be applied to many
  sub-expressions. [PAPER §6.1] For a one-step addition equation, a random policy finds a solution
  with probability about **10⁻¹²** in Peano. In the paper's comparison environment (Common Core)
  the figure is 2×10⁻⁵.
* **Sparse reward.** The agent only learns whether it succeeded at the very end, and almost all
  attempts fail at first.
* **States rarely repeat.** [PAPER §6] Every proof state is a new piece of text, so the agent
  cannot memorize "in state X do Y". It has to generalize.

### Why exhaustive search is inefficient
Breadth-first search over all legal steps grows exponentially with proof length. With roughly
10 or more choices per step and proofs of 6–12 steps, the tree has billions of nodes. Our search
budget is 1000 nodes per problem.

### Why neural guidance and abstractions help
* A **neural policy** ranks the legal steps, so search explores the promising ones first. That
  turns an impossible search into a feasible one.
* **Tactics** (reusable multi-step macros) make solutions **shorter**. A 6-step solution that
  becomes 2 tactic calls is far easier to find. [PAPER §7.2] With 18 learned tactics, the
  probability of a random policy finding one example one-step addition solution rises from 10⁻¹²
  to 1.28×10⁻⁶.

---

## 2. Existing approach (the paper's method)

### 2.1 The formal environment
Peano is a small dependently typed language implemented in **Rust** (`environment/`) and exposed
to Python through PyO3 (`environment/src/python.rs`, classes `PyDerivation`/`PyDefinition`).

* **Axioms** are typed "arrows" declared in a theory (`learning/domain.py`), for example:
  * `+_comm : [((+ 'a 'b) : real) -> (= (+ 'a 'b) (+ 'b 'a))]`: given any term of the form
    a+b, produce the fact a+b = b+a.
  * `add_eq : [(= 'a 'b) -> ('c : real) -> (= (+ 'a 'c) (+ 'b 'c))]`: add c to both sides.
  * Built-ins: `eval` (one arithmetic operation on two literal numbers, e.g. `(= (+ 8 1) 9)`;
    verified in `derivation.rs:apply_builtin_eval_with`) and `rewrite` (uses an equality to
    rewrite another fact).
* **State** is everything derived so far: the problem's equation plus all facts produced. In the
  code a partial solution is `Solution` (`learning/solution.py`), formatted as text, keeping the
  last 200 characters.
* **Actions.** `Derivation::application_results` (Rust) enumerates every well-typed way of
  applying an axiom to the objects in the state. This is the paper's key design point: **the
  action space is finite and can be listed**, so it fits a learning agent. In the code each step
  has **two stages**: first choose an *arrow* (axiom or tactic name), then choose one of its
  *results* (`Action(kind='arrow' | 'result')`).
* **Goal.** Equations are solved when the state contains `x = <number>`. For subst-eval and
  comb-like, the goal is `answer = <simplified form>`. The check is `derivation_done`, a
  regex-based test.
* **Proof trajectory (episode).** This is the sequence of (state, chosen action, other available
  actions) recorded during a successful search (`Episode`, `learning/policy.py`).

### 2.2 The five domains (Khan Academy sections; paper Table 1)

| Domain (code name) | Example (from our validation run) | Legal arrows |
|---|---|---|
| Substituting & evaluating expressions (`subst-eval`) | `x = (8·-1)·(2·3)` | 2 (`eval`, `rewrite`) |
| Combining like terms (`comb-like`) | `answer = (x + 8) − 8` | 14 |
| One-step +/− equations (`one-step-add-eq`) | `x − 8 = 2` | 11 |
| One-step ×/÷ equations (`one-step-mul-eq`) | `x / −1 = 8` | 10 |
| Two-step equations (`two-step-eq`) | `8x − 2 = 4` | 18 |

Problems are generated from templates with random constants. Training draws a uniform **mixture**
of all five domains (`MixedDomain`). Our validation script (`reproduction/validate_domains.py`)
generated 100 problems per domain and ran a *random* policy with beam search. It solved 27, 12,
18, 18 and 0, respectively, and every solution replayed correctly in Peano.

**A real solution, from our R1 run** (comb-like, `answer = (x+8) − 8`):
```
1. -+_assoc  (x+8)−8 = x+(8−8)
2. eval      8−8 = 0
3. rewrite   answer = x+(8−8)
4. rewrite   answer = x+0
5. +0_id     x+0 = x
6. rewrite   answer = x
```
Six formal steps for something a student does in one.

### 2.3 The neural network (`learning/policy.py: ContrastivePolicy`)
* Input: text. Characters are tokens (ASCII codes, vocabulary 128).
* `nn.Embedding(128, 64)`, then `nn.GRU(64, 256, num_layers=2, bidirectional=True)`, a
  **character-level bidirectional GRU**. A string's embedding is the 512-dimensional GRU output at
  the first position (`embed_raw`).
* States are wrapped as `S…S` and actions as `A…A`, then embedded by the **same** GRU.
* **Scoring:** `score_arrows(actions, state) = φ(action) · (W·φ(state) + b)`, a dot product between
  each candidate action's embedding and a linear projection of the state's embedding. A softmax
  over the candidates gives the policy π(action | state).
* Size: 2,473,985 parameters in total, of which 1,948,160 are used by the policy. Two unused
  heads, for value and outcome, account for the rest. [OURS, counted with `sum(p.numel())`]

### 2.4 Beam search (`Policy.beam_search`)
* Beam size B = ⌈max_nodes / max_depth⌉ = ⌈1000/18⌉ = **56**, and the depth limit is **18**
  half-steps (an arrow choice or a result choice).
* At each level: expand every partial solution in the beam, score the successors with the
  softmax, add log-probabilities, and keep the top 56. During training, with probability
  ε = 0.1 per level it keeps a random 56 instead, for exploration. Evaluation uses ε = 0.
* A found solution is **cleaned** (`Episode.cleanup`): steps that are not needed are removed.

### 2.5 Contrastive learning (ConPoLe)
[PAPER §6] describes this in words: align each state with a successor that leads to a solution,
using the other successors as negatives. [CODE] `extract_examples` and `get_loss`:

* Every step *i* of every **successful** episode becomes one example
  (state *sᵢ*, positive *a⁺* = the step taken, negatives *N* = all other legal steps at *sᵢ*).
  Failed episodes are discarded.
* Loss (softmax cross-entropy, InfoNCE-style):

  **L = − log [ exp(s(a⁺)) / ( exp(s(a⁺)) + Σ_{a∈N} exp(s(a)) ) ]**, with
  s(a) = φ(a)·(W φ(sᵢ) + b).

* Training (`fit`): 2048 Adam steps (lr 1e-3, batch size 1) per iteration, on examples sampled
  from **all** successful episodes so far (`accumulate: true`). A new Adam optimizer is created at
  every iteration.
* Augmentation (`_perform_augmentation`, p = 0.5): random irrelevant steps from other solutions
  are inserted, so the policy learns to continue after a detour.
* Why this is reinforcement learning: the agent generates its own data by search. Only verified
  successes become training signal, and better policies find more successes. This is
  self-training from a sparse, binary reward.

### 2.6 Tactic induction (`learning/tactics.py: induce_tactics`, `Tactic.generalize`)
1. **Slices.** Take every contiguous subsequence of length ≥ 2 of every successful solution.
   Constants become parameters, and a slice is kept only if all its steps feed the last step
   (`is_connected`). At most 10⁴ slices are kept.
2. **Anti-unification.** For **all pairs** of slices, compute the *least general generalization*
   (LGG). The two slices must call the same axioms in the same order. Arguments that agree are kept;
   arguments that differ become parameters (`?a`, `?b`). If the axiom sequences differ, there is
   no generalization. This is O(N²) in the number of slices, the main cost.
   *Example:* "eval (8·−1); rewrite into the equation" and "eval (2+3); rewrite into the
   equation" generalize to `tactic: ?0 <- eval ?a ; ?1 <- rewrite ?0, ?a`, where the sub-term is
   the parameter.
3. **Scoring.** [PAPER §7.1] utility **u(t) = m(t)·(|t| − 1) / p(t)**. Here m is how many solution
   segments the tactic generalizes, |t| is its number of steps, and p is its number of parameters.
   Useful tactics are frequent, compress a lot, and have few parameters.
   ⚠ [CODE] Utility only *ranks* the candidates. The acceptance threshold (`min_tactic_score: 50`)
   is applied to the occurrence count m, not to u. The paper says "utility above a threshold".
4. **Selection.** Each round adds the best candidate. The released config runs up to 3 rounds per
   iteration (`n_tactics: 3`).
5. **Rewriting.** All solutions found so far are rewritten to use the new tactic
   (`rewrite_episode`), negatives are recomputed (`recompute_negatives`), and the policy is trained
   on the shorter solutions. Tactics can call other tactics, so abstractions stack.

### 2.7 Curriculum reconstruction and the second-generation agent (not yet run by us)
* [PAPER §8] Tactics depend on axioms and on other tactics, which gives a **dependency graph**.
  Each solved problem is labelled with the set of tactics its solution (transitively) uses.
  Problems are then ordered by a **topological sort** of those sets: a problem comes before
  another if its set is a subset of the other's. The resulting order of the sections is compared
  with Khan Academy's using inversion counts (Kendall-tau-like), against random orderings, with
  99% bootstrap intervals. The paper reports that induced orders are significantly closer to Khan
  Academy's than random ones. Code: `learning/curriculum.py`.
* [PAPER §8.1] A **second-generation agent** is trained from scratch on the induced curriculum:
  3 blocks, moving on at 90% success. The paper reports that it solves the last section
  significantly earlier than the agent without a curriculum.
  ⚠ We read the §8/§8.1 details from an extraction of the paper. Check them against the PDF
  before quoting exact procedures.

---

## 3. Everything we implemented and executed [OURS]

### 3.1 Code and environment
* Cloned `github.com/gpoesia/peano` at commit `103c7d1`. The README says the repository is frozen
  at the paper's version.
* Laptop: AMD Ryzen 5 5500H (4 cores / 8 threads), 13 GiB RAM, NVIDIA RTX 2050 4 GB.
  Python 3.10.22, PyTorch 2.14.1 + CUDA 12.6, Rust 1.99.0 (the Rust library compiled unchanged
  from the committed `Cargo.lock`). Exact packages: `reproduction/requirements-lock.txt`.
* Architecture notes for the code: `ARCHITECTURE.md`. Full log: `REPRODUCTION.md`.

### 3.2 Our changes, kept as patches in `reproduction/patches/`

**Compatibility and bug fixes (they do not change the science):**
1. `torch.load(..., weights_only=False)`. New PyTorch refuses to load the full-model checkpoints.
2. A single-GPU divide-by-zero in `_get_searcher_device`.
3. **Resume bug** (`episodes_iteration = i` → `it`). Restarting from a checkpoint used to skip
   search and evaluation and retrain on stale data. This matters because we resume runs.
4. The curriculum script (for R3) crashed on 5 domains: `s.arrow` → `s.arrows`, plus a 5-section
   map.

**Measurement and reproducibility (they do not change the method, only make it matched and measurable):**
5. Instrumentation: `metrics.jsonl`, per-step losses, per-searcher timings.
6. `trainer.seed`: identical initial weights for R1 and R2.
7. A deterministic training-problem schedule keyed by (seed, iteration, searcher), so R1 and R2
   attempt **exactly the same problems**. The original used the global random generator, which
   other code reseeds.
8. **We found** that PyTorch seeds each new process differently. So we seed each searcher
   process. After that, R1 and R2 produced *identical* iteration-0 episodes and evaluations
   (verified). Two earlier launches were aborted for this reason and archived in `runs/aborted/`.

**Known confound we kept, because it is in the original ablation:** with tactic induction off,
the code also skips `recompute_negatives`. So R1 and R2 train on slightly different negatives even
before any tactic exists: 7 of 142 solution steps at iteration 0. This is why their checkpoints
differ slightly from iteration 1 onward.

### 3.3 Validation
* 16 Python unit tests pass. The Rust unit tests do not compile upstream; this is pre-existing and
  the library works.
* All five domains were validated with a random policy and solution replay (section 2.2).
* Smoke tests: 2 iterations plus a resume. Search, tactic induction, finite loss, parameter
  updates, and checkpoint save/load all worked.

### 3.4 Experimental conditions
* **R1** = bare ConPoLe (`trainer.induce_tactics=false`), corresponding to paper Fig. 2(a).
* **R2** = ConPoLe + tactic induction (`true`), corresponding to Fig. 2(b).
* Identical in everything else: seed 0, the same 250 training problems per iteration, beam 56 /
  depth 18, ε = 0.1, the same model, loss and optimizer, 2048 gradient steps per iteration, and
  at most 3 tactics per iteration with occurrence ≥ 50.

### 3.5 Budgets: released configuration vs ours

| | Released / paper | Ours | Scientific change? |
|---|---|---|---|
| Problems per iteration | 250 in the code (5 × 50); the paper text says 500 | 250 (2 × 125 in iterations 0–1, then 1 × 250) | No: same total per iteration ⚠ (problem draws depend on the split) |
| Evaluation problems | 100 per domain | **20 per domain** (seeds 0–19, the same for both runs) | Smaller sample: less precise, same procedure |
| Iterations | 50 | **4 completed** (checkpoints 0.pt–3.pt) | Far shorter training |
| Seeds | unseeded | seed 0, one run per condition | Matched comparison; no seed replication |

### 3.6 Checkpointing and resume
After each iteration the trainer saves `k.pt` (the model), `episodes-k.pkl` and `tactics-k.pkl`.
With the fixed resume, training continues from the last complete checkpoint.
`reproduction/verify_state.py` checks this state and writes `STATE.json`, which records SHA-256
checksums of every file. A read-only backup is in `reproduction/backups/`.

### 3.7 Progress achieved
Both runs completed 4 iterations: R1 in 2.54 h and R2 in 2.43 h of wall-clock time, sharing one
laptop GPU. They were stopped at the matched checkpoint `3.pt`.

⚠ **Checkpoint numbering.** The evaluation at iteration *it* measures checkpoint *(it−1).pt*,
because the trainer evaluates *before* each update. So the plotted point "3 completed training
iterations" is **checkpoint `2.pt`**. That checkpoint was trained on the solutions from
iterations 0–2, which is 750 problems. Checkpoint `3.pt` exists, but the trainer has not yet
evaluated it.

### 3.8 Cloud (Modal) migration and current blocker
We prepared a Modal app (`reproduction/cloud/modal_app.py`):
* an image that compiles the Rust library;
* one storage volume per condition;
* resumption from checkpoints, with the volume saved after every completed checkpoint.

Run state was uploaded as checksummed tarballs and the image builds successfully. **Blocker:** the
cloud workspace requires a payment method before it will run GPU functions. No GPU training has
happened in the cloud. This is why the comparison stops at 3 completed iterations.

---

## 4. Our actual reproduction results [OURS]

### 4.1 Held-out solve rates (20 problems per domain, same problems for both runs)

| Domain | random init (0 iterations) | R1 after 3 iterations (`2.pt`) | R2 after 3 iterations (`2.pt`) |
|---|---|---|---|
| Substituting & evaluating | 5/20 | 15/20 (75%) | **20/20 (100%)** |
| Combining like terms | 3/20 | 12/20 (60%) | 12/20 (60%) |
| One-step +/− | 5/20 | 5/20 (25%) | 5/20 (25%) |
| One-step ×/÷ | 6/20 | 9/20 (45%) | 9/20 (45%) |
| Two-step | 0/20 | 0/20 | 0/20 |

Per-iteration curve (evaluation after 0 / 1 / 2 / 3 completed iterations):

| Domain | R1 | R2 |
|---|---|---|
| subst-eval | 5, 13, 15, 15 | 5, 12, 20, 20 |
| comb-like | 3, 3, 3, 12 | 3, 3, 5, 12 |
| one-step-add-eq | 5, 5, 5, 5 | 5, 5, 5, 5 |
| one-step-mul-eq | 6, 9, 9, 9 | 6, 9, 8, 9 |
| two-step-eq | 0, 0, 0, 0 | 0, 0, 0, 0 |

On the four domains other than subst-eval, R1 and R2 solved **exactly the same individual
problems** at 3 iterations (checked problem by problem).

⚠ The subst-eval value after 2 iterations (15 and 20) comes from an evaluation file computed just
before the mid-run hardware switch and then reused for the same checkpoint (`REPRODUCTION.md`,
mid-run changes). That is why `metrics.jsonl` has no subst-eval entry at iteration 2. The plot
reads it from `eval-episodes-subst-eval-2.pkl`.

### 4.2 Training solve rates (the same practice problems for both runs)

| Iteration | R1 new solved / 250 | R2 new solved / 250 |
|---|---|---|
| 0 (random policy) | 32 | 32 (identical episodes) |
| 1 | 62 | 64 |
| 2 | 59 | 92 |
| 3 | 69 | 84 |
| **Iterations 0–2 (data behind `2.pt`)** | **153 / 750 (20.4%)** | **188 / 750 (25.1%)** |
| All 4 iterations | 222 / 1000 (22.2%) | 272 / 1000 (27.2%) |

By domain, over iterations 0–2, R2's extra training solves are all in subst-eval (103 vs 84 of
145) and comb-like (30 vs 14 of 146). The equation domains are identical: add-eq 3/144, mul-eq
52/165, two-step 0/150.

### 4.3 Runtime per iteration (minutes; laptop, both runs sharing the GPU)

| Iteration | R1 | R2 | Note |
|---|---|---|---|
| 0 | 14.0 | 13.9 | random-policy search is cheap |
| 1 | 54.9 | 57.0 | the CPU searcher was the bottleneck |
| 2 | 43.8 | 37.1 | switched to 1 GPU searcher × 250 |
| 3 | 35.9 | 36.1 | |

Gradient updates take about 0.5–1.3 min per iteration and tactic induction under 2 s. **Search
and evaluation dominate.** The GRU is evaluated at every beam node, and one process saturates the
GPU.

### 4.4 Discovered tactics (R2 only)
```
tactic000 (iteration 1):   ?0 <- eval ?a        ; evaluate one arithmetic operation inside the equation
                           ?1 <- rewrite ?0, ?a ; substitute the result back
tactic001 (iteration 2):   ?0 <- tactic000 ?a   ; do it twice
                           ?1 <- tactic000 ?0
```
Each tactic has 2 steps and 1 parameter. `tactic001` is a **tactic built on a tactic**, the
compositional behaviour the paper emphasizes. R1 cannot have tactics by design.

### 4.5 A concrete proof (R2, subst-eval, `x = (8·−1)·(2·3)`)
```
1. tactic001   x = (−8)·6      (two evaluations: 8·−1 = −8 and 2·3 = 6)
2. tactic000   x = −48
```
In primitive steps this is eval, rewrite, eval, rewrite, eval, rewrite: **6 steps reduced to 2
tactic calls**. ⚠ This proof comes from R2's evaluation of checkpoint `3.pt`
(`eval-episodes-subst-eval-4.pkl`), one step past the plotted comparison. R1 has no evaluation of
`3.pt` yet. A comparable R1 proof (`x = (8+1) + −1`) uses the 4 primitive steps eval, rewrite,
eval, rewrite (`reproduction/results/pilot/example_proofs_R1.txt`).

### 4.6 The plots in `progress_video/`
* **`learning_curves.png`**: five panels, one per domain.
  * x-axis: number of completed training iterations. 0 = the untrained (random-init) policy, and
    x = k evaluates checkpoint (k−1).pt.
  * y-axis: fraction of the 20 held-out problems solved.
  * Blue = R1, orange = R2. The shaded bands are 95% Wilson confidence intervals, which are wide
    because n = 20.
  * How to read it: at x = 3, subst-eval shows R1 at 75% (CI about 53–89%) and R2 at 100% (CI
    about 84–100%). The bands nearly touch. All other panels overlap completely.
  * ⚠ The footnote mentions "◇ = post-hoc evaluation". No ◇ points appear yet, because no final
    checkpoint has been evaluated.
* **`domain_comparison.png`**: grouped bars of the solve rate per domain at the last matched point
  (3 completed iterations), labelled with raw counts (e.g. 15/20 vs 20/20).
* `example_proof.txt` / `example_tactics.txt`: R2's evaluation proofs and its tactic library.
  Other diagnostic plots (training loss, runtime breakdown, tactics over time) are in
  `reproduction/results/pilot/`.

### 4.7 Statistics
* **Substitution, 15/20 vs 20/20.** Both runs see the *same* 20 problems, so a **paired** test is
  correct. There are 5 problems solved only by R2 and 0 solved only by R1. The exact McNemar test
  gives **p = 0.0625, not significant at 0.05**. The unpaired Fisher exact test would give
  p ≈ 0.047, but it ignores the pairing. With five domains tested there is also a
  multiple-comparison issue. **Conclusion: suggestive, not significant.**
  (⚠ The first version of `results_summary.md` quoted the Fisher value; it has been corrected.)
* **Training solves, 188 vs 153 on the same 750 problems.** There are 37 problems solved only by
  R2 and 2 solved only by R1, so the exact McNemar test gives p ≈ 3×10⁻⁹.
  * Assumptions: the problems are independent, and the test compares **these two runs**.
  * Limitation: it does **not** cover variation across training seeds. Search exploration and
    earlier training make outcomes within a run correlated. With one seed per condition we cannot
    say how much of the gap would replicate.
  * Best phrasing: "in this matched pair of runs, R2 solved clearly more training problems".
* We have not computed confidence intervals across seeds, because there is only one seed.

### 4.8 Comparison with the paper
[PAPER] gives qualitative learning curves (Fig. 2) with no numeric tables:
* The bare agent eventually solves subst-eval and comb-like but stagnates on equations, solving
  only degenerate ones such as x + 0 = 10.
* With tactics, the agent eventually solves everything.

[OURS], after 3 of the released 50 iterations, is **consistent with the early phase** of that
picture:
* Both agents improve on the first two sections first, and nothing solves two-step equations.
* The one-step-equation problems solved are mostly degenerate. The add-eq example solved is
  `x + 0 = 2`.
* Tactics appear early in R2 and already compress the first section.

### 4.9 What the results show, and what they do not
* **They show:**
  * a working end-to-end reproduction pipeline;
  * learning from random initialization (subst-eval 5/20 → 15–20/20, comb-like 3/20 → 12/20);
  * automatic discovery of compositional tactics;
  * a matched pair of runs in which tactic induction helped on the first section and on training
    solves.
* **They do not show:**
  * the paper's main claim, that tactics are *necessary* to solve the equation domains. We are far
    too early for that, and the equation results are identical so far;
  * anything about curricula (R3/R4 not run);
  * robustness across seeds.
* **Limitations:**
  * n = 20 per domain, so a 95% interval is about ±20 percentage points near 50%;
  * one seed;
  * 4 of 50 iterations;
  * the problem split changed after iteration 1, identically for both runs;
  * results are reproducible statistically, not bit-for-bit (CPU/GPU arithmetic, and random
    number generator state is not saved in checkpoints);
  * the confound in the original ablation (negatives are recomputed only in R2).

---

## 5. Future research contributions [PROPOSED]

None of these is implemented yet. Only the diagnostic measurements below exist.

### 5.1 Signature-based grouping for faster anti-unification
* **Motivation.** `induce_tactics` runs anti-unification on **all pairs** of slices, which is
  O(N²). With the code's cap of 10⁴ slices, that is up to about 5×10⁷ pairs per round.
* **Intuition.** Anti-unification returns nothing unless the two slices call the **same sequence
  of axioms**. Grouping slices by that "signature" (their arrow sequence) and comparing only within
  each group gives exactly the same result with far fewer comparisons.
* **Evidence so far** (measured on R2's iteration-2 data; `reproduction/tactic_diagnostics.py`,
  `reproduction/results/diagnostics/`):
  * there were 140 slices, so 9,730 pairs;
  * only 1,308 of them (13.4%) share a signature, in 15 groups;
  * grouping produced **the identical set of 15 candidate tactics**.
  * At this tiny scale the time saved is negligible (0.026 s vs 0.020 s). The benefit is expected
    to grow with N, and that still has to be shown.
* **Implementation.** Bucket the slices by their arrow tuple in a dictionary, then run the
  existing `generalize` on pairs within each bucket. Selection and scoring stay unchanged.
* **Evaluation.**
  * Check that the tactic sets match exactly, across many iterations and runs.
  * Measure induction time against the number of slices.
  * Measure end-to-end iteration time, at equal learning curves.

### 5.2 Compute-aware tactic selection
* **Motivation.** The paper's utility rewards frequency and compression, but ignores cost.
  * A tactic adds a new action at **every** state, which increases branching for the policy and
    the beam.
  * Executing a tactic means running several steps, sometimes with many possible instantiations.
  * Measured at initial states: executing `tactic001` takes about 0.22 ms, against 0.017 ms for
    `eval`, roughly 13× more. Both are tiny here, but costs grow with tactic depth.
* **Intuition.** Prefer tactics whose compression is worth what they cost in search.
* **Implementation (sketch).** Penalize the utility with measured costs, for example
  u′ = u − λ·(expected extra branching + execution cost). Alternatively, select tactics by their
  estimated reduction in search nodes per solved problem. λ would be chosen on held-out problems.
  ⚠ The exact form is a design decision we have not made yet.
* **Evaluation.**
  * Learning curves against **compute** (search nodes or wall-clock), not just against
    iterations.
  * Final solve rates.
  * Number of tactics.
  * Compare with the original R2 at the same budget.

### 5.3 Multi-positive contrastive learning
* **Motivation.** The current loss treats exactly one next step as correct. Often several steps
  lead to a solution: for example, evaluating 8·−1 or 2·3 first. The others are then penalized as
  negatives, which makes them **false negatives**. ⚠ We have not yet measured how often this
  happens.
* **Intuition.** Let the network put probability on **any** step known to lead to a solution.
* **Implementation (sketch).** Replace the single-positive loss with
  L = −log [ Σ_{p∈P} exp(s(p)) / Σ_{a∈P∪N} exp(s(a)) ]. The positive set P could come from:
  * other solutions found for the same state;
  * steps that can be reordered without changing the result.
* **Evaluation.**
  * Measure the false-negative rate first.
  * Then run matched runs against the original loss: learning curves, solve rates, and the
    policy's rank of known-good steps.
* Marked "if feasible" because constructing P reliably is the hard part.

---

## 6. Presentation preparation

### Likely questions and answers

1. **What exactly is the problem?** Learning to solve algebra problems from scratch, in a formal
   system where every step is machine-checked, with no human solutions. The agent gets only the
   axioms and a goal check.

2. **Why not just use exhaustive search?** Branching is large and proofs are long. A random policy
   solves a one-step equation with probability about 10⁻¹² [PAPER], and our budget is 1000 search
   nodes per problem. Guidance is essential.

3. **Where is the deep learning?** The policy is a 2-layer bidirectional character-level GRU
   (about 2.5 M parameters). It embeds the proof state and each candidate step as text and scores
   them with a dot product. A softmax over legal steps guides beam search. It is trained by
   gradient descent (Adam) on the contrastive loss.

4. **Why character-level text instead of a tree or graph network?** States are serialized formal
   terms, and a character model needs no hand-designed features, so it works for any
   Peano theory. The trade-off is that structure must be learned. (The paper's motivation is
   generality; a structural encoder is a valid alternative we did not test.)

5. **What is the loss function?** Softmax cross-entropy at each step of each successful solution:
   the step taken is the positive and all other legal steps at that state are negatives,
   L = −log(e^{s⁺} / Σ e^{s}). It is InfoNCE-style contrastive learning.

6. **Is this supervised or reinforcement learning?** Reinforcement learning in the sense of
   self-generated experience and a sparse success reward. The policy is trained only on its own
   verified successes, as in expert iteration.

7. **What is a tactic and how is it found?** A reusable sequence of steps with parameters. The
   method extracts all sub-sequences of solutions and anti-unifies pairs: what agrees is kept, what
   differs becomes a parameter. Candidates are ranked by frequency × compression / parameters,
   added if they occur at least 50 times, and all solutions are rewritten with them.

8. **Why does that help learning?** Solutions become shorter, so search reaches them within
   budget and the policy has fewer decisions to get right. Tactics can also build on each other:
   our `tactic001` calls `tactic000` twice.

9. **How did you make the comparison fair?**
   * Identical initial weights and identical training problems in both runs.
   * Seeding of every search process; without it we found the runs diverged even at iteration 0.
   * Identical iteration-0 results, verified.
   * The only setting that differs is `induce_tactics`. One inherited confound remains: negatives
     are recomputed only when tactic induction is on.

10. **Are your results statistically significant?** On held-out problems, no. Substitution is 20/20
    vs 15/20; on the same problems the paired McNemar test gives p = 0.0625. On training problems
    the paired gap (188 vs 153) is large within this pair of runs, but with one seed we cannot claim
    it replicates.

11. **Why only 20 evaluation problems and 4 iterations?** Compute. Each iteration takes about
    35–55 min on our laptop GPU, because the network is evaluated at every search node. We reduced
    evaluation from 100 to 20 problems per domain and stopped at a matched checkpoint.

12. **Do your results reproduce the paper?** Partially, and only the early phase: learning happens,
    the first sections improve first, nothing solves two-step equations yet, and tactics emerge and
    compose. The main claim, that tactics unlock the equation sections, is still untested at our
    budget.

13. **What did you change in the code?** Only compatibility fixes (PyTorch loading, single GPU),
    a resume bug that silently skipped search, the curriculum script's crash on 5 domains, and
    seeding and instrumentation for matched runs. Nothing in the model, loss, search or tactic
    scoring changed.

14. **What is new in your proposed contributions?**
    * Signature grouping is an exactness-preserving speed-up of the O(N²) anti-unification; we
      verified it gives identical tactics at small scale.
    * Compute-aware selection adds execution and branching cost to the paper's utility, which
      ignores cost.
    * Multi-positive contrastive learning addresses false negatives in the single-positive loss.
    * All three are proposed. Only the first has measurements, and those are diagnostic.

15. **What is curriculum reconstruction, and why didn't you do it yet?** The tactic dependency
    graph orders problems, and the paper shows the resulting order resembles Khan Academy's. It
    needs an R2 run with a rich tactic library; two tactics are not enough. We fixed the script
    so it runs on 5 domains, but it has not been run yet.

16. **Why did the equation domains not improve at all?** At this stage both agents solve only
    near-degenerate equations, like x + 0 = 2. The paper also reports that the bare agent
    stagnates there, and the tactic agent needs many iterations and a larger tactic library
    (18 tactics in one of its examples) before equations become reachable.

### Revision sheet
* **Peano**: formal language whose set of possible actions is finite and can be listed. Algebra is
  built from axioms; every step is checked.
* **5 domains**: substitution → like terms → one-step +/− → one-step ×/÷ → two-step.
* **Policy**: char-level bidirectional GRU (embedding 64, hidden 256, 2 layers, 2.47 M parameters).
  Score = φ(action)·(Wφ(state)+b), with a softmax over legal steps.
* **Search**: beam 56, depth 18 half-steps (1000 nodes), ε = 0.1 exploration during training.
* **ConPoLe loss**: cross-entropy, with the step taken as positive and the other legal steps as
  negatives. 2048 Adam steps per iteration, lr 1e-3, all past successes reused.
* **Tactics**: slices → pairwise anti-unification (LGG) → utility m(|t|−1)/p → occurrence ≥ 50 →
  rewrite solutions. At most 3 per iteration.
* **Our runs**: R1 = no tactics, R2 = tactics. Same seed, problems and weights. 250 problems per
  iteration, 20 evaluation problems per domain, 4 iterations completed.
* **Key numbers (after 3 iterations = checkpoint 2.pt)**:
  * subst-eval **15/20 vs 20/20**;
  * comb-like 12 vs 12, one-step +/− 5 vs 5, ×/÷ 9 vs 9, two-step 0 vs 0;
  * training solves **153 vs 188 of 750** (20% vs 25%);
  * all 4 iterations: 222 vs 272 of 1000.
* **Tactics**: `tactic000 = eval; rewrite` (iteration 1) and `tactic001 = tactic000; tactic000`
  (iteration 2).
* **Statistics**: subst-eval paired McNemar p = 0.0625 → not significant; one seed.
* **Time**: about 35–55 min per iteration on the laptop; R1 2.54 h, R2 2.43 h for 4 iterations.
* **Future**: signature grouping (13.4% of pairs can generalize; identical tactics),
  compute-aware selection, multi-positive contrastive loss.
