# Peano — architecture notes (for studying the paper alongside the code)

Upstream commit: `103c7d15aaced1a12f3d4125cb0751ff1e847390` (gpoesia/peano, frozen at the paper release).
Paths are relative to the repo root. "Paper" = Poesia & Goodman, *Peano: Learning Formal
Mathematical Reasoning* (arXiv 2211.15864v1).

## 1. Overall system

```
 ┌──────────────────────── learning/trainer.py : TrainerAgent.learn() ───────────────────────┐
 │ for it in iterations:                                                                     │
 │   1. submit n_searchers × spawn_searcher(...)  ──► ProcessPoolExecutor (spawn)            │
 │        each: load checkpoint (it-1).pt (RandomPolicy at it=0), SearcherAgent.run_batch    │
 │        ──► Policy.beam_search on batch_size problems from mix(5 domains)                  │
 │   2. evaluate current model m on eval seeds of each domain (main process, concurrently)   │
 │   3. collect episodes; rewrite them with existing tactics                                 │
 │   4. (R2 only) induce_tactics ×n_tactics → rewrite ALL episodes → recompute negatives     │
 │   5. m.fit(episodes)  (ContrastivePolicy, 2048 Adam steps) → save it.pt                   │
 └───────────────────────────────────────────────────────────────────────────────────────────┘
        │ Python objects (Problem, Solution, Action)            ▲ PyDerivation / PyDefinition
        ▼                                                       │ (PyO3, environment/src/python.rs)
 ┌──────────────── environment/ (Rust, libpeano.so) ─────────────────────────────────────────┐
 │ Derivation (universe/derivation.rs): typed context of named objects + proofs;            │
 │ application_results(action) enumerates every well-typed instantiation of an axiom.       │
 └───────────────────────────────────────────────────────────────────────────────────────────┘
```

Key files:

| File | Role |
|---|---|
| `environment/src/universe/derivation.rs` | `Derivation`: context, `application_results`, built-ins `eval`, `rewrite`, `eq_refl`, `eq_symm` |
| `environment/src/universe/term.rs`, `term.pest` | Terms (dependent types, arrows, pattern declarations), parser, unification |
| `environment/src/python.rs` | PyO3 classes `PyDerivation`, `PyDefinition` |
| `learning/domain.py` | Theory text for equations; `EquationsDomainFromTemplates` and the 5 Khan Academy domains; `MixedDomain`; `make_domain` |
| `learning/solution.py` | `Solution` (a partial solution = state), `Action`, `successors()` (the action space) |
| `learning/policy.py` | `Episode`, `Policy.beam_search`, `ContrastivePolicy` (GRU), `fit`, `get_loss` |
| `learning/search.py` | `SearcherAgent`, `run_search_on_batch`, `load_search_model` |
| `learning/tactics.py` | `Step`, `Tactic` (execution, anti-unification `generalize`, `rewrite_episode`), `induce_tactics` |
| `learning/trainer.py` | `TrainerAgent` (the outer loop), `spawn_searcher` |
| `learning/curriculum.py` | Tactic dependency graph, topological curriculum, inversion metric |
| `learning/config/trainer.yaml` | Released hyper-parameters (Hydra) |

## 2. Mathematical environment and action enumeration

* A **theory** is a list of declarations (`domain.py:EquationsDomain.__init__`), e.g.
  `+_comm : [((+ 'a 'b) : real) -> (= (+ 'a 'b) (+ 'b 'a))]` – an *arrow* whose input is any
  real-valued term matching the pattern `(+ 'a 'b)` and whose output is a proof of an equality.
  `add_eq : [(= 'a 'b) -> ('c : real) -> (= (+ 'a 'c) (+ 'b 'c))]` adds `c` to both sides.
* A **problem** incorporates `equation: <eq>.` into a clone of the base derivation
  (`start_derivation`). The goal is a regex-checked proposition (`derivation_done`):
  `(= x <rational>)` for equations, a "simplified" form of `answer` for subst-eval/comb-like.
* **Action enumeration** (`Derivation::application_results`, derivation.rs:631): for an arrow,
  `nondeterministically_apply_arrow` (derivation.rs:149) recursively fills each argument slot with
  every object in the context (in insertion order, deduplicated by value) whose type unifies
  with the parameter type (and value with the pattern, for pattern declarations). Dependent
  arrows substitute the unifier into the remaining parameter types. Built-ins: `eval` (evaluates
  a closed arithmetic sub-term: `(= (+ -2 1) -1)`), `rewrite` (uses an equality to rewrite
  another fact). Results already known are filtered (`filter_equalities`). Every sub-term of a
  defined object gets a name (`define_subterms`), which is why arguments look like
  `equation@type@2@1` (= "sub-term 2.1 of the type of `equation`").
* The action space is therefore **finite and enumerable** at every state – the key design point
  of the paper. Each domain restricts which axioms are available (`actions=[...]` in each
  domain class; e.g. two-step-eq has 18 arrows).

## 3. State and action representations

* **Two-stage actions** (`solution.py`, `TWO_STAGE_SOLUTIONS = True`): at a state the agent first
  picks an *arrow* (axiom/tactic name, `Action(kind='arrow')`), then one of the *results* that
  arrow produces (`Action(kind='result')`). Both are scored by the same policy.
* **State string** (`Solution.format`, truncated to the last 200 chars, `MAX_STATE_LENGTH`):
  ```
  G:(= x ?)
  (= x (/ (/ -1 2) -2))
  eval:-(= (/ -1 2) -1/2)
  rewrite:-###            <- arrow chosen, result pending
  ```
* Characters are the tokens (ASCII codes 0–127; PAD=0, BOS=1, EOS=2). Strings are wrapped as
  `S…S` (state), `A…A` (arrow or result) before embedding (`Policy.embed_states/embed_arrows`).

## 4. Neural architecture (`policy.py:ContrastivePolicy`) and exact parameter count

* `embedding = nn.Embedding(128, 64)`
* `lm = nn.GRU(64, 256, num_layers=2, bidirectional=True)` (character-level)
* `embed_raw` returns `lm_output[0]` – the output at the **first position (BOS)**, i.e. the
  forward direction after one character concatenated with the backward direction after reading
  the whole string → a 512-d vector.
* `score_arrows(arrows, state) = E(arrows) · (W_arrow E(state) + b)`  (dot product, 512-d).
* Parameters (measured with `sum(p.numel())`): **2,473,985 total**; GRU 1,677,312;
  `arrow_readout` 262,656; `embedding` 8,192 → **1,948,160 used by the policy**.
  `outcome_readout` (262,656) and `value_readout` (263,169) exist but are never used with the
  released config (`train_value_function: false`; results are also scored by `score_arrows`).
* Config keys `interaction: dot-product` and `normalize: true` are **not read** by `ContrastivePolicy`
  (no normalization is applied).
* Implementation quirk: batches of strings are padded without packing, and the backward GRU
  reads PAD tokens first, so an arrow's embedding depends on the longest string in its batch.

## 5. Contrastive objective (ConPoLe) – actual implementation

`ContrastivePolicy.extract_examples` turns every step `i` of a successful episode into an
example `(state_i, positive = chosen action, negatives = all other successors at state_i)`.
`get_loss` (policy.py:955):

  `loss = CrossEntropy([score(pos), score(neg_1), …, score(neg_k)], target = 0)`

i.e. InfoNCE / softmax over the positive and all legal alternatives at that state, averaged
over the batch (`batch_size: 1` → one example per Adam step). `fit` builds a fresh Adam
(lr 1e-3) every iteration and runs `gradient_steps = 2048` steps on uniformly sampled
examples from **all accumulated** episodes (`accumulate: true`). Unsolved episodes are
discarded (`discard_unsolved`). **Augmentation** (`_perform_augmentation`, prob 0.5 per step):
inserts random (arrow, result) pairs drawn from other solutions into the solution and adds the
state after each insertion as an extra example (teaches recovery from irrelevant steps).

## 6. Beam search (`Policy.beam_search`, policy.py:268)

* beam size `B = ceil(max_nodes / max_depth) = ceil(1000/18) = 56`; depth limit 18
  (counted in half-steps: arrow choice or result choice).
* Each level: if any beam element satisfies `derivation_done` → success. Otherwise expand every
  element's successors, score each with `softmax(score_arrows)`, accumulate log-probabilities,
  keep the top-B (or, with probability ε = 0.1 per level during training, a random B).
  Evaluation uses ε = 0.
* The found solution is **cleaned** (`Episode.cleanup`): steps whose removal still lets the
  solution replay are dropped; then states are recomputed and argument lists recovered.
* Iteration 0 searchers use `RandomPolicy` (no checkpoint yet; `load_search_model`).

## 7. Training loop (`trainer.py:TrainerAgent.learn`)

Per iteration `it` (in this order – evaluation happens **before** the update):
1. Draw `batch_size` training seeds per searcher from `[500, 10^6)`; spawn searchers with the
   model from `(it-1).pt` and current tactics (`spawn_searcher`, cached in `rollouts/it<k>/`).
2. Evaluate the current model on seeds `eval_interval` of each domain (`eval-episodes-<d>-<it>.pkl`)
   → this measures checkpoint `(it-1).pt` with `tactics-(it-1).pkl`.
3. Gather searcher episodes; rewrite each with existing tactics (`rewrite_episode_using_tactics`).
4. If `induce_tactics`: up to `n_tactics` (=3) rounds of `induce_tactics(...)`, each adding the top
   proposal and rewriting all episodes; then `recompute_negatives` (all successors under the new
   action set) for every successful episode.
5. Save `episodes-<it>.pkl`, `tactics-<it>.pkl`; `m.fit(...)`; save `<it>.pt`.
Unused here: `passing_grade` / curriculum advancement (only one training domain, the mixture)
and `adjust_search_budget_threshold: -1` (budget never changes).

## 8. Tactic induction and anti-unification (`tactics.py`)

* A **tactic** is a sequence of `Step(arrows, arguments, result)`; arguments are concrete names,
  earlier results `?0, ?1…`, or parameters `?a, ?b…`.
* `induce_tactics` (tactics.py:621):
  1. every contiguous slice of length ≥ 2 of every successful solution → `Tactic.from_solution_slice`,
     constants abstracted to parameters, kept if `is_connected` (all steps feed the last one);
     at most the last 10⁴ slices are kept (`MAX_SLICES`).
  2. **All pairs** of slices → `generalize` = **anti-unification / least general generalization**:
     same length and same arrows required; identical non-parameter arguments are kept, differing
     ones become fresh parameters (consistently: the same pair maps to the same parameter).
     This is O(N²) in the number of slices – the main cost of induction.
  3. Dedupe; drop candidates comparable to existing tactics; for each candidate count the slices
     it generalizes `m` (`is_generalization_of`).
  4. Rank by the paper's utility `u = m·(|t|−1)/max(1,p)` (|t| steps, p parameters), greedily keep
     mutually incomparable candidates; return the top `max_n` whose **occurrence count m ≥
     min_tactic_score (=50)** (note: the threshold is applied to m, not to u).
* `Tactic.execute` runs steps in the derivation, unifying concrete arguments with parameters;
  the trainer then calls `rewrite_episode` to replace matching slices of every solution by a single
  tactic call, unless an intermediate result is used later (scope barrier).
* Loops/recursion (`induce_loops`) exist in code but are off in the released config.

## 9. Curriculum reconstruction (`curriculum.py`) – paper §8

`compute_tactics_dependencies` builds the transitive "uses" relation between tactics; each
solved episode gets the set of tactics its solution (transitively) depends on;
`topologically_sort_dependencies` orders the distinct dependency sets by strict inclusion
(random tie-breaking); `count_inversions` vs the Khan Academy section order, compared against
random shuffles (bootstrap 99% CIs). Problems are split into 3 sections for a second-generation
agent (`load(...)` domains, `passing_grade: 0.9` advancement). **As released this script does not
run on 5-domain output**: `s.arrow` should be `s.arrows`, the section map has 3 domains, and paths
are hard-coded (see REPRODUCTION.md).

## 10. One complete execution trace (iteration `it ≥ 1`, R2)

1. `trainer.main` → `setup_wandb` → `TrainerAgent(cfg.trainer).learn(range(500,10^6), range(0,N))`.
2. `start()` loads the last `k.pt`, `episodes-k.pkl`, `tactics-k.pkl` → model `m` on `cuda:0`.
3. `executor.submit(spawn_searcher, rank=j, seeds=…, model_path=(it-1).pt, tactics=T)`.
   In the child: `load_search_model` → `SearcherAgent(make_domain('mix(...)', T))` →
   for each seed `MixedDomain.generate_derivation(seed)` (picks a domain with `np.random`, then
   fills a template) → `ContrastivePolicy.beam_search(problem, depth=18, beam_size=56, ε=0.1)`:
   `Solution.successors` → `PyDerivation.apply` (Rust) / `Tactic.execute` → `score_arrows`
   (GRU on GPU/CPU) → top-56 → … → `recover_episode` → `Episode.cleanup` → pickled results.
4. Main process: `run_search_on_batch(make_domain(d, T), eval_seeds, m, ε=0)` for each domain.
5. Results: `rewrite_episode_using_tactics`; `induce_tactics` (slices → pairwise `generalize` →
   score) → `tactic00k` appended → `new_tactic.rewrite_episode` on all episodes →
   `recompute_negatives`.
6. `m.fit(episodes)`: `extract_examples` (+augmentation) → 2048 × (`get_loss` → backward → Adam).
7. `torch.save(m, 'it.pt')`.

## 11. Differences between the paper and the implementation

| Topic | Paper (v1) | Released code/config |
|---|---|---|
| Problems per training batch | "after every batch of 500 problems" (§6.1) | 5 searchers × 50 = **250** per iteration |
| Tactic threshold | "utility above a threshold U_min" | threshold compared to **occurrence count m** (`min_tactic_score: 50`), utility only ranks |
| Loss | described in words (ConPoLe) | softmax cross-entropy over positive + all legal alternatives, batch size 1 |
| Hyper-parameters (beam, depth, lr, GRU sizes, iterations) | not stated | 56 / 18 / 1e-3 / 64-256-2 layers / 50 iterations |
| Normalization (`normalize: true`) | – | config key unused |
| Data augmentation | not described | random step insertion (p = 0.5) |
| Evaluation | "held-out problems", count not stated | seeds 0–99 per domain (train seeds start at 500), evaluated before each update |
| Curriculum script | 5 sections in the paper | code maps only 3 sections; `s.arrow` bug |
