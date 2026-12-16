# Progress summary — reproducing *Peano: Learning Formal Mathematical Reasoning*

## 1. Problem (what the paper tries to do)

Can a computer learn school algebra **from scratch**, with no human solutions, inside a fully
formal proof system where every step is checked?

* **Peano** is a small theorem-proving language (written in Rust). For algebra it is given only
  axioms such as *commutativity* `a+b = b+a`, *add the same thing to both sides*, and *evaluate
  arithmetic*.
* Because every axiom can only be applied in finitely many ways at each step, the set of possible
  next steps is **finite and can be listed**. That turns proving into a search problem a learning
  agent can attack.
* Tasks: 5 Khan Academy algebra sections, from easiest to hardest — substituting & evaluating
  expressions, combining like terms, one-step +/− equations, one-step ×/÷ equations, two-step
  equations. Problems are generated randomly from templates.
* Why it is hard: written in raw axioms, even `x + 1 = 2` needs several steps; a random agent finds
  that solution with probability around 10⁻¹² (paper §3).

## 2. Existing approach (the paper's method)

1. **Search:** beam search (keep the 56 most promising partial solutions, up to 18 decisions deep)
   guided by a neural **policy**: a character-level bidirectional GRU that scores each possible next
   step given the current solution text.
2. **Learn from successes (ConPoLe — contrastive policy learning):** for each step of a found
   solution, train the policy so that the step actually taken scores higher than every other legal
   step at that point (a softmax/cross-entropy "pick the right one" loss).
3. **Tactic induction (abstraction learning):** look at all solutions found so far, find step
   sequences that occur again and again, and generalize them (anti-unification: keep what is
   common, turn what differs into parameters). Frequent, compressing patterns become new
   single actions ("tactics"), and old solutions are rewritten with them. Harder problems then
   become *shorter* and therefore findable.
4. **Curriculum reconstruction:** because tactics build on each other, their dependency graph
   suggests an order in which to learn the sections; the paper shows this order resembles Khan
   Academy's and is better than random.

Paper claims (qualitative, **not our numbers**): the bare agent learns the first two sections but
stalls on equations; with tactic induction it eventually solves all five sections.

## 3. Our reproduction so far (measured, preliminary)

Setup (details in `experiment_configurations.md`): R1 = bare ConPoLe, R2 = ConPoLe + tactic
induction, otherwise identical (seed 0, same training problems per iteration, 250 problems per
iteration, beam 56 / depth 18, released hyper-parameters). Evaluation: 20 fixed held-out problems per
domain (seeds 0-19). Both runs completed 4 training iterations on a laptop GPU (RTX 2050), about 2.5 h each;
the figures show evaluations after 0-3 completed iterations.

| domain | R1 (bare) | R2 (+tactics) |
|---|---|---|
| Substituting & evaluating | 15/20 (75%) | **20/20 (100%)** |
| Combining like terms | 12/20 (60%) | 12/20 (60%) |
| One-step +/- equations | 5/20 (25%) | 5/20 (25%) |
| One-step x/÷ equations | 9/20 (45%) | 9/20 (45%) |
| Two-step equations | 0/20 (0%) | 0/20 (0%) |

* Training problems solved (cumulative, 1000 attempts each): R1 222, R2 272.
* R2 induced 2 tactics: `tactic000 = eval; rewrite` (evaluate a sub-expression and substitute it back)
  at iteration 1, and `tactic001 = tactic000; tactic000` at iteration 2 - a tactic built on a tactic.
  `example_proof.txt` shows R2 solving `x = (8·-1)·(2·3)` in 2 tactic calls instead of 6 primitive
  steps (3 × eval + rewrite; `eval` only evaluates one operation on two literal numbers).
* Identical starting behaviour: at iteration 0, R1 and R2 produced identical episodes and evaluations
  (verified), so differences come from the method rather than from randomness.
* **What this does and does not show.** It is consistent with the paper's early-learning picture:
  both agents learn the first two sections first, and nothing solves two-step equations yet. The
  only domain difference (substitution 15/20 vs 20/20) is not significant: both runs see the same 20
  problems, so the paired exact McNemar test applies (5 vs 0 discordant problems, p = 0.0625; the
  unpaired Fisher test would give p ≈ 0.047); single seed, one domain of five, so it is a suggestive early signal and **not yet
  evidence** for the paper's main claim (that tactics are needed to reach the equation domains).

## 4. Future plan

1. Continue R1 and R2 on a cloud GPU (Modal L4), matched iteration for iteration, from the saved
   checkpoints (no restart); evaluate the final checkpoint explicitly.
2. Larger evaluation (100 problems/domain) and, if budget allows, a second seed.
3. Compare against the paper's qualitative claim: does only R2 progress on one- and two-step equations?
4. R3: rebuild the curriculum order from the tactic dependency graph (5-domain fix already prepared).
5. R4 (second-generation agent) and tactic-induction cost diagnostics (prepared) for the final
   presentation.
