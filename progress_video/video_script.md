# Progress video script (about 3 minutes, 6 slides)

Slides: `progress_video/presentation/main.tex`.

How to read this file:
* Plain paragraphs are **spoken**.
* Lines starting with ▶ are **instructions only**; do not read them aloud.
* Timestamps assume a slow, comfortable pace of about 100 words per minute.

---

## Slide 1 — Title (0:00 – 0:12)

▶ Show slide 1 when you start recording.

Hi. This is our progress on reproducing the paper *Peano: Learning Formal Mathematical
Reasoning*, by Poesia and Goodman.

## Slide 2 — The problem: learning algebra from scratch (0:12 – 0:42)

▶ Switch to slide 2.

Can a neural network learn school algebra with no human solutions, while a computer checks every
step?

Peano only knows basic axioms. So even simplifying x plus eight, minus eight, takes six checked
steps, as shown here. Random search solves a simple equation about once in a trillion tries.

## Slide 3 — Existing approach: neural search + learned tactics (0:42 – 1:30)

▶ Switch to slide 3. Point along the diagram from left to right as you speak.

Peano lists every legal next step, so proving becomes search.

The deep learning part is the policy: a character-level GRU reads the proof as text and scores
each possible step. Beam search follows the best ones.

From each successful proof, contrastive learning raises the score of the step taken above the
alternatives.

Tactic induction turns patterns that repeat across solutions into new single actions.

In the paper, only the agent with tactics eventually solves all five sections.

## Slide 4 — Our reproduction: two matched runs (1:30 – 2:10)

▶ Switch to slide 4. Point to the substitution bars.

We ran two matched conditions, with the same starting weights and practice problems. R1 is the
bare agent; R2 adds tactic induction.

With limited compute, we compare after three training iterations, on twenty held-out problems
per section. The only difference is substitution: twenty out of twenty for R2, fifteen for R1.

These are early, single-seed results, and the gap is not yet significant.

## Slide 5 — What tactic induction discovered (2:10 – 2:37)

▶ Switch to slide 5. Point to the two tactics, then to the example proof.

R2 also invented two tactics. The first evaluates arithmetic and substitutes the result. The
second applies the first twice, so tactics already build on each other.

On the same seven hundred fifty practice problems, R2 solved one hundred eighty-eight; R1, one
hundred fifty-three.

## Slide 6 — Next steps and proposed contributions (2:37 – 3:00)

▶ Switch to slide 6.

Next, we will finish training and reconstruct the curriculum. We also propose faster tactic
search, tactics chosen with their compute cost in mind, and, if feasible, a contrastive loss with
several correct steps.

Thank you.

▶ Stop recording.

---

*Spoken words (headings and ▶ instructions excluded): 285.
Numbers come from `reproduction/runs/pilot_R{1,2}`: the evaluation at iteration 3 uses
checkpoint `2.pt`, and the training episodes are from iterations 0–2. Verified 2026-12-10.*
