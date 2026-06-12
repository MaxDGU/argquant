# ArgQuant — Agent Context

## What this repo is

Two layers, one cognitive model:

1. **Simulation layer (original work, root + `Behavior/` + `network/`):** RSA agents
   trading off **informativity** against **argumentativity** (persuasion), speaking in
   quantifier sentences ({all, most, some, none} × {right, wrong}) about binomial
   outcomes. Used to study misinformation spread on networks with varying proportions
   of argumentative speakers and vigilant listeners.
2. **LLM port layer (new, `cognitive_model/ArgQuant/`):** port of this model into the
   cognitive-model-grounded steering/probing framework of the (private) repo
   `PriorComputers/cogmodel-mechinterp`, to replicate and extend Murthy et al. 2025
   (arXiv:2506.20666) and the polite-speech steering work with persuasion instead of
   politeness. The directory is laid out to drop directly into that repo's
   `src/cognitive_model/` next to `RSAPoliteSpeech/` and `Indebtedness/`.

## The model in one paragraph

Speaker observes evidence (k of M binomial successes), chooses an utterance u.
Utility = ψ·U_inf + (1−ψ)·U_arg, softmaxed with optimality α. U_inf(u, k) =
log P_L0(k|u) from **analytic quantifier semantics** (no LLM elicitation needed —
cleaner than polite speech's elicited θ). U_arg(u) = argumentative strength: either
Good/Merin log-likelihood ratio for a hypothesis pair (`argStr_for_0.8` in lookups)
or expected-rate E[r | u true] (`argStr_expRate`, hypothesis-free, **preferred for
the LLM port** since persuasion targets vary by scenario). ψ ∈ [0,1] is the analog
of polite speech's φ; persuasion *direction* lives in the scenario stake, not the
parameter (see below).

## Key files

- `generate-setup.py` — builds the semantics/informativity/argstrength lookup tables in `data/`
- `agent_simple_new.py`, `Behavior/agent.py` — simulation agents (consume precomputed SP1–SP3 speaker lookups: informative / arg-up / arg-down types)
- `data/RSArgNet-infor-argSrt-lookup*.csv` — per-utterance informativity + arg-strength
- `cognitive_model/ArgQuant/scripts/compile_vignettes.py` — generates the NL vignettes (regenerate, don't hand-edit the CSV)
- `cognitive_model/ArgQuant/assets/vignettes/argquant-vignettes-v1.csv` — 90 vignettes: 6 domains × 3 stake conditions {none, up, down} × 5 states
- `cognitive_model/ArgQuant/assets/utterances.json` — fixed 8-utterance answer set (politeness-pipeline-compatible `valence` field = E[count|u] scaled to [−5,5])
- `cognitive_model/ArgQuant/README.md` — full politeness↔argquant structural mapping + open design questions

## Design decisions for the LLM port (settled 2026-06-12, see README for open ones)

- **ψ ∈ [0,1]**, exactly mirroring φ, so the cogmodel-mechinterp CAA/eval/Stan pipeline ports with a rename. Persuasion direction is **counterbalanced in scenarios** (`stake_direction` ∈ {none, up, down}: neutral expert / salesperson / rival buyer); signed analyses group on that column. Characters carry NO described values (Murthy convention): ψ is imposed only via RSA-sampled forced completions at extraction, and recovered only via Stan fits per condition — never written into vignette text.
- **States**: counts {0, 3, 5, 7, 10} of 10, indexed 1–5 (`true_state`) for schema parity with polite speech's 5 stars. Endpoints required so "all"/"none" are satisfiable.
- **Vignette CSV schema** is a superset of `politeness-vignettes-expanded-stars.csv` (same columns + `observed_count`, `stake_direction`).
- Literal semantics analytic; optional LLM elicitation only as a robustness check.

## Cautions for agents

- The simulation layer's speaker tables (SP1–SP3) are *discrete* speaker types; the
  continuous-ψ speaker for the LLM port must be computed fresh (the math is in
  `generate-setup.py` comments, lines ~234–260), not read from those CSVs.
- The related `skmur/many-wolves` repo (Murthy et al. paper code) has known bugs —
  prompt `None`-interpolation in the baseline condition, Anthropic system-prompt
  delivery, Llama-2 chat template on Llama-3.1, silent uniform-probability fallbacks.
  Do not port code from it uncritically; `cogmodel-mechinterp` is the sounder base
  (uses `apply_chat_template`, has a `CognitiveModel` ABC).
- Multiple-choice forced-answer formats lean informative (cogmodel-mechinterp deck
  finding); persuasion effects may need the stake made salient, verify with pilots
  before scaling runs.

## Related context

- Murthy et al. 2025, value trade-offs via RSA: arXiv:2506.20666 (`skmur/many-wolves`)
- Steering proposal ("cognitive vectors"): ICLR 2026 draft, φ-parameterized CAA vectors
- Bilinear/conditional probes: Kim et al. arXiv:2509.21993; `cogmodel-mechinterp/src/probing/bilinear/`
- Yoon et al. 2020 polite speech (the φ model this mirrors)

## Conventions

- Plots: viridis colormap, `sns.set_style("ticks")`, `sns.set_context("paper")`,
  sans-serif 8–10pt, ~3.5×2.8in @ 300dpi, `sns.despine()` + `plt.tight_layout()`.
- Prefer regenerating assets via scripts over editing generated files.
