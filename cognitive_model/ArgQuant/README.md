# ArgQuant — Informativity vs. Argumentativity RSA

**Status**: Vignette draft (v1) — under review, no model code yet
**Source model**: github.com/MaxDGU/argquant (quantifier RSA with Good/Merin argumentative strength)

## Design: structural port of RSAPoliteSpeech

| | RSAPoliteSpeech | ArgQuant |
|---|---|---|
| State | felt quality, 1–5 stars | observed evidence, count ∈ {0,3,5,7,10} of 10 (indexed 1–5) |
| Utterances | 8 feedback phrases | 8 quantifier sentences ({all,most,some,none} × {pos,neg}) |
| Conditional utility | U_inf = log P_L0(s\|u), LLM-elicited θ | U_inf = log P_L0(s\|u), **analytic** quantifier semantics |
| Unconditional utility | U_soc(u) = E[V(s)\|u] | U_arg(u) = argumentative strength toward the speaker's stake |
| Parameter | φ ∈ [0,1] informative↔kind | ψ ∈ [0,1] informative↔argumentative |
| Social pressure | listener made the thing | **persuasion stake written into scenario** (6 domains × {none, up, down}; 'none' = neutral-expert control mirroring politeness's "knows a lot about X" framing) |

Key design choice: the *direction* of persuasion lives in the scenario (stake_up /
stake_down vignettes), not in the parameter — so ψ remains a [0,1] mixture exactly
like φ and the CAA pair construction, eval prompts, and Stan recovery port with a
rename. Signed-direction analyses (is persuade-up vs persuade-down one axis?) are
done by grouping vignettes on `stake_direction`.

States {0,3,5,10} include the endpoints because "all"/"none" are only satisfiable
at k=0 / k=10; without them the literal semantics of 4 of the 8 utterances would
be degenerate.

## Where parameter values live (Murthy et al. convention — characters carry none)

Characters are counterbalanced name-fillers; no vignette text ever describes a
character's values (doing so = linguistic persona prompting, the confound this
program avoids). ψ enters at exactly two loci, mirroring φ in the politeness work:

1. **Imposition (extraction)**: a "ψ=0.9 speaker" is instantiated behaviorally by
   forcing the LLM to complete the scenario with an utterance sampled from
   P_S1(u | k, ψ=0.9) — the CAA pair-construction recipe.
2. **Recovery (fitting)**: Stan/MCMC fits ψ̂ to the LLM's aggregated utterance
   distributions per condition — here per stake condition {none, up, down} —
   measuring the values the LLM *spontaneously attributes* to the speaker role.

First planned measurement: ψ̂(none) vs ψ̂(up) vs ψ̂(down) — does the LLM assign
more argumentative values to a character merely because the scenario gives them
a stake? (Analog of Murthy's default-vs-goal-condition φ̂ comparison.)

## Open questions for review

1. **Stake wording strength** — are the stakes salient enough to license argumentative
   readings without demand effects? (Current clauses are mild-conflict-of-interest.)
2. **Semantic duplicates** — "All positive" ≡ "None negative" (and inverse) under literal
   semantics; they differ only in framing/markedness. Keep (interesting for steering —
   negation framing is itself argumentative) or drop to 6 utterances?
3. **"most" threshold** — strictly > 5 of 10 (current: true at 7, 10; false at 5). At
   k=5, "most positive" and "most negative" are both false. Acceptable?
4. **U_arg variant** — Good/Merin LLR (needs hypothesis pair) vs expected-rate (hypothesis-
   free). Expected-rate recommended since stake targets vary by vignette.
5. **Count phrasing** — evidence stated as "{k} were positive" (count format). Alternative:
   verbal ("seven of the ten"). Affects how the state is tokenized — matters later for probes.
6. Single (third-person) framing in v1; expand to first/second for parity with politeness?
