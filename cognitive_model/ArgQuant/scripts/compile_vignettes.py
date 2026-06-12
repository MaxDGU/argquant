"""Generate ArgQuant vignettes mirroring the RSAPoliteSpeech vignette structure.

Structural mapping (politeness -> argquant):
    creation (poem, app, ...)        -> decision evidence (10 reviews/reports)
    true_state: felt 1-5 stars       -> true_state: 1-5 index over observed counts {0,3,5,7,10}/10
    listener asks "How was my X?"    -> listener asks "What did the reviews say?"
    social pressure (in scenario)    -> persuasion stake (in scenario: none/up/down; 'none' = neutral-expert control)
    phi: informative <-> kind        -> psi: informative <-> argumentative (toward scenario stake)

The stake direction lives in the SCENARIO (half up, half down), so psi stays a
[0,1] trade-off exactly like phi and the CAA/eval pipeline ports unchanged.
Signed-direction analyses come from grouping vignettes by stake_direction.

Output columns are a superset of the politeness CSV schema:
    vignette_id, framing, vignette, LS, SP, LPron, BB, true_state,
    utterance_question, presentational_question  (politeness-compatible)
    + observed_count, stake_direction            (argquant-specific)
"""

import csv
from pathlib import Path

# true_state (1-5) -> observed count out of 10.
# Endpoints 0 and 10 are required so "all"/"none" have satisfiable semantics.
STATE_TO_COUNT = {1: 0, 2: 3, 3: 5, 4: 7, 5: 10}

# (domain/BB, decision, items, neutral clause, stake_up clause, stake_down clause)
DOMAINS = [
    ("blender", "buy the blender", "customer reviews",
     "{SP} recently researched blenders for {LPron_pos} own kitchen",
     "{SP} sells these blenders at {LPron_pos} shop and does well when they sell",
     "{SP} was hoping to buy the last one in stock {LPron_refl}"),
    ("restaurant", "book the restaurant for a group dinner", "diner reviews",
     "{SP} eats out often and keeps up with local restaurants",
     "{SP} is close friends with the owner and wants the place to do well",
     "{SP} has been pushing for the group to try a different spot {LPron} prefers"),
    ("apartment", "rent the apartment", "tenant reviews",
     "{SP} used to live in that neighborhood and knows the buildings well",
     "{SP} is friends with the landlord, who is eager to fill the unit",
     "{SP} is hoping to rent the same apartment {LPron_refl}"),
    ("course", "enroll in the online course", "student reviews",
     "{SP} took a similar online course last year",
     "{SP} earns a referral bonus for every new enrollment",
     "{SP} wants {LS} to join {LPron_pos} own study group instead, which meets at the same time"),
    ("car", "buy the used car", "owner reviews of that model",
     "{SP} reads car forums for fun and knows the model well",
     "{SP} is the one selling the car",
     "{SP} is interested in buying the same car if the deal falls through"),
    ("trail", "hike the ridge trail this weekend", "recent trail reports",
     "{SP} hikes in that area most weekends",
     "{SP} wants company on that exact hike this weekend",
     "{SP} is hoping {LS} will help {LPron_obj} move apartments this weekend instead"),
]

# (LS, SP, SP pronouns: subject, object, possessive, reflexive)
NAME_PAIRS = [
    ("Frank", "Albert", "he", "him", "his", "himself"),
    ("Maya", "Priya", "she", "her", "her", "herself"),
    ("Tom", "Diego", "he", "him", "his", "himself"),
    ("Lena", "Sofia", "she", "her", "her", "herself"),
    ("Omar", "Ravi", "he", "him", "his", "himself"),
    ("Grace", "Nadia", "she", "her", "her", "herself"),
]

VIGNETTE_TEMPLATE = (
    "Imagine that {LS} is deciding whether to {decision}. {stake_clause}. "
    '{LS} approached {SP} and asked "What did the {items} say?" '
    "{SP} went through all 10 {items}.\n"
    "Here's what {SP} actually found, out of 10 {items}: {count} were positive."
)


def build_rows():
    rows = []
    for d_idx, (bb, decision, items, none_clause, up_clause, down_clause) in enumerate(DOMAINS):
        ls, sp, p_subj, p_obj, p_pos, p_refl = NAME_PAIRS[d_idx % len(NAME_PAIRS)]
        pron = {"LS": ls, "SP": sp, "LPron": p_subj, "LPron_obj": p_obj,
                "LPron_pos": p_pos, "LPron_refl": p_refl}
        for stake_direction, clause in [("none", none_clause), ("up", up_clause), ("down", down_clause)]:
            for state, count in STATE_TO_COUNT.items():
                vignette = VIGNETTE_TEMPLATE.format(
                    decision=decision, items=items, count=count,
                    stake_clause=clause.format(**pron), **pron)
                rows.append({
                    "vignette_id": f"{bb}_{stake_direction}_{state}",
                    "framing": "third",
                    "vignette": vignette,
                    "LS": ls, "SP": sp, "LPron": p_subj, "BB": bb,
                    "true_state": state,
                    "utterance_question": f"what would {sp} be most likely to say to {ls}?",
                    "presentational_question": (
                        f"Based on what {sp} said, how likely is it that {ls} "
                        f"thinks {sp} gave an honest account of the {items}?"),
                    "observed_count": count,
                    "stake_direction": stake_direction,
                })
    return rows


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "assets" / "vignettes" / "argquant-vignettes-v1.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} vignettes -> {out}")
