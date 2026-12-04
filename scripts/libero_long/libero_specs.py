"""BDDL subgoal predicate mapping, zero-shot VLM prompts, and splits for LIBERO-10.

Converts any LIBERO BDDL ``goal_state`` (e.g., ``['in', 'alphabet_soup_1',
'basket_1_contain_region']``) deterministically into:
  1. Canonical predicate IDs (``in__alphabet_soup_1__basket_1_contain_region``),
  2. Clean natural-language yes/no VLM verification questions (zero hand-coded
     per-task hacks — works generically on any LIBERO BDDL problem),
  3. Exact ``TASK_SPECS``-compatible physical specs for our decoupled
     physical-consequence monitor, Test-2 self-correction analysis, and
     closed-loop renewal evaluation.
"""

from __future__ import annotations

import re
from typing import Any


# Canonical LIBERO-10 task order (matches benchmark.get_benchmark_dict()["libero_10"]())
LIBERO10_TASKS: tuple[str, ...] = (
    "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
    "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
)

# Pre-registered 5-Train / 5-Held-Out unseen-task split stratified across scenes
# (Kitchen: 2 train / 2 held-out; Living Room: 2 train / 3 held-out; Study: 1 train)
LIBERO10_TRAIN5_TASKS: tuple[str, ...] = (
    LIBERO10_TASKS[0],  # Living Room 2: alphabet soup + tomato sauce in basket
    LIBERO10_TASKS[2],  # Kitchen 3: turn on stove + moka pot
    LIBERO10_TASKS[4],  # Living Room 5: two mugs on left/right plates
    LIBERO10_TASKS[5],  # Study 1: black book in back compartment of caddy
    LIBERO10_TASKS[9],  # Kitchen 6: mug in microwave and close it
)

LIBERO10_HELDOUT5_TASKS: tuple[str, ...] = (
    LIBERO10_TASKS[1],  # Living Room 2: cream cheese + butter in basket
    LIBERO10_TASKS[3],  # Kitchen 4: black bowl in bottom drawer and close it
    LIBERO10_TASKS[6],  # Living Room 6: white mug on plate + pudding right of plate
    LIBERO10_TASKS[7],  # Living Room 1: alphabet soup + cream cheese in basket
    LIBERO10_TASKS[8],  # Kitchen 8: both moka pots on stove
)

LIBERO10_SHORT_NAMES: dict[str, str] = {
    LIBERO10_TASKS[0]: "SoupSauceBasket",
    LIBERO10_TASKS[1]: "CheeseButterBasket",
    LIBERO10_TASKS[2]: "StoveMokaPot",
    LIBERO10_TASKS[3]: "BowlDrawerClose",
    LIBERO10_TASKS[4]: "TwoMugsPlates",
    LIBERO10_TASKS[5]: "BookCaddyBack",
    LIBERO10_TASKS[6]: "MugPuddingPlate",
    LIBERO10_TASKS[7]: "SoupCheeseBasket",
    LIBERO10_TASKS[8]: "BothMokasStove",
    LIBERO10_TASKS[9]: "MugMicrowaveClose",
}

_OBJECT_PHRASE_OVERRIDES: dict[str, str] = {
    "alphabet_soup": "the alphabet soup can",
    "tomato_sauce": "the tomato sauce can",
    "cream_cheese": "the cream cheese box",
    "butter": "the butter box",
    "basket": "the basket",
    "moka_pot": "the moka pot",
    "flat_stove": "the stove",
    "akita_black_bowl": "the black bowl",
    "white_cabinet": "the white cabinet",
    "porcelain_mug": "the white mug",
    "white_yellow_mug": "the yellow and white mug",
    "plate": "the plate",
    "black_book": "the black book",
    "desk_caddy": "the desk caddy",
    "chocolate_pudding": "the chocolate pudding box",
    "microwave": "the microwave",
}


def _humanize_entity(raw_name: str) -> str:
    """Convert a LIBERO BDDL object/region identifier into readable English."""
    s = str(raw_name).strip().lower()
    # Special region suffixes (longest-first so _back_contain_region matches before _contain_region)
    region_map = (
        ("_back_contain_region", " back compartment"),
        ("_plate_right_region", " area to the right of the plate"),
        ("_contain_region", ""),
        ("_heating_region", ""),
        ("_bottom_region", " bottom drawer"),
        ("_cook_region", " burner"),
    )
    suffix = ""
    for tail, rep in region_map:
        if s.endswith(tail):
            s = s[: -len(tail)]
            suffix = rep
            break

    # Handle numbered duplicates like moka_pot_2, plate_1 vs plate_2
    m = re.match(r"^(.*?)_(\d+)$", s)
    base, idx = (m.group(1), int(m.group(2))) if m else (s, None)

    if base == "plate" and idx == 1:
        phrase = "the left plate"
    elif base == "plate" and idx == 2:
        phrase = "the right plate"
    elif base == "living_room_table":
        phrase = "the table"
    elif base in _OBJECT_PHRASE_OVERRIDES:
        phrase = _OBJECT_PHRASE_OVERRIDES[base]
        if idx is not None and idx > 1:
            phrase = f"{phrase} #{idx}"
    else:
        phrase = f"the {base.replace('_', ' ')}"
        if idx is not None and idx > 1:
            phrase = f"{phrase} #{idx}"

    if suffix:
        return f"{phrase}{suffix}".replace("the table area", "the area")
    return phrase


def bddl_predicate_id(pred: list[str] | tuple[str, ...]) -> str:
    """Stable canonical predicate key for a BDDL goal atom."""
    return "__".join(str(tok).strip().lower() for tok in pred)


def bddl_predicate_question(
    pred: list[str] | tuple[str, ...],
    task_instruction: str = "",
    *,
    prompt_version: str = "v1",
) -> str:
    """Generate a crisp zero-shot visual yes/no verification question from any BDDL goal atom.

    ``prompt_version``:
      - ``"v1"``: legacy single-image side-by-side phrasing (archived initial LIBERO-10 run).
      - ``"v2"``: clean 2-image phrasing matching the separate Table/Wrist views sent to the
        VLM, plus RoboCasa-style gripper-release disambiguation for ``in`` / ``on`` goals.
    """
    ver = str(prompt_version).strip().lower()
    if ver not in ("v1", "v2"):
        raise ValueError(f"Unsupported prompt_version={prompt_version!r}; expected 'v1' or 'v2'")

    verb = str(pred[0]).strip().lower()
    if ver == "v1":
        ctx = (
            f"The robot is executing a tabletop manipulation task: \"{task_instruction.strip()}\". "
            "The image shows two synchronized views side-by-side: third-person table view (left) and wrist camera (right). "
            if task_instruction
            else "The image shows two synchronized tabletop robot views side-by-side: third-person view (left) and wrist camera (right). "
        )
        if verb == "in" and len(pred) >= 3:
            obj_p = _humanize_entity(pred[1])
            tgt_p = _humanize_entity(pred[2])
            q = f"Is {obj_p} currently placed inside {tgt_p}?"
        elif verb == "on" and len(pred) >= 3:
            obj_p = _humanize_entity(pred[1])
            tgt_p = _humanize_entity(pred[2])
            q = f"Is {obj_p} currently resting on {tgt_p}?"
        elif verb == "turnon" and len(pred) >= 2:
            tgt_p = _humanize_entity(pred[1])
            q = f"Is {tgt_p} currently turned on (indicator light or burner knob switched on)?"
        elif verb == "close" and len(pred) >= 2:
            tgt_p = _humanize_entity(pred[1])
            q = f"Is {tgt_p} currently closed?"
        elif verb == "open" and len(pred) >= 2:
            tgt_p = _humanize_entity(pred[1])
            q = f"Is {tgt_p} currently open?"
        else:
            args_str = " ".join(_humanize_entity(x) for x in pred[1:])
            q = f"Is the subgoal '{verb} {args_str}' currently satisfied?"
        return f"{ctx}{q} Answer strictly Yes or No."

    # Clean v2: no contradictory side-by-side preamble; explicit release/state disambiguation
    ctx = f"Task: \"{task_instruction.strip()}\". " if task_instruction and task_instruction.strip() else ""
    if verb == "in" and len(pred) >= 3:
        obj_p = _humanize_entity(pred[1])
        tgt_p = _humanize_entity(pred[2]).replace("the white cabinet bottom drawer", "the bottom drawer of the white cabinet")
        q = f"Is {obj_p} currently resting inside {tgt_p} (released and not held in the air by the robot gripper)?"
    elif verb == "on" and len(pred) >= 3:
        obj_p = _humanize_entity(pred[1])
        tgt_p = _humanize_entity(pred[2])
        q = f"Is {obj_p} currently resting on {tgt_p} (released and not held in the air by the robot gripper)?"
    elif verb == "turnon" and len(pred) >= 2:
        tgt_p = _humanize_entity(pred[1])
        q = f"Is {tgt_p} currently turned on (burner active or indicator light glowing)?"
    elif verb == "close" and len(pred) >= 2:
        tgt_p = _humanize_entity(pred[1]).replace("the white cabinet bottom drawer", "the bottom drawer of the white cabinet")
        if tgt_p == "the microwave":
            tgt_p = "the microwave door"
        q = f"Is {tgt_p} currently fully closed (shut, not open or ajar)?"
    elif verb == "open" and len(pred) >= 2:
        tgt_p = _humanize_entity(pred[1]).replace("the white cabinet bottom drawer", "the bottom drawer of the white cabinet")
        if tgt_p == "the microwave":
            tgt_p = "the microwave door"
        q = f"Is {tgt_p} currently open?"
    else:
        args_str = " ".join(_humanize_entity(x) for x in pred[1:])
        q = f"Is the subgoal '{verb} {args_str}' currently satisfied?"
    return f"{ctx}{q}"


def is_placement_bddl_predicate(pred: list[str] | tuple[str, ...]) -> bool:
    return str(pred[0]).strip().lower() in ("in", "on")


def extract_goal_specs(
    goal_state: list[list[str]],
    task_instruction: str = "",
    *,
    prompt_version: str = "v1",
) -> list[dict[str, Any]]:
    """Build ordered goal predicate metadata list for a LIBERO task."""
    specs = []
    for pred in goal_state:
        pid = bddl_predicate_id(pred)
        verb = str(pred[0]).strip().lower()
        specs.append(
            {
                "predicate_id": pid,
                "bddl_atom": [str(x) for x in pred],
                "verb": verb,
                "is_placement": verb in ("in", "on"),
                "object_name": str(pred[1]) if len(pred) >= 2 else None,
                "target_name": str(pred[2]) if len(pred) >= 3 else None,
                "question": bddl_predicate_question(
                    pred, task_instruction=task_instruction, prompt_version=prompt_version
                ),
            }
        )
    return specs
