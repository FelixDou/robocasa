"""R2: expert recoveries at the alarm states (plan step R2 of "Redesign after Gate A").

Plan: docs/recovery_harvest_finetune_plan.md, "R2 design". From each class-2
alarm state, an executor replays a human-demo segment for the stage the state
is stuck on (R1 source: segment replay), then XR-1 continues under the task
instruction. The parts:

* **R2a source matching** (``plan_attempt``, no simulator). The facts it reads
  (what the gripper holds, object and base poses) come from the restored alarm
  snapshot, because the R0 audit stores neither orientations nor the base pose.
* **R2b executor** (``run_program``). A program of phases:
  ``release`` (open, lift, back off), ``navigate`` (scripted, to
  ``compute_robot_base_placement_pose``), ``track`` (a source step's
  end-effector poses, moved into the alarm scene through the step's reference
  frame, with the source's gripper commands) and ``set_aside`` (the wrong
  cutting tool off the board). It talks to the world through a small adapter,
  so the state machine is tested here on a kinematic stand-in.
* **Checks and Gate R** (``self_replay_summary``, ``transfer_summary``,
  ``gate_r``, no simulator).

Actions are the environment's 12-d vector (end-effector position delta,
rotation delta, gripper, base motion, control mode), the space XR-1 acts in.
The arm and base gains (action -> motion per step) are measured by
``probe-controls`` instead of read from robosuite internals, and every
pose the executor uses is in the observation's own convention (the state keys
the policy and the LeRobot demos share).

Commands: ``probe-controls``, ``self-replay``, ``transfer``, ``gate-r``
(simulator) and ``analyze`` (no simulator).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np

from robocasa.recovery import base_planner as bp
from robocasa.recovery import expert_segments as es
from robocasa.recovery import recoverability_ladder as ladder


# ---- frozen with this code (26 November 2026, before any R2 output) ----------------------------

ATTEMPTS_PER_STATE = 10       # Gate R: attempts per class-2 state, from distinct sources where available
GATE_R_MIN_SHARE = 0.5        # class-2 states with >= 1 full-task success among their attempts
BUDGET_FRACTION = 0.5         # fixed budget from the alarm, expert time included (as Phase A)
HOLD_STEPS = 5                # the expert stops once the stage predicate holds this long
TAIL_STEPS = es.BOUNDARY_TOLERANCE + HOLD_STEPS   # hold still after the program: a demo's predicate may
                              # turn true up to BOUNDARY_TOLERANCE frames after its segment ends
SEGMENT_SLACK = 0.5           # expert cap: executed source frames x (1 + slack), navigation apart
NAVIGATE_MAX_STEPS = 300
NAV_PLANNED_MAX_STEPS = 600   # a planned path may be longer: 1.5x its length at NAV_STEP_POS, within this
NAV_POS_TOL, NAV_COS_TOL = 0.20, 0.98        # NavigateKitchen's success test
NAV_FINE_POS, NAV_FINE_YAW = 0.05, 0.05      # m, rad: the controller drives on to this before stopping
NAV_STEP_POS, NAV_STEP_YAW = 0.02, 0.05      # per-step displacement limits (0.4 m/s, 1 rad/s at 20 Hz)
NAV_TRIGGER = 0.25            # m: navigate before the first step if no source has its reference this close
RANK_YAW_WEIGHT = 0.1         # m per rad in the source ranking distance
APPROACH_POS_STEP, APPROACH_ROT_STEP = 0.01, 0.05   # m, rad per step toward a step's first pose
SETTLE_TOL, SETTLE_STEPS = 0.01, 20
TRACK_TOL = 0.02              # m: a source frame is held until the end effector is this close
FEEDBACK_GAIN = 0.3           # share of the pose error added to the demo's own arm action each frame
CATCHUP_GAIN = 0.5            # share of the error commanded while a frame is not yet reached (no feedforward)
TRACK_YAW_TOL = 0.05          # rad: ... and, in the source's base-mode frames, the base this close in heading
TORSO_TOL = 0.01              # m: the torso follows the source's base height beyond this
TORSO_MIN_GAIN = 1e-4         # m per step per unit action: below this the probe found no torso motion
RELEASE_OPEN_STEPS, RELEASE_LIFT, RELEASE_BACKOFF = 10, 0.10, 0.10
SET_ASIDE_LIFT, SET_ASIDE_SIDE, SET_ASIDE_LOWER = 0.15, 0.30, 0.10
PLACE_EDGE_MARGIN = 0.08      # m: a place on a fixture lands at least this far inside its top's edge,
PLACE_FIXTURE_MARGIN = 0.12   # m: ... this far from any other fixture at the top's height (a sink),
PLACE_OBJECT_MARGIN = 0.15    # m: ... and this far from objects standing there
PLACE_SLIDE_STEP = 0.025      # m between candidate base positions along the fixture's front
ALIGN_SHIFT_MAX = 0.20        # m: an aligned base pose inside an obstacle moves at most this far out
ALIGN_SHIFT_STEP = 0.025      # m between the candidate shifts
DOOR_MISMATCH = 1.0           # rank penalty: another door type or hinge side than the source's
DOOR_ROLE_MISMATCH = 0.1      # rank penalty: another door of the fixture (left/right, freezer)
DOOR_SOURCES_MAX = 40         # fixture sources measured per stage (episode order); the rest rank last
DOOR_FORMAT = 2               # source_doors.jsonl rows with the door's axis, anchor and joint track
DOOR_Q_TOL = 1e-3             # the door's joint read from the demo's states vs the restored simulator
GRIPPER_SPAN = 0.076          # m: widest object (narrow horizontal side) the scripted grasp takes (fingers open 0.08)
GEOM_GRASP_SPAN = 0.072       # m: widest collision-mesh feature for a geometry-based grasp (>= 4 mm margin per finger)
GEOM_GRASP_MIN_WIDTH = 0.002  # m: ignore degenerate slices thinner than 2 mm
GEOM_GRASP_OPEN_INNER = 0.038 # m: inner edge of the open-finger descent box from grasp centre (open half-span ~0.040)
GEOM_GRASP_OPEN_OUTER = 0.056 # m: outer edge of the open-finger descent box from grasp centre
GEOM_GRASP_FINGER_HALF = 0.018  # m: finger collision box half-width along the pad face (tangent n)
GEOM_GRASP_STRIP_HALF = 0.014   # m: strip half-width along tangent n when clustering graspable features
GEOM_GRASP_BAND_HALF = 0.015    # m: vertical band half-height around a candidate pad height
GEOM_GRASP_GAP = 0.018          # m: gap along closing axis g that splits disconnected features (e.g. hollow mug rim)
GEOM_GRASP_PALM_Z = 0.042       # m: height above pad centre where the gripper palm starts
GEOM_GRASP_PALM_G = 0.048       # m: palm collision box half-width along g
GEOM_GRASP_PALM_N = 0.025       # m: palm collision box half-width along n
GEOM_GRASP_ANGLES = 12          # candidate closing angles across [0, pi) (15 deg step)
GEOM_GRASP_STEP_N = 0.015       # m: sliding step along tangent axis n
GEOM_GRASP_TILT_MIN_HEIGHT = 0.12  # m: pitch geom grasp toward base on tall objects (kettles) to clear wall cabinets
GEOM_GRASP_TILTS = (50, 40, 30, 20, 0)  # deg: approach tilt angles tried from largest to vertical
DRAWER_PICK_TRIGGER = 0.70      # pull a partially open slide drawer further open before picking an object inside it
DRAWER_PICK_GOAL = 0.88         # target open fraction so tools clear the counter overhang
DRAWER_PICK_STANDOFF = 0.44     # m: base standoff in front of the opened drawer handle
DRAWER_PICK_CYCLES = 2          # pull cycles for opening a slide drawer before pick
GRASP_DEPTH = 0.03            # m: the finger pads close this far below the object's top ...
GRASP_CLEAR = 0.01            # m: ... and at least this far above its bottom
GRASP_ABOVE = 0.10            # m: the pre-grasp pose stands this far above the grasp
GRASP_LIFT = 0.12             # m: lift after closing
GRASP_CLOSE_STEPS = 15
GRASP_STEPS = 150             # steps the scripted grasp adds to the expert cap
GRASP_CEILING = 0.25          # m: free height the hand needs above the pads to come down from above
GRASP_HEADROOM_PROBE = 0.60   # m: how far up the ceiling rays look (beyond GRASP_CEILING only logged)
GRASP_FINGER = 0.01           # m: finger thickness outside the object's narrow side, for the ceiling rays
GRASP_HAND_HALF = 0.04        # m: the hand's half breadth along the object's long side, for the ceiling rays
GRASP_FRONT_HEADROOM = 0.38   # m: with something over the object closer than this, the hand comes in from the front
GRASP_FRONT_MIN_HEADROOM = 0.08   # m: ... if at least this much is free above the pads (hand half height and lift)
GRASP_FRONT_ENTRY = 0.45      # m: the front approach starts this far (horizontally) from the robot base ...
GRASP_FRONT_PRE = 0.12        # m: ... and at least this far in front of the grasp
GRASP_FRONT_FLOOR = 0.012     # m: the pads close at least this far above the object's bottom (fingers clear the shelf)
GRASP_FRONT_LIFT = 0.02       # m: lift after closing, before backing out
GRASP_FRONT_HAND_HALF = 0.035  # m: the hand's half height over the pads when its fingers close sideways
GRASP_ROUND = 1.15            # a box whose two horizontal sides differ less than this ratio is taken as round
PICK_STANCE_R = (0.50, 0.70)  # m: a front-grasp stance puts the robot base this far (horizontally) from the object ...
PICK_STANCE_R_STEP = 0.05
PICK_STANCE_SPREAD = 2.1      # rad: ... within this much either way of the current direction ...
PICK_STANCE_YAW_STEP = math.radians(15)   # ... in these steps
PICK_STANCE_HAND = 0.09       # m: the hand's half breadth across the corridor to the object (fingers closing sideways)
PICK_STANCE_FOREARM = 0.15    # m: a corridor ray this far over the pads stands for the forearm
PICK_STANCE_SHORT = 0.15      # m: the corridor rays stop this short of the robot base
PICK_STANCE_GAP = 0.05        # m: the base box keeps this far from anything at the stance
PLACE_ABOVE = 0.07            # m: scripted place carries the object's bottom this far above the receptacle's top
PLACE_MIN_ABOVE = 0.03        # m: ... at least this far above it when an overhead ceiling caps the carry height
PLACE_RELEASE_CLEAR = 0.02    # m: the object's bottom lowers to this far above the receptacle surface before release
PLACE_SHALLOW_DEPTH = 0.10    # m: receptacles no taller than this (trays, boards, pancakes) probe their actual surface
PLACE_RETREAT = 0.10          # m: after opening, the hand backs off this far along -approach (up, or back from front)
PLACE_CEIL_MARGIN = 0.14      # m: hand clearance below an overhead cabinet for a horizontal (front) grasp ...
PLACE_CEIL_MARGIN_DOWN = 0.25  # m: ... and for a top-down grasp (matches GRASP_CEILING; wrist/link7 sits above pads)
PLACE_CEIL_PROBE_OFFSET = 0.15  # m: start receptacle ceiling rays this high above recep_top (above objects on it)
PLACE_CEIL_SPREAD = 0.08      # m: horizontal offset of the 4 outer ceiling rays around the centre
PLACE_RETRACT_CEIL = 0.15     # m: ceiling closer than this above eef (or +0.03 above object top) triggers pull-out
PLACE_RETRACT_MAX = 0.25      # m: farthest horizontal pull-out toward the base to clear an overhead shelf/lip
PLACE_RETRACT_STEP = 0.05     # m: increment when pulling out from under a shelf
PLACE_TUCK_DIST = 0.55        # m: before driving to a distant receptacle, pull an over-extended hand in to this reach
PLACE_TUCK_TRIGGER = 0.65     # m: ... when the hand starts farther than this horizontally from the base
PLACE_TUCK_MAX = 0.12         # m: ... by at most this much (avoid pulling into the torso)
PLACE_REACH_MIN_X = 0.28      # m: receptacle already comfortably in front of the base (skip driving)
PLACE_REACH_MAX = 0.72        # m: ... within this horizontal distance of the base ...
PLACE_REACH_MAX_Y = 0.32      # m: ... and this far to either side ...
PLACE_REACH_MAX_ANGLE = 0.75  # rad: ... and within this angle of straight ahead
PLACE_STANCE_R = (0.55, 0.65, 0.75)   # m: fallback stance ring around the receptacle when nav_goal is blocked
PLACE_STANCE_YAW_STEP = math.radians(15)
PLACE_IN_RECEP_SHARE = 0.52   # share of receptacle horizontal_radius (RoboCasa's check_obj_in_receptacle uses 0.70)
PLACE_SPOT_STEP = 0.02        # m: candidate grid step on the receptacle's top
PLACE_CLEAR_TARGET = 0.025    # m: desired horizontal clearance from objects already on the receptacle
PLACE_STEPS = 200             # steps the scripted place adds to the expert cap
DOOR_SAMPLE_EVERY = 25        # frames between logged (wanted, actual) door joint values on a door step
# Scripted door opening (transfer, Gate R): every door the open predicate checks, grasped on its bar.
DOOR_OPEN_PREDICATES = ("fridge_open", "cabinet_open")
DOOR_OPEN_DONE = 0.90         # RoboCasa's is_open: every checked joint at >= 0.90 of its range
DOOR_OPEN_GOAL = 0.97         # the pull aims here
DOOR_CYCLES = 5               # stance, grasp, pull, release; repeated while the door is short of DONE
DOOR_PASSES = 2               # passes over the checked doors: a second pass reopens a door that swung back
DOOR_PRE = 0.10               # m: the hand comes in from this far in front of the handle bar
DOOR_BAR_MARGIN = 0.03        # m: the grasp stays this far inside a bar's ends
DOOR_PULL_STEP = 0.04         # rad (hinge) between pull waypoints; DOOR_PULL_STEP_SLIDE m for a slide
DOOR_PULL_STEP_SLIDE = 0.01
DOOR_PULL_ROT_STEP = 0.006    # rad per control step the hand turns while pulling (about 0.12 rad/s at 20 Hz) ...
DOOR_PULL_POS_STEP = 0.004    # ... and m it moves: slow enough that the hinge's damping does not pull the bar out
DOOR_SLIP = 0.25              # rad (hinge) the door may trail the pull before it counts as slipped ...
DOOR_SLIP_SLIDE = 0.05        # ... m for a slide
DOOR_GRIP_TRACE = 10          # pull steps of each cycle whose grip is logged (and the last before a slip)
DOOR_TORSO_STEPS = 200        # most steps the torso takes to bring the base to the source's height below the handle
DOOR_TORSO_STALL = 10         # ... it stops early after this many steps without 2 mm of progress
DOOR_REACH_MIN = 0.25         # m: the pull stops when the hand would come this close to the robot base ...
DOOR_REACH_MAX = 0.85         # ... or this far from it (horizontal distance)
DOOR_RETREAT = 0.10           # m: after a pull, the open hand backs off the handle along the door's normal
DOOR_CYCLE_STEPS = 900        # steps each door cycle adds to the expert cap
DOOR_EDGE_MIN = 0.35          # rad: a door opened at least this far is passed around its free edge ...
DOOR_EDGE_CLEAR = 0.12        # ... this far beyond the edge (m) ...
DOOR_EDGE_SIDE = 0.12         # ... and this far off the door's face on either side (m)
DOOR_WIDTH_FALLBACK = 0.10    # m past the handle taken as the door's free edge when its width is unknown
DOOR_EDGE_STEPS = 300         # steps a pass around a door's edge adds to the expert cap
DOOR_STANCE_X = (0.35, 1.10)  # m: planned stances lie this far in front of the closed handle ...
DOOR_STANCE_Y = 0.60          # ... up to this far to either side of it ...
DOOR_STANCE_GRID = 0.05       # ... on this grid ...
DOOR_STANCE_YAWS = (-0.5, 0.0, 0.5)   # ... turned this much (rad) from facing the fixture
DOOR_STANCE_MARGIN = 0.05     # m: a planned stance keeps the pull this far inside its reach limits
DOOR_BASE_CLEAR = 0.40        # m: the door's leaf keeps this far from the base centre as it swings
DOOR_STANCE_GAIN = 0.10       # rad: a planned stance replaces the source's only if its pull gets this much farther
SELF_REPLAY_DEMOS, SELF_REPLAY_MIN = 20, 0.9
TRANSFER_RESETS, TRANSFER_MIN = 20, 0.7
TRANSFER_BASE_SEED = 710007   # fresh pretrain-split seeds 710007-710026; Phase A/B and Step 0 do not use them
CONVENTION_TOL = 1e-3         # self-replay: observation vs LeRobot state at the segment start
PROBE_AMPLITUDES = (0.25, 0.5)
PROBE_STEPS = 6
PROBE_MIN_R2, PROBE_MAX_COND = 0.9, 20.0
ARM_MOVES_BASE_TOL = 1e-3     # m per step: arm-mode commands must not move the base
ARM_HOLD_TOL = 5e-3           # m: hand after a base run and SETTLE_STEPS of zero motion vs the zero-motion run
DRIFT_STEPS = NAVIGATE_MAX_STEPS  # the longest stretch with no arm command
DRIFT_TOL = TRACK_TOL            # m: hand drift in the base frame over DRIFT_STEPS with no command

GRIPPER_OPEN, GRIPPER_CLOSE = 0.0, 1.0       # the gym wrapper closes at >= 0.5
ARM_MODE, BASE_MODE = 0.0, 1.0               # ... and switches to base motion at >= 0.5
NAVIGATE, PICK, PLACE, EXECUTE = "navigate", "pick", "place", "execute"
BASE_REF = ("base", None)

# Stage -> what the executor moves and relative to what. Object keys are the task's object
# config names (the same in every kitchen); fixtures are kitchen env attributes. The correct
# and the wrong cutting tool depend on the food, so they are resolved from the scene.
STAGE_SPECS = {
    ("ArrangeBreadBasket", "cabinet_open"): {"kind": "fixture", "fixture": "cab"},
    ("ArrangeBreadBasket", "bread_in_basket"): {"kind": "pick_place", "object": "bread", "reference": ("object", "basket")},
    ("ArrangeBreadBasket", "basket_on_dining_counter"): {"kind": "pick_place", "object": "basket",
                                                         "reference": ("fixture", "dining_table")},
    ("ArrangeTea", "kettle_on_tray"): {"kind": "pick_place", "object": "obj2", "reference": ("object", "container")},
    ("ArrangeTea", "mug_on_tray"): {"kind": "pick_place", "object": "obj", "reference": ("object", "container")},
    ("ArrangeTea", "cabinet_closed"): {"kind": "fixture", "fixture": "cab"},
    ("BreadSelection", "croissant_on_cutting_board"): {"kind": "pick_place", "object": "croissant",
                                                       "reference": ("object", "cutting_board")},
    ("BreadSelection", "jam_on_cutting_board"): {"kind": "pick_place", "object": "jam",
                                                 "reference": ("object", "cutting_board")},
    ("CuttingToolSelection", "drawer_open"): {"kind": "fixture", "fixture": "drawer"},
    ("CuttingToolSelection", "correct_tool_on_cutting_board"): {"kind": "pick_place", "object": "@correct_tool",
                                                                "reference": ("object", "food_container")},
    ("CuttingToolSelection", "wrong_tool_not_on_cutting_board"): {"kind": "set_aside", "object": "@wrong_tool",
                                                                  "reference": ("object", "food_container")},
    ("GarnishPancake", "fridge_open"): {"kind": "fixture", "fixture": "fridge"},
    ("GarnishPancake", "pancake_on_plate"): {"kind": "pick_place", "object": "pancake",
                                             "reference": ("object", "pancake_container")},
    ("GarnishPancake", "plate_on_table"): {"kind": "pick_place", "object": "pancake_container",
                                           "reference": ("fixture", "dining_counter")},
    ("GarnishPancake", "strawberry_on_pancake"): {"kind": "pick_place", "object": "strawberry",
                                                  "reference": ("object", "pancake")},
}
# Stages no one performs: CuttingToolSelection is ManipulateDrawer(behavior="close"), whose reset opens
# the drawer to 27-30% of its travel; ``drawer_open`` (RoboCasa's is_open, 90%) is false in every reset
# and every demo, and the demos start by picking the tool from the open drawer. The ladder runs
# exclude it the same way (``exclude_predicates``); R2 skips it in transfer and self-replay.
EXCLUDED_STAGES = {("CuttingToolSelection", "drawer_open")}
CUTTING_TOOLS = ("knife", "peeler")
WRONG_TOOL_STAGE = ("CuttingToolSelection", "wrong_tool_not_on_cutting_board")
CORRECT_TOOL_STAGE = ("CuttingToolSelection", "correct_tool_on_cutting_board")


# ---- pose math ----------------------------------------------------------------------------------

def quat_xyzw_to_mat(q):
    x, y, z, w = np.asarray(q, dtype=float).reshape(4) / max(np.linalg.norm(q), 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_wxyz_to_mat(q):
    w, x, y, z = np.asarray(q, dtype=float).reshape(4)
    return quat_xyzw_to_mat([x, y, z, w])


def pose(position, rotation):
    out = np.eye(4)
    out[:3, :3] = np.asarray(rotation, dtype=float)
    out[:3, 3] = np.asarray(position, dtype=float).reshape(3)
    return out


def inverse(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def wrap(angle):
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def yaw_of(R):
    R = np.asarray(R)
    return float(math.atan2(R[1, 0], R[0, 0]))


def rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_frame(T):
    """The pose's position with only its heading: reference frames ignore tilt."""
    return pose(T[:3, 3], rot_z(yaw_of(T[:3, :3])))


def rotvec(R):
    R = np.asarray(R, dtype=float)
    cos = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    angle = math.acos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:  # near pi, (R + I) / 2 = k k^T: the axis is its largest column
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        axis = B[:, i] / math.sqrt(max(B[i, i], 1e-12))
        return axis / np.linalg.norm(axis) * angle
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(angle))
    return axis * angle


def rot_from_vec(v):
    v = np.asarray(v, dtype=float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def pose_error(current, target):
    """(position error in m, rotation error in rad) between two world poses."""
    return (float(np.linalg.norm(target[:3, 3] - current[:3, 3])),
            float(np.linalg.norm(rotvec(target[:3, :3] @ current[:3, :3].T))))


def interpolate(start, end, pos_step=APPROACH_POS_STEP, rot_step=APPROACH_ROT_STEP):
    """Poses from ``start`` (excluded) to ``end`` (included) within the per-step limits."""
    dist, angle = pose_error(start, end)
    n = max(1, int(math.ceil(max(dist / pos_step, angle / rot_step))))
    delta = rotvec(end[:3, :3] @ start[:3, :3].T)
    out = []
    for i in range(1, n + 1):
        s = i / n
        out.append(pose(start[:3, 3] + s * (end[:3, 3] - start[:3, 3]), rot_from_vec(s * delta) @ start[:3, :3]))
    return out


# ---- control (gains from probe-controls) --------------------------------------------------------

@dataclass
class Gains:
    """Motion per step per unit action: arm in the robot-base frame, base in the mobile-base frame.

    ``torso`` is the robot-base height change per unit torso action (action dim 10) in ``torso_mode``
    (``ARM_MODE`` or ``BASE_MODE``); 0 when the probe found none, and the torso is then left alone.
    """

    arm_pos: np.ndarray
    arm_rot: np.ndarray
    base: np.ndarray
    torso: float = 0.0
    torso_mode: float = ARM_MODE

    @classmethod
    def from_json(cls, data):
        mats = (np.asarray(data[k], dtype=float).reshape(3, 3) for k in ("arm_pos", "arm_rot", "base"))
        return cls(*mats, torso=float(data.get("torso", 0.0)), torso_mode=float(data.get("torso_mode", ARM_MODE)))

    def to_json(self):
        return {"arm_pos": self.arm_pos.tolist(), "arm_rot": self.arm_rot.tolist(), "base": self.base.tolist(),
                "torso": float(self.torso), "torso_mode": float(self.torso_mode)}

    def torso_command(self, dz, mode):
        """Torso action toward a base-height error ``dz`` in the given control mode (0 if unusable)."""
        if abs(self.torso) < TORSO_MIN_GAIN or mode != self.torso_mode or abs(dz) <= TORSO_TOL:
            return 0.0
        return float(np.clip(dz / self.torso, -1, 1))


def action_vector(*, arm_pos=None, arm_rot=None, gripper=GRIPPER_OPEN, base=None, mode=ARM_MODE):
    out = np.zeros(12)
    out[0:3] = 0 if arm_pos is None else arm_pos
    out[3:6] = 0 if arm_rot is None else arm_rot
    out[6] = gripper
    out[7:10] = 0 if base is None else base
    out[11] = mode
    return out


def arm_feedback(base_T, eef_T, target_T, gains):
    """Unclipped arm action (position, rotation) that would remove the pose error in one step."""
    Rb = base_T[:3, :3]
    dp = Rb.T @ (target_T[:3, 3] - eef_T[:3, 3])
    drot = rotvec((Rb.T @ target_T[:3, :3]) @ (Rb.T @ eef_T[:3, :3]).T)
    return np.linalg.solve(gains.arm_pos, dp), np.linalg.solve(gains.arm_rot, drot)


def feedforward_arm(demo_action, src_base_R, here_base_R, transform_R, gains):
    """The demo's arm action carried to here: its motion moved through ``transform`` into this base frame.

    The demo's (position, rotation) action gives a motion in the demo's base frame through ``gains``;
    the executor replays that motion rotated by the source-to-here transform, in its own base frame.
    In self-replay the rotation is the identity and the demo action comes back unchanged.
    """
    M = here_base_R.T @ transform_R @ src_base_R
    a = np.asarray(demo_action, dtype=float)
    a_pos = np.linalg.solve(gains.arm_pos, M @ (gains.arm_pos @ a[0:3]))
    a_rot = np.linalg.solve(gains.arm_rot, M @ (gains.arm_rot @ a[3:6]))
    return a_pos, a_rot


def arm_command(base_T, eef_T, target_T, gains, gripper):
    """Arm action that moves the end effector toward ``target_T`` (all world poses)."""
    Rb = base_T[:3, :3]
    dp = Rb.T @ (target_T[:3, 3] - eef_T[:3, 3])
    drot = rotvec((Rb.T @ target_T[:3, :3]) @ (Rb.T @ eef_T[:3, :3]).T)
    a_pos = np.clip(np.linalg.solve(gains.arm_pos, dp), -1, 1)
    a_rot = np.clip(np.linalg.solve(gains.arm_rot, drot), -1, 1)
    return action_vector(arm_pos=a_pos, arm_rot=a_rot, gripper=gripper, mode=ARM_MODE)


def base_command(mobile, goal, gains, gripper=GRIPPER_OPEN, torso=0.0, frame_yaw=0.0):
    """Base action toward ``goal`` = (x, y, yaw) from ``mobile`` = (x, y, yaw), holonomic P-control.

    ``frame_yaw``: the base's heading change since the controller's reference (the episode reset).
    RoboCasa's base controller takes planar commands in that reference heading, not the current one
    (control probe, 27 November 2026), so the wanted motion is rotated into it before ``gains``.
    """
    x, y, yaw = mobile
    d_world = np.array([goal[0] - x, goal[1] - y])
    d_body = rot_z(-yaw)[:2, :2] @ d_world
    norm = float(np.linalg.norm(d_body))
    if norm > NAV_STEP_POS:
        d_body = d_body * (NAV_STEP_POS / norm)
    d_cmd = rot_z(frame_yaw)[:2, :2] @ d_body
    d_yaw = float(np.clip(wrap(goal[2] - yaw), -NAV_STEP_YAW, NAV_STEP_YAW))
    a = np.clip(np.linalg.solve(gains.base, np.array([d_cmd[0], d_cmd[1], d_yaw])), -1, 1)
    out = action_vector(gripper=gripper, base=a, mode=BASE_MODE)
    out[10] = torso
    return out


def navigation_done(mobile, goal, pos_tol=NAV_POS_TOL, cos_tol=NAV_COS_TOL):
    return bool(math.hypot(goal[0] - mobile[0], goal[1] - mobile[1]) <= pos_tol
                and math.cos(goal[2] - mobile[2]) >= cos_tol)


def estimate_gains(samples):
    """Least-squares 3x3 map from unit actions to measured per-step motion: samples = [(a, d)]."""
    A = np.array([s[0] for s in samples], dtype=float)
    D = np.array([s[1] for s in samples], dtype=float)
    M, *_ = np.linalg.lstsq(A, D, rcond=None)
    pred = A @ M
    ss_res = float(((D - pred) ** 2).sum())
    ss_tot = float(((D - D.mean(0)) ** 2).sum()) or 1e-12
    return M.T, 1.0 - ss_res / ss_tot


# ---- sources (demo segments) --------------------------------------------------------------------

@dataclass
class SourceStep:
    name: str
    kind: str
    start: int   # demo frames, end exclusive
    end: int
    lang: str = ""


@dataclass
class Source:
    """One demo segment that completes ``predicate``: per-frame world poses from ``start`` to ``end``."""

    task_name: str
    episode: int
    predicate: str
    target: str | None
    start: int
    end: int
    steps: list
    eef: np.ndarray            # (N, 4, 4) world
    base: np.ndarray           # (N, 4, 4) world, robot base
    gripper: np.ndarray        # (N,)
    objects: dict = field(default_factory=dict)   # name -> (N, 4, 4) world
    mode: np.ndarray | None = None                # (N,) the demo's control mode (>= 0.5: base motion)
    actions: np.ndarray | None = None             # (N, 12) the demo's own actions (self-replay control)
    first_true: int | None = None                 # demo frame from which the predicate holds
    segment_end: int | None = None                # R1's segment end; ``end`` runs on to the predicate's settle
    door: dict | None = None                      # fixture stages: the door it opened (``door_reference``)

    def base_mode(self, frame):
        return self.mode is not None and float(self.mode[self.at(frame)]) >= 0.5

    def at(self, frame):
        i = int(frame) - self.start
        if not 0 <= i < len(self.gripper):
            raise IndexError(f"frame {frame} outside source {self.task_name}:{self.episode} [{self.start}, {self.end})")
        return i

    @property
    def key(self):
        return (self.task_name, int(self.episode), self.predicate)


def step_kind(segment):
    if segment["name"] == es.NAVIGATE or segment["stage"] == NAVIGATE:
        return NAVIGATE
    if segment["stage"] in (PICK, PLACE):
        return segment["stage"]
    return EXECUTE


def source_steps(row, event_segment):
    lo, hi = int(event_segment["start"]), int(event_segment["end"])
    return [SourceStep(s["name"], step_kind(s), int(s["start"]), int(s["end"]), s.get("lang", ""))
            for s in row["segments"] if s["start"] >= lo and s["end"] <= hi]


def world_poses(named, frames):
    """Robot-base and end-effector world poses from the observation state (LeRobot convention, xyzw)."""
    base = np.stack([pose(named["base_position"][t], quat_xyzw_to_mat(named["base_rotation"][t])) for t in frames])
    rel = np.stack([pose(named["end_effector_position_relative"][t],
                         quat_xyzw_to_mat(named["end_effector_rotation_relative"][t])) for t in frames])
    return base, base @ rel


def build_source(row, predicate, *, named, actions, object_names, object_pos, object_quat):
    """A ``Source`` from an index row, its LeRobot states/actions and the index's object poses (wxyz).

    The source runs past R1's segment end when the demo's predicate settles later (R1 matches a
    predicate turning true up to ``BOUNDARY_TOLERANCE`` frames after a boundary to the earlier
    segment): to ``first_true + STABLE_FRAMES``, the frames the demo needed to complete the stage.
    """
    event = row["stage_events"][predicate]
    seg = event["segment"]
    target, _ = es.target_object(seg, row.get("object_lang"))
    seg_end, first_true = int(seg["end"]), event.get("first_true")
    end = seg_end if first_true is None else max(seg_end, min(len(actions), int(first_true) + es.STABLE_FRAMES))
    frames = np.arange(int(seg["start"]), end)
    steps = source_steps(row, seg)
    if steps and end > seg_end:
        steps[-1] = SourceStep(steps[-1].name, steps[-1].kind, steps[-1].start, end, steps[-1].lang)
    base, eef = world_poses(named, frames)
    objects = {str(name): np.stack([pose(object_pos[t, j], quat_wxyz_to_mat(object_quat[t, j])) for t in frames])
               for j, name in enumerate(object_names)}
    return Source(task_name=row["task_name"], episode=int(row["episode"]), predicate=predicate, target=target,
                  start=int(seg["start"]), end=end, steps=steps, eef=eef, base=base, segment_end=seg_end,
                  gripper=np.asarray(actions[frames, 6], dtype=float), objects=objects,
                  mode=np.asarray(actions[frames, 11], dtype=float), actions=np.asarray(actions[frames], dtype=float),
                  first_true=event.get("first_true"))


def true_at_start_share(rows, task_name, predicate):
    """Share of the task's clean index rows whose first frame already has ``predicate``; None if none."""
    clean = [r for r in rows if r["task_name"] == task_name and r["clean"]]
    if not clean:
        return None
    hits = sum(bool(((r.get("stage_events") or {}).get(predicate) or {}).get("true_at_start")) for r in clean)
    return round(hits / len(clean), 4)


def usable_rows(rows, task_name, predicate):
    """Clean index rows whose demo completes ``predicate`` with a segment and matching frame counts."""
    out = []
    for row in rows:
        if row["task_name"] != task_name or not row["clean"] or row.get("rows_match") is False:
            continue
        event = (row.get("stage_events") or {}).get(predicate)
        if event and event.get("segment"):
            out.append(row)
    return sorted(out, key=lambda r: int(r["episode"]))


class SourceLibrary:
    """Lazily built ``Source`` objects from the R1 index and the LeRobot demos (simulator-free)."""

    def __init__(self, index_dir, lerobots, *, reader=None):
        self.index_dir = Path(index_dir)
        self.rows, _ = es.load_index(index_dir)
        self.lerobots = {k: Path(v) for k, v in lerobots.items()}
        self._reader = reader
        self._cache = {}
        self._episodes = {}
        self.doors = {}    # source key -> the door it opened (``measure_source_doors``)

    def _episode(self, task, episode):
        key = (task, int(episode))
        if key not in self._episodes:
            if self._reader is not None:
                named, actions = self._reader(task, episode)
            else:
                from robocasa.recovery.xr1_samples import read_lerobot_arrays

                named, actions = read_lerobot_arrays(self.lerobots[task], episode)
            path = self.index_dir / es.EPISODES_DIR / task / f"episode_{int(episode):06d}.npz"
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: data[k] for k in ("object_names", "object_pos", "object_quat")}
            if len(actions) != arrays["object_pos"].shape[0]:
                raise ValueError(f"{task} episode {episode}: {len(actions)} LeRobot rows, "
                                 f"{arrays['object_pos'].shape[0]} replayed frames")
            self._episodes[key] = (named, actions, arrays)
        return self._episodes[key]

    def sources(self, task_name, predicate, target=None):
        out = []
        for row in usable_rows(self.rows, task_name, predicate):
            seg = row["stage_events"][predicate]["segment"]
            if target is not None and es.target_object(seg, row.get("object_lang"))[0] != target:
                continue
            key = (task_name, int(row["episode"]), predicate)
            if key not in self._cache:
                named, actions, arrays = self._episode(task_name, row["episode"])
                self._cache[key] = build_source(row, predicate, named=named, actions=actions,
                                                object_names=[str(n) for n in arrays["object_names"]],
                                                object_pos=arrays["object_pos"], object_quat=arrays["object_quat"])
            self._cache[key].door = self.doors.get(key, self._cache[key].door)
            out.append(self._cache[key])
        return out

    def named_state(self, task_name, episode, frame):
        named, _, _ = self._episode(task_name, episode)
        return {k: np.asarray(v[int(frame)]) for k, v in named.items()}


# ---- R2a: what to run at a state (simulator-free) -----------------------------------------------

def stage_spec(task_name, predicate):
    if ladder.is_release_predicate(predicate):
        return {"kind": "release"}
    spec = STAGE_SPECS.get((task_name, predicate))
    if spec is None:
        raise KeyError(f"no R2 stage spec for {task_name}:{predicate}")
    return spec


def resolve_object(key, facts):
    if key == "@correct_tool":
        return facts["correct_tool"]
    if key == "@wrong_tool":
        return next(t for t in CUTTING_TOOLS if t != facts["correct_tool"])
    return key


def step_reference(kind, spec, target):
    """Frame a step's poses are replayed in: the target for a pick, the receptacle for a place, the
    door for a fixture stage, else the base."""
    if spec.get("kind") == "fixture":
        return ("door", spec["fixture"])
    if kind == PICK and target is not None:
        return ("object", target)
    if kind == PLACE and spec.get("reference", (None,))[0] == "object":
        return tuple(spec["reference"])
    return BASE_REF


def navigation_reference(kind, spec, target):
    """What a navigate phase drives to: the fixture holding the step's object, or the stage's fixture."""
    if spec["kind"] == "fixture":
        return ("fixture", spec["fixture"])
    if kind == PICK:
        return ("object", target)
    return tuple(spec["reference"])


def relative_pose(base_T, obj_T):
    """Object pose in the robot-base frame as (position, yaw)."""
    rel = inverse(base_T) @ obj_T
    return rel[:3, 3], yaw_of(rel[:3, :3])


def rank_distance(src_rel, alarm_rel, yaw_weight=RANK_YAW_WEIGHT):
    (p1, y1), (p2, y2) = src_rel, alarm_rel
    return float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)) + yaw_weight * abs(wrap(y1 - y2)))


# ---- base alignment and door frames (simulator-free) --------------------------------------------

def align_goal(transform, source_base, base, mobile):
    """Mobile pose (x, y, yaw) that puts the robot base at ``transform @ source_base``.

    The robot base rides on the mobile base at a fixed planar offset, read from the current
    ``base`` and ``mobile`` poses; height and tilt are left to the torso and the arm.
    """
    M = pose([mobile[0], mobile[1], 0.0], rot_z(mobile[2]))
    goal = yaw_frame(transform @ source_base) @ inverse(yaw_frame(base)) @ M
    return float(goal[0, 3]), float(goal[1, 3]), yaw_of(goal[:3, :3])


def axis_rotation(axis, angle):
    """Rotation by ``angle`` about the unit vector ``axis`` (Rodrigues)."""
    u = np.asarray(axis, dtype=float)
    u = u / max(np.linalg.norm(u), 1e-12)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def door_reference(role, jtype, handle, anchor, axis, q, joint_range=(0.0, 1.0)):
    """A door's (or drawer's) replay frame, at its closed configuration (joint at 0).

    The frame sits on the handle with x along the handle's horizontal opening direction, which
    points out of the fixture's front whichever side the hinge is on. ``side`` is the hinge's
    side seen in that frame (+1 / -1; 0 for drawers and doors that do not swing sideways).
    """
    handle, anchor = np.asarray(handle, dtype=float), np.asarray(anchor, dtype=float)
    u = np.asarray(axis, dtype=float)
    u = u / max(np.linalg.norm(u), 1e-12)
    lo, hi = (float(v) for v in joint_range)
    open_sign = 1.0 if abs(hi) >= abs(lo) else -1.0
    if jtype == "hinge":
        closed = anchor + axis_rotation(u, -float(q)) @ (handle - anchor)
        out = open_sign * np.cross(u, closed - anchor)
    else:
        closed = handle - float(q) * u
        out = open_sign * u
    out = np.array([out[0], out[1], 0.0])
    yaw = math.atan2(out[1], out[0]) if np.linalg.norm(out) > 1e-9 else 0.0
    frame = pose(closed, rot_z(yaw))
    local = rot_z(yaw).T @ (anchor - closed)
    swings = jtype == "hinge" and abs(u[2]) > 0.7
    return {"role": str(role), "type": str(jtype), "frame": frame, "q": float(q), "open_sign": open_sign,
            "range": [lo, hi], "side": int(np.sign(local[1])) if swings else 0,
            "radius": float(np.hypot(*(closed - anchor)[:2])) if jtype == "hinge" else 0.0,
            "height": float(closed[2]), "anchor": [float(v) for v in anchor], "axis": [float(v) for v in u]}


def door_motion(door, q):
    """The door body's rigid motion from closed (joint at 0) to joint value ``q``."""
    u = np.asarray(door["axis"], dtype=float)
    if door["type"] == "hinge":
        R = axis_rotation(u, float(q))
        a = np.asarray(door["anchor"], dtype=float)
        return pose(a - R @ a, R)
    return pose(float(q) * u, np.eye(3))


def door_handle_frame(door, q):
    """The replay frame (``door_reference``) carried with the door to joint value ``q``."""
    return door_motion(door, q) @ np.asarray(door["frame"], dtype=float)


def door_track_transforms(src_door, here_door, q_src, q_here):
    """Per-frame source-to-here transforms that keep the hand on this door's handle.

    ``q_src`` is the source door's joint at each frame of the step; this door starts at ``q_here``
    and moves by the source's increments (signed by each door's opening direction, clipped to its
    range). A hand pose fixed to the source's handle maps to the same pose on this handle, so the
    replayed arc follows this door's radius, not the source's.
    """
    q_src = np.asarray(q_src, dtype=float)
    sign = float(here_door["open_sign"]) / float(src_door["open_sign"])
    lo, hi = sorted(float(v) for v in here_door["range"])
    q_here_track = np.clip(float(q_here) + sign * (q_src - q_src[0]), lo, hi)
    return ([door_handle_frame(here_door, qh) @ inverse(door_handle_frame(src_door, qs))
             for qs, qh in zip(q_src, q_here_track)], q_here_track)


def door_open_fraction(door, q):
    """How open a joint value is, as RoboCasa's is_open reads it: 0 closed, 1 at the open end."""
    lo, hi = (float(v) for v in door["range"])
    span = max(hi - lo, 1e-9)
    return (float(q) - lo) / span if float(door["open_sign"]) > 0 else (hi - float(q)) / span


def door_goal_q(door, fraction):
    """The joint value at which ``door_open_fraction`` equals ``fraction``."""
    lo, hi = (float(v) for v in door["range"])
    return lo + fraction * (hi - lo) if float(door["open_sign"]) > 0 else hi - fraction * (hi - lo)


def door_bar(door, q):
    """The door's handle bar at joint value ``q``: (centre, unit long axis, half length).

    ``door["bar"]`` is stored at the closed configuration; without one, the handle point with a
    vertical axis of no length.
    """
    bar = door.get("bar") or {"centre": np.asarray(door["frame"])[:3, 3], "axis": [0.0, 0.0, 1.0],
                               "half_length": 0.0}
    M = door_motion(door, q)
    centre = M[:3, :3] @ np.asarray(bar["centre"], dtype=float) + M[:3, 3]
    axis = M[:3, :3] @ np.asarray(bar["axis"], dtype=float)
    return centre, axis / max(np.linalg.norm(axis), 1e-12), float(bar["half_length"])


def handle_grasp(door, q, approach, closing, pads, hand_R, height):
    """End-effector pose that closes the pads around the door's handle bar at joint value ``q``.

    The hand comes straight in against the door's outward normal; the fingers close across the
    bar. On a bar that is mostly vertical the pads go to the bar point nearest ``height`` (inside
    the bar's ends by ``DOOR_BAR_MARGIN``), else to the bar's centre. Of the two finger
    orientations the one nearer ``hand_R`` is kept.
    """
    centre, b, half = door_bar(door, q)
    out = door_handle_frame(door, q)[:3, 0]
    a = -out / max(np.linalg.norm(out), 1e-12)
    t = 0.0
    if abs(b[2]) > 0.7:
        reach = max(half - DOOR_BAR_MARGIN, 0.0)
        t = float(np.clip((float(height) - centre[2]) / b[2], -reach, reach))
    point = centre + t * b
    c = np.cross(b, a)
    if np.linalg.norm(c) < 0.3:   # a knob or a bar pointing at the robot: close sideways
        c = np.cross([0.0, 0.0, 1.0], a)
    c = c / np.linalg.norm(c)
    ea = np.asarray(approach, dtype=float)
    ea = ea / np.linalg.norm(ea)
    ec = np.asarray(closing, dtype=float)
    ec = ec - (ec @ ea) * ea
    ec = ec / np.linalg.norm(ec)
    E = np.column_stack([ea, ec, np.cross(ea, ec)])
    options = []
    for sgn in (1.0, -1.0):
        R = np.column_stack([a, sgn * c, np.cross(a, sgn * c)]) @ E.T
        options.append((float(np.linalg.norm(rotvec(R @ np.asarray(hand_R).T))), R))
    R = min(options, key=lambda x: x[0])[1]
    return pose(point - R @ np.asarray(pads, dtype=float), R)


def pad_bar_offset(door, q, eef, pads):
    """Where the pad midpoint of the hand at ``eef`` sits from the handle bar of the door at ``q``:
    [depth, lateral, along] (m). depth is out of the door from the bar's axis (negative: deeper
    than the axis, toward the door), lateral across the bar and the door's normal, along the bar
    from its centre."""
    centre, b, _ = door_bar(door, q)
    out = door_handle_frame(door, q)[:3, 0]
    out = out - (out @ b) * b
    out = out / max(np.linalg.norm(out), 1e-12)
    d = np.asarray(eef)[:3, :3] @ np.asarray(pads, dtype=float) + np.asarray(eef)[:3, 3] - centre
    return [round(float(d @ out), 4), round(float(d @ np.cross(b, out)), 4), round(float(d @ b), 4)]


def door_edge_route(door, q, hand):
    """Around the free edge of a hinged door opened to ``q``, at the hand's height: (outer, inner)
    points ``DOOR_EDGE_CLEAR`` beyond the door's width, ``DOOR_EDGE_SIDE`` in front of its face
    (the handle's side) and behind it, and the hand's side of the door: +1 in front, -1 behind,
    0 beyond the edge. None for a slide, a door not swinging sideways, or one opened less than
    ``DOOR_EDGE_MIN``.

    A hand going from a door's handle to anywhere behind it (another door, or the inside of
    the fixture) goes outer then inner, not straight through the door, which would push it shut.
    """
    u = np.asarray(door["axis"], dtype=float)
    if door["type"] != "hinge" or abs(u[2]) < 0.7:
        return None
    if abs(float(q) - door_goal_q(door, 0.0)) < DOOR_EDGE_MIN:
        return None
    a = np.asarray(door["anchor"], dtype=float)
    hand = np.asarray(hand, dtype=float)
    frame = door_handle_frame(door, q)
    n = frame[:3, 0] / max(np.linalg.norm(frame[:3, 0]), 1e-12)
    r = frame[:3, 3] - a
    r = r - (r @ u) * u
    r = r / max(np.linalg.norm(r), 1e-12)
    width = float(door.get("width") or door["radius"] + DOOR_WIDTH_FALLBACK)
    foot = a + ((hand - a) @ u) * u
    edge = foot + (width + DOOR_EDGE_CLEAR) * r
    rel = hand - foot
    side = 0 if rel @ r > width else (1 if rel @ n >= 0 else -1)
    return edge + DOOR_EDGE_SIDE * n, edge - DOOR_EDGE_SIDE * n, side


def door_arc_reach(door, q0, q_goal, hand, base, margin=0.0):
    """How far (rad, or m for a slide) a pull from ``q0`` toward ``q_goal`` gets before the hand
    point (``hand`` at ``q0``, carried with the door) leaves the pull's reach of a robot base at
    ``base``, shrunk by ``margin``, or the door's leaf comes within ``DOOR_BASE_CLEAR`` of the base."""
    step = DOOR_PULL_STEP if door["type"] == "hinge" else DOOR_PULL_STEP_SLIDE
    n = max(1, int(math.ceil(abs(float(q_goal) - float(q0)) / step)))
    local = inverse(door_motion(door, q0)) @ np.append(np.asarray(hand, dtype=float), 1.0)
    B = inverse(base)
    a = np.asarray(door["anchor"], dtype=float)
    width = float(door.get("width") or door["radius"] + DOOR_WIDTH_FALLBACK)
    centre = np.asarray(base, dtype=float)[:2, 3]
    got = 0.0
    for q in np.linspace(q0, q_goal, n + 1)[1:]:
        rel = B @ (door_motion(door, q) @ local)
        if rel[0] < DOOR_REACH_MIN + margin or math.hypot(rel[0], rel[1]) > DOOR_REACH_MAX - margin:
            break
        if door["type"] == "hinge":
            tip = door_handle_frame(door, q)[:2, 3] - a[:2]
            tip = a[:2] + tip / max(np.linalg.norm(tip), 1e-12) * width
            d = tip - a[:2]
            t = float(np.clip((centre - a[:2]) @ d / max(d @ d, 1e-12), 0.0, 1.0))
            if np.linalg.norm(a[:2] + t * d - centre) < DOOR_BASE_CLEAR:
                break
        got = abs(float(q) - float(q0))
    return got


def door_pull_stance(door, q0, q_goal, hand, source_stance):
    """The robot-base pose to pull from: the source's stance (``door_stance``) when its pull
    reaches the goal; else, of base poses on a grid in front of the closed handle facing the
    fixture, the one whose pull gets farthest (nearest the source's stance on ties), if it gets
    ``DOOR_STANCE_GAIN`` farther than the source's. Returns (pose, log)."""
    full = abs(float(q_goal) - float(q0))
    src = door_arc_reach(door, q0, q_goal, hand, source_stance, DOOR_STANCE_MARGIN)
    log = {"source_reach": round(src, 3), "needed": round(full, 3)}
    if src >= full - 1e-9:
        return source_stance, {**log, "planned": False}
    front = yaw_frame(door_handle_frame(door, door_goal_q(door, 0.0)))
    here = np.asarray(source_stance, dtype=float)[:2, 3]
    best = None
    xs = np.arange(DOOR_STANCE_X[0], DOOR_STANCE_X[1] + 1e-9, DOOR_STANCE_GRID)
    ys = np.arange(-DOOR_STANCE_Y, DOOR_STANCE_Y + 1e-9, DOOR_STANCE_GRID)
    for x in xs:
        for y in ys:
            for dyaw in DOOR_STANCE_YAWS:
                cand = front @ pose([float(x), float(y), 0.0], rot_z(math.pi + dyaw))
                got = door_arc_reach(door, q0, q_goal, hand, cand, DOOR_STANCE_MARGIN)
                key = (round(got, 6), -float(np.linalg.norm(cand[:2, 3] - here)))
                if best is None or key > best[0]:
                    best = (key, cand)
    if best is None or best[0][0] < src + DOOR_STANCE_GAIN:
        return source_stance, {**log, "planned": False}
    rel = inverse(front) @ best[1]
    return best[1], {**log, "planned": True, "planned_reach": round(best[0][0], 3),
                     "stance": [round(float(rel[0, 3]), 3), round(float(rel[1, 3]), 3),
                                round(yaw_of(rel[:3, :3]), 3)]}


def door_stance(door, q, relative, mirror):
    """Where the robot base stands for a door at joint value ``q``: ``relative`` (the source base in
    its handle frame: x, y, yaw) carried to this handle, mirrored across the handle's normal when
    this door is hinged on the other side."""
    x, y, yaw = (float(v) for v in relative)
    if mirror:
        y, yaw = -y, -yaw
    frame = yaw_frame(door_handle_frame(door, q))
    return frame @ pose([x, y, 0.0], rot_z(yaw))


def next_pull_q(q_wanted, q_actual, q_goal, step):
    """(next wanted joint value, last): one ``step`` toward ``q_goal`` from the wanted value, or
    from the door's actual value when the door has run ahead of the pull; ``last`` at the goal."""
    sign = 1.0 if q_goal >= q_wanted else -1.0
    ahead = q_actual if sign * (q_actual - q_wanted) > 0 else q_wanted
    q = ahead + sign * step
    if sign * (q - q_goal) >= 0:
        return float(q_goal), True
    return float(q), False


# ---- scripted grasp (simulator-free) ------------------------------------------------------------

def box_corners(T_obj, centre, half):
    """World corners of an object's bounding box (``centre``, ``half`` in the object's frame)."""
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    local = np.asarray(centre, dtype=float) + signs * np.asarray(half, dtype=float)
    return (np.asarray(T_obj)[:3, :3] @ local.T).T + np.asarray(T_obj)[:3, 3]


def grasp_plan(corners, approach, closing, pads, hand_R, *, span=GRIPPER_SPAN):
    """A top-down grasp on an object's bounding box: the pads close across its narrower horizontal side.

    ``approach``, ``closing`` and ``pads`` are the gripper's approach axis, finger-closing axis and
    pad midpoint in the end-effector frame. The pads close ``GRASP_DEPTH`` below the box's top (at
    least ``GRASP_CLEAR`` above its bottom), over the box's centre. Of the two finger orientations
    the one nearer the hand's current one is kept. Returns ``{"too_wide": width}`` when the narrower
    side exceeds ``span``, and None when the box has no horizontal axis.
    """
    corners = np.asarray(corners, dtype=float)
    centre = corners.mean(axis=0)
    top, bottom = float(corners[:, 2].max()), float(corners[:, 2].min())
    best = None
    for k in range(3):   # the box's own axes that lie mostly horizontal
        ax = corners[1 << (2 - k)] - corners[0]   # corner index bits: x, y, z (box_corners order)
        h = np.array([ax[0], ax[1], 0.0])
        if np.linalg.norm(ax) < 1e-9 or np.linalg.norm(h) < 0.5 * np.linalg.norm(ax):
            continue
        g = h / np.linalg.norm(h)
        proj = corners[:, :2] @ g[:2]
        width = float(proj.max() - proj.min())
        if best is None or width < best[0]:
            best = (width, g)
    if best is None:
        return None
    width, g = best
    if width > span:
        return {"too_wide": round(width, 4)}
    a = np.asarray(approach, dtype=float)
    a = a / np.linalg.norm(a)
    c = np.asarray(closing, dtype=float)
    c = c - (c @ a) * a
    c = c / np.linalg.norm(c)
    E = np.column_stack([a, c, np.cross(a, c)])
    down = np.array([0.0, 0.0, -1.0])
    options = []
    for s in (1.0, -1.0):
        W = np.column_stack([down, s * g, np.cross(down, s * g)])
        R = W @ E.T
        options.append((float(np.linalg.norm(rotvec(R @ np.asarray(hand_R).T))), R))
    R = min(options, key=lambda x: x[0])[1]
    z = max(bottom + GRASP_CLEAR, top - GRASP_DEPTH)
    grasp = pose(np.array([centre[0], centre[1], z]) - R @ np.asarray(pads, dtype=float), R)
    above = grasp.copy()
    above[2, 3] += GRASP_ABOVE
    return {"grasp": grasp, "above": above, "width": round(width, 4), "pad_height": round(z, 4),
            "top": round(top, 4), "bottom": round(bottom, 4),
            "axis_yaw": round(math.atan2(g[1], g[0]), 4), "centre": [round(float(v), 4) for v in centre[:2]]}


def _sample_mesh_points(verts, faces, spacing=0.012):
    """Uniformly sample vertices and triangle interiors of a mesh in its local frame."""
    verts = np.asarray(verts, dtype=float).reshape(-1, 3)
    if len(verts) == 0:
        return verts
    out = [verts]
    if faces is not None and len(faces) > 0:
        faces = np.asarray(faces, dtype=int).reshape(-1, 3)
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        e0 = np.linalg.norm(v1 - v0, axis=1)
        e1 = np.linalg.norm(v2 - v0, axis=1)
        e2 = np.linalg.norm(v2 - v1, axis=1)
        longest = np.maximum(np.maximum(e0, e1), e2)
        ns = np.clip(np.ceil(longest / max(float(spacing), 1e-4)).astype(int), 1, 12)
        for n in np.unique(ns):
            mask = ns == n
            if n == 1:
                out.append((v0[mask] + v1[mask] + v2[mask]) / 3.0)
            else:
                weights = [(i / n, j / n, (n - i - j) / n)
                           for i in range(int(n) + 1) for j in range(int(n) + 1 - i)
                           if not (i == n or j == n or i + j == 0)]
                W = np.asarray(weights, dtype=float)
                tris = np.stack([v0[mask], v1[mask], v2[mask]], axis=1)
                out.append(np.einsum("kj,mjd->mkd", W, tris).reshape(-1, 3))
    return np.concatenate(out, axis=0)


def _sample_primitive_points(gtype, size, rbound=0.0, spacing=0.012):
    """Surface points of a MuJoCo primitive geom in its local frame."""
    size = np.asarray(size, dtype=float).reshape(-1)
    sp = max(float(spacing), 1e-4)
    if gtype == bp.GEOM_BOX:
        hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
        xs = np.linspace(-hx, hx, max(2, min(25, int(math.ceil(2 * hx / sp)) + 1)))
        ys = np.linspace(-hy, hy, max(2, min(25, int(math.ceil(2 * hy / sp)) + 1)))
        zs = np.linspace(-hz, hz, max(2, min(25, int(math.ceil(2 * hz / sp)) + 1)))
        pts = []
        for s in (-1.0, 1.0):
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            pts.append(np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, s * hz)]))
            X, Z = np.meshgrid(xs, zs, indexing="ij")
            pts.append(np.column_stack([X.ravel(), np.full(X.size, s * hy), Z.ravel()]))
            Y, Z = np.meshgrid(ys, zs, indexing="ij")
            pts.append(np.column_stack([np.full(Y.size, s * hx), Y.ravel(), Z.ravel()]))
        return np.concatenate(pts, axis=0)
    if gtype in (bp.GEOM_CYLINDER, bp.GEOM_CAPSULE):
        r, hz = float(size[0]), float(size[1])
        nt = max(8, min(48, int(math.ceil(2 * math.pi * max(r, sp) / sp))))
        nz = max(2, min(25, int(math.ceil(2 * hz / sp)) + 1))
        th = np.linspace(0.0, 2 * math.pi, nt, endpoint=False)
        zs = np.linspace(-hz, hz, nz)
        T, Z = np.meshgrid(th, zs, indexing="ij")
        pts = [np.column_stack([r * np.cos(T.ravel()), r * np.sin(T.ravel()), Z.ravel()])]
        if gtype == bp.GEOM_CYLINDER:
            nr = max(2, min(15, int(math.ceil(r / sp)) + 1))
            rs = np.linspace(0.0, r, nr)
            R_, T_ = np.meshgrid(rs, th, indexing="ij")
            for s in (-1.0, 1.0):
                pts.append(np.column_stack([R_.ravel() * np.cos(T_.ravel()), R_.ravel() * np.sin(T_.ravel()),
                                            np.full(R_.size, s * hz)]))
        else:
            nphi = max(2, min(12, int(math.ceil(0.5 * math.pi * max(r, sp) / sp)) + 1))
            phis = np.linspace(0.0, 0.5 * math.pi, nphi)
            P_, T_ = np.meshgrid(phis, th, indexing="ij")
            for s in (-1.0, 1.0):
                pts.append(np.column_stack([r * np.cos(P_.ravel()) * np.cos(T_.ravel()),
                                            r * np.cos(P_.ravel()) * np.sin(T_.ravel()),
                                            s * (hz + r * np.sin(P_.ravel()))]))
        return np.concatenate(pts, axis=0)
    if gtype in (bp.GEOM_SPHERE, bp.GEOM_ELLIPSOID):
        rx, ry, rz = (float(size[0]), float(size[0]), float(size[0])) if gtype == bp.GEOM_SPHERE else (
            float(size[0]), float(size[1]), float(size[2]))
        rmax = max(rx, ry, rz, sp)
        nlat = max(5, min(25, int(math.ceil(math.pi * rmax / sp)) + 1))
        nlon = max(8, min(48, int(math.ceil(2 * math.pi * rmax / sp))))
        lat = np.linspace(-0.5 * math.pi, 0.5 * math.pi, nlat)
        lon = np.linspace(0.0, 2 * math.pi, nlon, endpoint=False)
        LA, LO = np.meshgrid(lat, lon, indexing="ij")
        return np.column_stack([rx * np.cos(LA.ravel()) * np.cos(LO.ravel()),
                                ry * np.cos(LA.ravel()) * np.sin(LO.ravel()),
                                rz * np.sin(LA.ravel())])
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    return signs * float(rbound)


def geom_grasp_plan(points, approach, closing, pads, hand_R, *, base=None, span=GEOM_GRASP_SPAN):
    """Top-down (or base-tilted on tall objects) grasp on a wide object's collision surface points.

    Scans horizontal closing directions, tangential strips, and pad heights from top down,
    splitting each strip into contiguous 1-D clusters along the closing axis (which isolates
    a kettle's top arch handle, a hollow mug's rim wall, a croissant's curved arch, a Y-peeler's
    handle, a diagonal knife's narrow cross-section, or a domed loaf's tapered upper half).
    Every candidate is checked for zero collision with the descending open fingers and palm
    against all points above pad tip height. When ``base`` is given and the object is tall
    (``top - bottom >= GEOM_GRASP_TILT_MIN_HEIGHT``, e.g. kettles), pitches the approach back
    toward ``base`` by the largest collision-free angle in ``GEOM_GRASP_TILTS`` so the wrist
    and link6 stay lower and out from under overhead wall cabinets. Returns a ``grasp_plan``-
    compatible dict or None.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) < 3:
        return None
    top, bottom = float(pts[:, 2].max()), float(pts[:, 2].min())
    com_xy = pts[:, :2].mean(axis=0)
    z_floor = bottom + GRASP_CLEAR
    z_hi = max(z_floor, top - 0.008)
    target_z = max(z_floor, top - 0.022)
    z_levels = []
    for zv in (top - 0.022, top - 0.014, top - 0.038, 0.5 * (bottom + top)):
        zc = float(np.clip(zv, z_floor, z_hi))
        if all(abs(zc - prev) >= 0.005 for prev in z_levels):
            z_levels.append(zc)
    a = np.asarray(approach, dtype=float)
    a = a / np.linalg.norm(a)
    c = np.asarray(closing, dtype=float)
    c = c - (c @ a) * a
    c = c / np.linalg.norm(c)
    E = np.column_stack([a, c, np.cross(a, c)])
    down = np.array([0.0, 0.0, -1.0])
    hand_R = np.asarray(hand_R, dtype=float)
    pz = pts[:, 2]
    best = None
    for k in range(GEOM_GRASP_ANGLES):
        theta = k * math.pi / GEOM_GRASP_ANGLES
        g = np.array([math.cos(theta), math.sin(theta), 0.0])
        n = np.array([-g[1], g[0], 0.0])
        # Precompute the two wrist orientations (s = +1, -1) for this closing angle once.
        rot_opts = []
        for s in (1.0, -1.0):
            W = np.column_stack([down, s * g, np.cross(down, s * g)])
            R = W @ E.T
            rot_opts.append((float(np.linalg.norm(rotvec(R @ hand_R.T))), R))
        rot_err, R_best = min(rot_opts, key=lambda x: x[0])
        pg = pts[:, :2] @ g[:2]
        pn = pts[:, :2] @ n[:2]
        n_com = float(com_xy @ n[:2])
        k_lo = int(math.floor((float(pn.min()) - n_com) / GEOM_GRASP_STEP_N))
        k_hi = int(math.ceil((float(pn.max()) - n_com) / GEOM_GRASP_STEP_N))
        for kn in range(k_lo, k_hi + 1):
            n0 = n_com + kn * GEOM_GRASP_STEP_N
            dn = np.abs(pn - n0)
            in_strip = dn <= GEOM_GRASP_STRIP_HALF
            if int(in_strip.sum()) < 3:
                continue
            in_finger = dn <= GEOM_GRASP_FINGER_HALF
            in_palm = dn <= GEOM_GRASP_PALM_N
            for z_level in z_levels:
                band = in_strip & (np.abs(pz - z_level) <= GEOM_GRASP_BAND_HALF)
                if int(band.sum()) < 3:
                    continue
                bg = pg[band]
                bn = pn[band]
                bz = pz[band]
                order = np.argsort(bg)
                bg, bn, bz = bg[order], bn[order], bz[order]
                splits = np.nonzero(np.diff(bg) > GEOM_GRASP_GAP)[0] + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [len(bg)]))
                for i0, i1 in zip(starts, ends):
                    if i1 - i0 < 3:
                        continue
                    cg, cn, cz = bg[i0:i1], bn[i0:i1], bz[i0:i1]
                    width = float(cg[-1] - cg[0])
                    if width < GEOM_GRASP_MIN_WIDTH or width > span:
                        continue
                    # Require solid contact on both halves of the finger pad along tangent n and
                    # reject steep wedge edges (e.g. grazing a chord off a wide solid cylinder).
                    if float(cn.min()) > n0 - 0.004 or float(cn.max()) < n0 + 0.004:
                        continue
                    neg_g, pos_g = cg[cn <= n0], cg[cn >= n0]
                    if len(neg_g) == 0 or len(pos_g) == 0:
                        continue
                    w_neg = float(neg_g[-1] - neg_g[0])
                    w_pos = float(pos_g[-1] - pos_g[0])
                    if abs(w_pos - w_neg) > 0.014:
                        continue
                    g_mid = 0.5 * float(cg[0] + cg[-1])
                    z_use = float(np.clip(0.5 * float(cz.min() + cz.max()), z_floor, z_hi))
                    if float(cz.max()) < z_use - 0.009:
                        continue
                    # Open fingers must descend cleanly on both sides of the cluster.
                    ag = pg[in_finger & (pz >= z_use - 0.012)]
                    if len(ag) > 0:
                        dg = np.abs(ag - g_mid)
                        if bool(np.any((dg >= GEOM_GRASP_OPEN_INNER) & (dg <= GEOM_GRASP_OPEN_OUTER))):
                            continue
                    # Palm box above the fingers must be clear of the rest of the object.
                    pm = in_palm & (pz >= z_use + GEOM_GRASP_PALM_Z)
                    if bool(np.any(np.abs(pg[pm] - g_mid) <= GEOM_GRASP_PALM_G)):
                        continue
                    xy = g_mid * g[:2] + n0 * n[:2]
                    dist_com = float(np.linalg.norm(xy - com_xy))
                    score = dist_com + 0.25 * abs(z_use - target_z) + 0.10 * width
                    key = (round(score, 3), rot_err)
                    if best is None or key < best[0]:
                        best = (key, xy, z_use, width, theta, R_best, dist_com)
    if best is None:
        return None
    _, xy, z_use, width, theta, R_use, dist_com = best
    a_use, tilt_deg = down, 0.0
    if base is not None and (top - bottom) >= GEOM_GRASP_TILT_MIN_HEIGHT:
        here = np.asarray(base, dtype=float)[:3, 3]
        fwd = np.array([xy[0] - here[0], xy[1] - here[1], 0.0])
        nf = float(np.linalg.norm(fwd))
        if nf > 0.05:
            fwd /= nf
            g0 = np.array([math.cos(theta), math.sin(theta), 0.0])
            rel = pts - np.array([xy[0], xy[1], z_use])
            for deg in GEOM_GRASP_TILTS:
                if deg == 0:
                    break
                alpha = math.radians(deg)
                a_t = math.cos(alpha) * down + math.sin(alpha) * fwd
                g_t = g0 - float(g0 @ a_t) * a_t
                ng = float(np.linalg.norm(g_t))
                if ng < 0.35:
                    continue
                g_t /= ng
                n_t = np.cross(a_t, g_t)
                pa, pg_t, pn_t = rel @ a_t, rel @ g_t, rel @ n_t
                in_f = ((pa <= 0.012) & (np.abs(pn_t) <= GEOM_GRASP_FINGER_HALF)
                        & (np.abs(pg_t) >= GEOM_GRASP_OPEN_INNER) & (np.abs(pg_t) <= GEOM_GRASP_OPEN_OUTER))
                if bool(np.any(in_f)):
                    continue
                in_p = ((pa <= -GEOM_GRASP_PALM_Z) & (np.abs(pg_t) <= GEOM_GRASP_PALM_G)
                        & (np.abs(pn_t) <= GEOM_GRASP_PALM_N))
                if bool(np.any(in_p)):
                    continue
                opts = []
                for s in (1.0, -1.0):
                    Rt = np.column_stack([a_t, s * g_t, np.cross(a_t, s * g_t)]) @ E.T
                    opts.append((float(Rt[2, 0]), float(np.linalg.norm(rotvec(Rt @ hand_R.T))), Rt))
                if abs(opts[0][0] - opts[1][0]) > 0.2:
                    R_use = max(opts, key=lambda x: x[0])[2]
                else:
                    R_use = min(opts, key=lambda x: x[1])[2]
                a_use, tilt_deg = a_t, float(deg)
                break
    grasp = pose(np.array([xy[0], xy[1], z_use]) - R_use @ np.asarray(pads, dtype=float), R_use)
    above = grasp.copy()
    above_dist = max(GRASP_ABOVE, (top + 0.04) - z_use)
    above[:3, 3] -= above_dist * a_use
    out = {"grasp": grasp, "above": above, "width": round(width, 4), "pad_height": round(z_use, 4),
           "top": round(top, 4), "bottom": round(bottom, 4), "axis_yaw": round(theta, 4),
           "centre": [round(float(v), 4) for v in xy], "grasp_source": "geom",
           "dist_com": round(dist_com, 4)}
    if tilt_deg > 0.0:
        out["approach_tilt"] = round(tilt_deg, 1)
        out["approach_dir"] = [round(float(v), 4) for v in a_use]
    return out


def front_grasp_plan(corners, approach, closing, pads, hand_R, base, *, span=GRIPPER_SPAN):
    """A grasp from the front on an object's bounding box: the hand comes in horizontally, from the
    robot ``base`` (a world pose) toward the box, and the pads close sideways across the box.

    The pads close over the box's centre, at its mid-height but at least ``GRASP_FRONT_FLOOR`` above
    its bottom. The approach starts at ``entry``: back along the approach, ``GRASP_FRONT_ENTRY`` from
    the base (and at least ``GRASP_FRONT_PRE`` from the grasp). Of the two finger orientations the
    one nearer ``hand_R`` is kept. Returns ``{"too_wide": width}`` when the box is wider than
    ``span`` across the approach, None when the box is at the base.
    """
    corners = np.asarray(corners, dtype=float)
    centre = corners.mean(axis=0)
    top, bottom = float(corners[:, 2].max()), float(corners[:, 2].min())
    here = np.asarray(base, dtype=float)[:3, 3]
    d = np.array([centre[0] - here[0], centre[1] - here[1], 0.0])
    reach = float(np.linalg.norm(d))
    if reach < 1e-6:
        return None
    d = d / reach
    c = np.array([-d[1], d[0], 0.0])
    proj = corners @ c
    width = float(proj.max() - proj.min())
    sides = sorted(float(np.linalg.norm((corners[1 << (2 - k)] - corners[0])[:2])) for k in range(3)
                   if np.linalg.norm((corners[1 << (2 - k)] - corners[0])[:2])
                   >= 0.5 * np.linalg.norm(corners[1 << (2 - k)] - corners[0]))
    if len(sides) == 2 and sides[0] > 1e-9 and sides[1] / sides[0] < GRASP_ROUND:
        width = min(width, sides[1])   # round (a jar, a fruit): as wide as its box side, at any angle
    if width > span:
        return {"too_wide": round(width, 4)}
    a = np.asarray(approach, dtype=float)
    a = a / np.linalg.norm(a)
    ec = np.asarray(closing, dtype=float)
    ec = ec - (ec @ a) * a
    ec = ec / np.linalg.norm(ec)
    E = np.column_stack([a, ec, np.cross(a, ec)])
    options = []
    for sgn in (1.0, -1.0):
        R = np.column_stack([d, sgn * c, np.cross(d, sgn * c)]) @ E.T
        options.append((float(R[2, 0]), float(np.linalg.norm(rotvec(R @ np.asarray(hand_R).T))), R))
    if abs(options[0][0] - options[1][0]) > 0.2:
        R = max(options, key=lambda x: x[0])[2]   # keep +x_eef upright (avoids joint-6/7 upside-down flip)
    else:
        R = min(options, key=lambda x: x[1])[2]
    z = max((top + bottom) / 2, bottom + GRASP_FRONT_FLOOR)
    point = np.array([centre[0], centre[1], z])
    grasp = pose(point - R @ np.asarray(pads, dtype=float), R)
    back = max(GRASP_FRONT_PRE, reach - GRASP_FRONT_ENTRY)
    entry = grasp.copy()
    entry[:3, 3] -= back * d
    return {"grasp": grasp, "entry": entry, "mode": "front", "width": round(width, 4),
            "pad_height": round(z, 4), "top": round(top, 4), "bottom": round(bottom, 4),
            "entry_distance": round(back, 4), "approach_yaw": round(math.atan2(d[1], d[0]), 4),
            "centre": [round(float(v), 4) for v in centre[:2]]}


def front_path_points(plan):
    """Where the hand passes on its way in for a ``front_grasp_plan``: the pads' line, both fingers'
    lines and the hand's top, at the grasp. Rays cast back toward the entry find what would block it."""
    g = np.array([*plan["centre"], plan["pad_height"]], dtype=float)
    yaw = plan["approach_yaw"]
    c = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    out = plan["width"] / 2 + GRASP_FINGER
    return [g, g + out * c, g - out * c, g + np.array([0.0, 0.0, GRASP_FRONT_HAND_HALF])]


def ceiling_points(plan):
    """Where the hand comes down for a ``grasp_plan``: the centre, both fingers and both hand edges,
    at pad height. Rays cast up from these find what would stop a top-down grasp."""
    c = np.array([*plan["centre"], plan["pad_height"]], dtype=float)
    g = np.array([math.cos(plan["axis_yaw"]), math.sin(plan["axis_yaw"]), 0.0])
    n = np.array([-g[1], g[0], 0.0])
    out = plan["width"] / 2 + GRASP_FINGER
    return [c, c + out * g, c - out * g, c + GRASP_HAND_HALF * n, c - GRASP_HAND_HALF * n]


def object_path_targets(transform, obj_poses, src_eef, grippers, hand_in_object):
    """Place targets that move the carried object along the source object's path (``transform``
    applied), with the hand as it holds the object now; after the source opens the gripper, the
    hand repeats the source hand's motion from there."""
    targets, opened = [], None
    for k in range(len(obj_poses)):
        if opened is None and k > 0 and grippers[k] < 0.5 <= grippers[k - 1]:
            opened = k
        if opened is None:
            targets.append(transform @ obj_poses[k] @ hand_in_object)
        else:
            anchor = transform @ obj_poses[opened] @ hand_in_object
            targets.append(anchor @ inverse(src_eef[opened]) @ src_eef[k])
    return targets


def _horizontal_box(corners):
    """(centre, top, bottom, u, v, hx, hy, horiz_radius, body_radius) of a 3D box's horizontal footprint."""
    corners = np.asarray(corners, dtype=float)
    centre = corners.mean(axis=0)
    top, bottom = float(corners[:, 2].max()), float(corners[:, 2].min())
    axes = []
    for k in range(3):
        ax = corners[1 << (2 - k)] - corners[0]
        h = ax[:2]
        n = float(np.linalg.norm(ax))
        nh = float(np.linalg.norm(h))
        if n > 1e-9 and nh >= 0.5 * n:
            axes.append((nh, h / nh))
    if axes:
        axes.sort(key=lambda x: -x[0])
        u = axes[0][1]
        v = np.array([-u[1], u[0]])
    else:
        u, v = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    rel = corners[:, :2] - centre[:2]
    hx = float(np.max(np.abs(rel @ u)))
    hy = float(np.max(np.abs(rel @ v)))
    return centre, top, bottom, u, v, hx, hy, math.hypot(hx, hy), 0.5 * (hx + hy)


def occupying_objects(recep_corners, other_boxes):
    """Objects currently sitting on or inside ``recep_corners``: [(name, center_xy, body_radius)].

    Excludes containers supporting the receptacle from below (such as the plate under the pancake)
    and objects sitting far above it (such as a mug or jam jar in an overhead cabinet).
    """
    rc, rtop, rbot, u, v, hx, hy, rr, _ = _horizontal_box(recep_corners)
    out = []
    for name, ocorners in other_boxes:
        oc, otop, obot, _, _, _, _, _, orad = _horizontal_box(ocorners)
        rel = oc[:2] - rc[:2]
        if abs(float(rel @ u)) > hx + orad or abs(float(rel @ v)) > hy + orad:
            continue
        if obot < rbot - 0.025 or obot > rtop + 0.06:
            continue
        if obot < rbot - 0.002 and orad >= 0.85 * rr:
            continue   # larger supporting container underneath (e.g. plate under pancake)
        if not (otop > rtop + 0.005 or (rtop - rbot > 0.05 and orad < rr and otop > rbot + 0.01)):
            continue
        out.append((str(name), oc[:2], float(orad)))
    return out


def scripted_place_spot(recep_corners, recep_origin, obj_corners, obj_origin, occupying=()):
    """(target_xy, (du, dv)): where on the receptacle to put the held object's box centre.

    An empty receptacle gets its centre; an occupied receptacle (e.g. kettle already on tray,
    croissant or food on cutting board) takes the clearest open spot strictly inside the
    ``check_obj_in_receptacle`` radius (``PLACE_IN_RECEP_SHARE`` of ``horizontal_radius``).
    """
    rc, _, _, u, v, hx, hy, rr, _ = _horizontal_box(recep_corners)
    oc, _, _, _, _, ohx, ohy, _, _ = _horizontal_box(obj_corners)
    obj_r = min(ohx, ohy)
    rel_o = np.asarray(obj_corners, dtype=float)[:, :2] - oc[:2]
    ext_u = float(np.max(np.abs(rel_o @ u)))
    ext_v = float(np.max(np.abs(rel_o @ v)))
    recep_origin = np.asarray(recep_origin, dtype=float)[:2]
    origin_off = np.asarray(obj_origin, dtype=float)[:2] - oc[:2]
    r_lim = PLACE_IN_RECEP_SHARE * rr
    margin = min(0.025, 0.25 * min(hx, hy))
    ux, vy = max(0.0, hx - margin), max(0.0, hy - margin)
    us = [0.0] + ([float(x) for x in np.arange(-ux, ux + 1e-9, PLACE_SPOT_STEP)] if ux > 1e-6 else [])
    vs = [0.0] + ([float(y) for y in np.arange(-vy, vy + 1e-9, PLACE_SPOT_STEP)] if vy > 1e-6 else [])
    cands = []
    seen = set()
    for du in us:
        for dv in vs:
            key = (round(du, 4), round(dv, 4))
            if key in seen:
                continue
            seen.add(key)
            xy = rc[:2] + du * u + dv * v
            if float(np.linalg.norm((xy + origin_off) - recep_origin)) <= r_lim + 1e-9:
                cands.append((xy, du, dv))
    if not cands:
        xy = recep_origin - origin_off
        rel = xy - rc[:2]
        return xy, (float(rel @ u), float(rel @ v))
    if not occupying:
        xy, du, dv = min(cands, key=lambda c: math.hypot(c[1], c[2]))
        return xy, (du, dv)

    def score(cand):
        xy, du, dv = cand
        clr = min(float(np.linalg.norm(xy - oxy)) - (orad + obj_r) for _, oxy, orad in occupying)
        over = max(0.0, abs(du) + ext_u - hx) + max(0.0, abs(dv) + ext_v - hy)
        return (min(clr, PLACE_CLEAR_TARGET) - 1.5 * over, -math.hypot(du, dv))

    xy, du, dv = max(cands, key=score)
    return xy, (du, dv)


def _place_ceil_margin(R, approach):
    """Vertical clearance the wrist/arm needs above ``eef`` below an overhead cabinet."""
    if approach is None:
        return PLACE_CEIL_MARGIN_DOWN
    a = np.asarray(approach, dtype=float)
    na = float(np.linalg.norm(a))
    if na <= 1e-9:
        return PLACE_CEIL_MARGIN_DOWN
    down = float(-(np.asarray(R, dtype=float) @ (a / na))[2])   # +1 when pointing straight down, 0 when horizontal
    w = float(np.clip(down, 0.0, 1.0))
    return PLACE_CEIL_MARGIN + w * (PLACE_CEIL_MARGIN_DOWN - PLACE_CEIL_MARGIN)


def _ceiling_probe_ring(xy, z, spread=PLACE_CEIL_SPREAD):
    x, y, z = float(xy[0]), float(xy[1]), float(z)
    return [[x, y, z], [x + spread, y, z], [x - spread, y, z], [x, y + spread, z], [x, y - spread, z]]


def scripted_place_poses(eef, obj_corners, recep_top, target_xy, *, ceiling_z=None, approach=None,
                         recep_surface=None, back_dir=None):
    """Above, lower-to-release, and post-release retreat poses keeping the hand's current orientation.

    Translates the held object's box centre to ``target_xy`` and its bottom to ``recep_top +
    PLACE_ABOVE`` (capped under ``ceiling_z`` by the orientation-dependent wrist margin) then
    ``place_surface + PLACE_RELEASE_CLEAR`` (where ``place_surface`` is ``recep_surface`` when
    probed inside a shallow tray, else ``recep_top``). After opening, retreats along ``-approach``
    (straight up for a top-down grasp, straight back for a front grasp) without going downward; if
    an overhead ceiling caps a vertical retreat below 4 cm, backs off horizontally along ``back_dir``
    instead of staying hooked on a handle.
    """
    eef = np.asarray(eef, dtype=float)
    R, p_eef = eef[:3, :3], eef[:3, 3]
    obj_corners = np.asarray(obj_corners, dtype=float)
    obj_center = obj_corners.mean(axis=0)
    obj_bottom = float(obj_corners[:, 2].min())
    delta_xy = np.asarray(target_xy, dtype=float)[:2] - obj_center[:2]
    eef_above_bottom = float(p_eef[2] - obj_bottom)
    ceil_margin = _place_ceil_margin(R, approach)
    place_surface = float(recep_top) if recep_surface is None else min(float(recep_top), float(recep_surface))
    place_bottom = place_surface + PLACE_RELEASE_CLEAR
    above_bottom = float(recep_top) + PLACE_ABOVE
    if ceiling_z is not None:
        max_above_bottom = float(ceiling_z) - ceil_margin - eef_above_bottom
        min_above_bottom = min(float(recep_top) + PLACE_MIN_ABOVE, place_bottom + PLACE_MIN_ABOVE)
        above_bottom = max(min_above_bottom, min(above_bottom, max_above_bottom))
    above_pos = np.array([p_eef[0] + delta_xy[0], p_eef[1] + delta_xy[1], above_bottom + eef_above_bottom])
    place_pos = np.array([p_eef[0] + delta_xy[0], p_eef[1] + delta_xy[1], place_bottom + eef_above_bottom])
    if approach is not None:
        a = np.asarray(approach, dtype=float)
        na = float(np.linalg.norm(a))
        retreat_dir = -(R @ (a / na)) if na > 1e-9 else np.array([0.0, 0.0, 1.0])
        if retreat_dir[2] < 0.0:
            retreat_dir = np.array([retreat_dir[0], retreat_dir[1], 0.0])
        nr = float(np.linalg.norm(retreat_dir))
        retreat_dir = retreat_dir / nr if nr > 1e-6 else np.array([0.0, 0.0, 1.0])
    else:
        retreat_dir = np.array([0.0, 0.0, 1.0])
    retreat_pos = place_pos + PLACE_RETREAT * retreat_dir
    if ceiling_z is not None and retreat_dir[2] > 0.5:
        capped_z = min(retreat_pos[2], max(place_pos[2], float(ceiling_z) - ceil_margin))
        if capped_z - place_pos[2] < 0.04 and back_dir is not None:
            bd = np.asarray(back_dir, dtype=float)[:3]
            bd = np.array([bd[0], bd[1], 0.0])
            nb = float(np.linalg.norm(bd))
            if nb > 1e-6:
                retreat_dir = bd / nb
                retreat_pos = place_pos + PLACE_RETREAT * retreat_dir
            else:
                retreat_pos[2] = capped_z
        else:
            retreat_pos[2] = capped_z
    return {"above": pose(above_pos, R), "place": pose(place_pos, R), "retreat": pose(retreat_pos, R),
            "above_z": round(float(above_pos[2]), 4), "place_z": round(float(place_pos[2]), 4),
            "retreat_dir": [round(float(v), 3) for v in retreat_dir]}


def door_distance(a, b):
    """How unlike two doors are for replaying one's demo on the other (m-like units)."""
    d = abs(a["radius"] - b["radius"]) + abs(a["height"] - b["height"])
    if a["type"] != b["type"] or a["side"] != b["side"]:
        d += DOOR_MISMATCH
    if a["role"] != b["role"]:
        d += DOOR_ROLE_MISMATCH
    return float(d)


def match_door(source_door, doors):
    """(door, distance): the door here most like the one the source opened; (None, inf) if none."""
    if not source_door or not doors:
        return None, float("inf")
    return min(((d, door_distance(source_door, d)) for d in doors), key=lambda x: x[1])


def door_record(door):
    """JSON-safe door reference."""
    return {**{k: v for k, v in door.items() if k != "frame"},
            "frame": [round(float(v), 6) for v in np.asarray(door["frame"]).reshape(-1)]}


def door_from_record(rec):
    return {**rec, "frame": np.asarray(rec["frame"], dtype=float).reshape(4, 4)}


def first_step_index(source, held):
    """0, or the step after the pick when the target is already held."""
    if not held:
        return 0
    picks = [i for i, s in enumerate(source.steps) if s.kind == PICK]
    return picks[-1] + 1 if picks else 0


def rank_sources(sources, facts, start_of, reference_of):
    """Sources ordered by how close their first step's reference sits to the robot, versus the alarm state."""
    scored = []
    for src in sources:
        i0 = start_of(src)
        manip = [s for s in src.steps[i0:] if s.kind != NAVIGATE]
        ref = reference_of(manip[0]) if manip else BASE_REF
        if ref[0] == "door":
            scored.append((match_door(src.door, (facts.get("doors") or {}).get(ref[1]))[1], src))
            continue
        if ref[0] != "object" or ref[1] not in src.objects or ref[1] not in facts["objects"]:
            scored.append((float("inf"), src))
            continue
        f = src.at(manip[0].start)
        d = rank_distance(relative_pose(src.base[f], src.objects[ref[1]][f]),
                          relative_pose(facts["base"], facts["objects"][ref[1]]))
        scored.append((d, src))
    scored.sort(key=lambda x: (x[0], x[1].episode))
    return scored


def plan_attempts(task_name, predicate, facts, library, n=ATTEMPTS_PER_STATE):
    """R2a: ``n`` programs for one state, from distinct sources where available (cycled otherwise)."""
    spec = stage_spec(task_name, predicate)
    if spec["kind"] == "release":
        return [{"k": k, "source": None, "rank_distance": None, "phases": [{"phase": "release"}]} for k in range(n)]
    if spec["kind"] == "set_aside":
        wrong = resolve_object(spec["object"], facts)
        pick_sources = library.sources(*CORRECT_TOOL_STAGE, target=wrong)
        if not pick_sources:
            raise ValueError(f"no pick segments of the {wrong} for the set-aside")
        prefix = [{"phase": "release"}] if facts["held_any"] and wrong not in facts["held_task"] else []
        ranked = rank_sources(pick_sources, facts, lambda s: 0, lambda st: ("object", wrong))
        programs = []
        for k in range(n):
            dist, src = ranked[k % len(ranked)]
            programs.append({"k": k, "source": list(src.key), "rank_distance": dist,
                             "phases": prefix + set_aside_phases(src, wrong, spec, facts)})
        return programs
    target = resolve_object(spec.get("object"), facts) if spec.get("object") else None
    held = target is not None and target in facts["held_task"]
    sources = library.sources(task_name, predicate, target=target)
    if not sources:
        raise ValueError(f"no sources for {task_name}:{predicate} target {target}")
    prefix = []
    if facts["held_any"] and not held:
        prefix.append({"phase": "release"})
    wrong_on_board = ((task_name, predicate) == CORRECT_TOOL_STAGE
                      and facts["predicates"].get(WRONG_TOOL_STAGE[1]) is False)
    start_of = lambda s: first_step_index(s, held)  # noqa: E731
    ranked = rank_sources(sources, facts, start_of, lambda st: step_reference(st.kind, spec, target))
    programs = []
    for k in range(n):
        dist, src = ranked[k % len(ranked)]
        phases = list(prefix)
        if wrong_on_board and not held:
            wrong = resolve_object("@wrong_tool", facts)
            tool_sources = library.sources(*CORRECT_TOOL_STAGE, target=wrong)
            if tool_sources:
                _, tool_src = rank_sources(tool_sources, facts, lambda s: 0, lambda st: ("object", wrong))[0]
                phases += set_aside_phases(tool_src, wrong, STAGE_SPECS[WRONG_TOOL_STAGE], facts)
        phases += stage_phases(src, spec, target, start_of(src), navigate_first=dist > NAV_TRIGGER)
        if wrong_on_board and held:
            wrong = resolve_object("@wrong_tool", facts)
            tool_sources = library.sources(*CORRECT_TOOL_STAGE, target=wrong)
            if tool_sources:
                _, tool_src = rank_sources(tool_sources, facts, lambda s: 0, lambda st: ("object", wrong))[0]
                phases += [{"phase": "release"}] + set_aside_phases(tool_src, wrong, STAGE_SPECS[WRONG_TOOL_STAGE],
                                                                     facts)
        programs.append({"k": k, "source": list(src.key), "rank_distance": dist, "target": target, "held": held,
                         "wrong_tool_on_board": bool(wrong_on_board), "phases": phases})
    return programs


def stage_phases(source, spec, target, first, *, navigate_first=False, navigate_to_fixture=True):
    """Phases for a source's steps from index ``first``: scripted navigation, tracked manipulation.

    ``navigate_to_fixture=False`` (self-replay) keeps the demo's own base pose for a fixture stage.
    """
    phases = []
    if spec["kind"] == "fixture" and navigate_to_fixture:
        phases.append({"phase": "navigate", "reference": ["fixture", spec["fixture"]], "if_needed": True})
    elif navigate_first:
        nxt = next((j for j in range(first, len(source.steps)) if source.steps[j].kind != NAVIGATE), None)
        kind = source.steps[nxt].kind if nxt is not None else PICK
        phases.append(_navigate_phase(source, spec, target, kind, nxt, if_needed=False))
    for i, step in enumerate(source.steps[first:], start=first):
        if step.kind == NAVIGATE:
            nxt = next((j for j in range(i + 1, len(source.steps)) if source.steps[j].kind != NAVIGATE), None)
            kind = source.steps[nxt].kind if nxt is not None else PLACE
            phases.append(_navigate_phase(source, spec, target, kind, nxt, if_needed=True))
        else:
            phases.append({"phase": "track", "source": list(source.key), "step": i, "kind": step.kind,
                           "reference": list(step_reference(step.kind, spec, target))})
    return phases


def _navigate_phase(source, spec, target, kind, step_index, *, if_needed):
    """A navigate phase; before a place on a fixture it names the place step, so the drive can
    choose where along the fixture the place lands (``SimWorld.place_goal``)."""
    reference = navigation_reference(kind, spec, target)
    phase = {"phase": "navigate", "reference": list(reference), "if_needed": if_needed}
    if kind == PLACE and reference[0] == "fixture" and step_index is not None:
        obj = spec.get("object")
        phase["place"] = {"source": list(source.key), "step": int(step_index),
                          "object": None if obj is None or str(obj).startswith("@") else obj}
    return phase


def place_offset(source, step_index, obj=None):
    """Where a source's place step leaves the placed object (else the hand), as (x, y) in the base
    frame at the step's start."""
    step = source.steps[step_index]
    i0, i1 = source.at(step.start), source.at(step.end - 1)
    poses = source.objects.get(obj) if obj else None
    end = poses[i1] if poses is not None else source.eef[i1]
    rel = inverse(source.base[i0]) @ end
    return float(rel[0, 3]), float(rel[1, 3])


def choose_place_goal(goal, offset, surface, others=(), objects=(), obstacles=(), shape=None):
    """(goal, log): ``goal`` slid along the fixture's front so a place at ``offset`` lands free.

    The scripted drive to a fixture stops at RoboCasa's placement pose, centred on the fixture, and
    a fixture place is replayed in the base frame: it lands wherever the base stands (into an
    island's sink, diagnostic self-replay 7, 27 November 2026). Candidates slide the base sideways
    along the front, nearest the centred pose first. The place point must be ``PLACE_EDGE_MARGIN``
    inside ``surface`` (the fixture's top), ``PLACE_FIXTURE_MARGIN`` from ``others`` (named
    footprints of fixtures at the top's height), ``PLACE_OBJECT_MARGIN`` from ``objects`` (named
    (x, y) points), and the base box must not overlap ``obstacles`` (named footprints).
    """
    shape = shape if shape is not None else bp.BaseShape()
    x, y, yaw = (float(v) for v in goal)
    c, s = math.cos(yaw), math.sin(yaw)
    lateral = np.array([-s, c])
    surface = np.asarray(surface, dtype=float)
    proj = (surface[:, :2] - np.array([x, y])) @ lateral
    ts = [0.0] + sorted(np.arange(proj.min(), proj.max() + 1e-9, PLACE_SLIDE_STEP).tolist(), key=abs)
    tight = bp.BaseShape(half=shape.half - 0.02, centre=shape.centre, pivot=shape.pivot)
    ox, oy = offset
    rejected = Counter()
    centred = None
    for t in ts:
        bx, by = x + t * lateral[0], y + t * lateral[1]
        point = np.array([bx + c * ox - s * oy, by + s * ox + c * oy])
        if centred is None:
            centred = point
        if bp.inside_depth(point, surface) < PLACE_EDGE_MARGIN:
            rejected["edge"] += 1
            continue
        hit = next((n for n, poly in others if bp.polygon_distance(point[None], poly)[0] < PLACE_FIXTURE_MARGIN), None)
        if hit is None:
            hit = next((n for n, q in objects
                        if math.hypot(q[0] - point[0], q[1] - point[1]) < PLACE_OBJECT_MARGIN), None)
        if hit is None:
            box = tight.corners((bx, by, yaw))
            hit = next(("base>" + str(n) for n, poly in obstacles if bp.polygons_overlap(box, poly)), None)
        if hit is not None:
            rejected[str(hit)] += 1
            continue
        return (bx, by, yaw), {"place_shift": round(t, 3), "place_point": [round(float(v), 3) for v in point],
                               "place_rejected": dict(rejected.most_common(6))}
    return (x, y, yaw), {"place_shift": None, "place_point": [round(float(v), 3) for v in centred],
                         "place_rejected": dict(rejected.most_common(6))}


def set_aside_phases(source, tool, spec, facts):
    """Pick the wrong tool with a pick segment of that tool, then put it beside the board."""
    first_pick = next((i for i, s in enumerate(source.steps) if s.kind == PICK), None)
    if first_pick is None:
        raise ValueError(f"source {source.key} has no pick step")
    phases = []
    if tool not in facts["held_task"]:
        phases.append({"phase": "track", "source": list(source.key), "step": first_pick, "kind": PICK,
                       "reference": ["object", tool]})
    phases.append({"phase": "set_aside", "object": tool, "board": spec["reference"][1]})
    return phases


def program_cap(program, library_sources):
    """Expert step cap: executed source frames x (1 + slack); navigation is capped per phase.

    Scripted release and set-aside phases count as 60 frames each.
    """
    frames = 0
    for ph in program["phases"]:
        if ph["phase"] == "track":
            src = library_sources[tuple(ph["source"])]
            step = src.steps[ph["step"]]
            frames += step.end - step.start
        elif ph["phase"] in ("release", "set_aside"):
            frames += 60
    return int(math.ceil(frames * (1 + SEGMENT_SLACK)))


# ---- R2b: the executor (world adapter: real simulator or a test stand-in) -----------------------

def shift_candidates(max_shift=ALIGN_SHIFT_MAX, step=ALIGN_SHIFT_STEP):
    """Planar offsets within ``max_shift`` on a ``step`` grid, nearest first (the zero offset first)."""
    n = int(round(max_shift / step))
    out = [(i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1)
           if math.hypot(i, j) * step <= max_shift + 1e-9]
    return sorted(out, key=lambda d: (math.hypot(*d), d))


def plan_navigation(obstacles, mobile, goal, shape=None, *, free_goal=False):
    """(PathFollower or None, log) for a drive from ``mobile`` to ``goal`` among named footprints.

    The planner moves the base's collision box (``shape``, a ``bp.BaseShape``; robosuite's
    Omron base by default) over position and heading. Footprints named like doors are thin.
    A footprint containing the start or the goal is dropped and logged: the base cannot stand
    inside a real obstacle, so such a box is not one (a room-sized or mis-registered fixture).

    ``free_goal``: the goal is a computed pose that may lie in an obstacle (base alignment), so
    only footprints containing the start are dropped, and a goal the box does not fit at moves
    to the nearest pose it fits at (``shift_candidates``, in the goal's frame, same heading).
    The log then carries ``free_goal`` and ``goal_shift``, or ``goal_blocked`` if none fits.
    """
    shape = shape if shape is not None else bp.BaseShape()
    start, end = np.asarray(mobile[:2], dtype=float), np.asarray(goal[:2], dtype=float)
    kept, thin, dropped = [], [], []
    for name, poly in obstacles:
        if bp.point_in_polygon(start, poly) or (not free_goal and bp.point_in_polygon(end, poly)):
            dropped.append(str(name))
        else:
            kept.append(poly)
            thin.append("door" in str(name).lower())
    log = {"plan": "failed", "obstacles": len(kept), "dropped_obstacles": dropped, "base_shape": shape.summary()}
    if not kept:
        log["plan"] = "straight"
        return None, log
    grid = bp.NavGrid(kept, extra_points=[start, end], thin=thin, shape=shape)
    log.update({"start_clearance": round(grid.clearance(mobile), 3), "goal_clearance": round(grid.clearance(goal), 3)})
    if free_goal:
        c, s_ = math.cos(goal[2]), math.sin(goal[2])
        free = None
        for dx, dy in shift_candidates():
            cand = (goal[0] + c * dx - s_ * dy, goal[1] + s_ * dx + c * dy, goal[2])
            if grid.clearance(cand) >= bp.HARD_GAP:
                free = cand
                break
        if free is None:
            log["goal_blocked"] = True
            return None, log
        if free != tuple(goal):
            log.update({"free_goal": [float(v) for v in free],
                        "goal_shift": round(math.hypot(free[0] - goal[0], free[1] - goal[1]), 4)})
        goal = free
    points = grid.plan(mobile, goal)
    if points is None:
        return None, log
    log.update({"plan": "planned", "planned_length": round(bp.path_length(points), 3),
                "planned_turn": round(bp.path_turn(points), 3),
                "straight_length": round(float(np.linalg.norm(end - start)), 3),
                "planned_every_10": [[round(float(v), 3) for v in p] for p in points[::10] + [points[-1]]]})
    return bp.PathFollower(points, shape), log


def toward_base(obs):
    """Horizontal unit vector from the end effector back toward the robot base."""
    d = obs["base"][:3, 3] - obs["eef"][:3, 3]
    d[2] = 0.0
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-6 else -obs["base"][:3, 0] * np.array([1.0, 1.0, 0.0])


class StageWatch:
    """True once ``predicate`` has held for ``HOLD_STEPS`` consecutive steps."""

    def __init__(self, predicate, hold=HOLD_STEPS):
        self.predicate, self.hold, self.run = predicate, int(hold), 0

    def update(self, predicates):
        self.run = self.run + 1 if predicates.get(self.predicate) else 0
        return self.run >= self.hold


class TrackDiag:
    """Per track phase: how far the hand trails the source frames, and where the gripper closes."""

    def __init__(self):
        self.pos, self.rot, self.closes = [], [], []
        self.per_frame = Counter()
        self.catchup = 0

    def step(self, i):
        self.per_frame[i] += 1

    def advance(self, err):
        self.pos.append(err[0])
        self.rot.append(err[1])

    def close(self, frame, err):
        self.closes.append({"frame": int(frame), "pos": round(err[0], 4), "rot": round(err[1], 4)})

    def summary(self):
        q = lambda v, f: round(float(f(v)), 4) if v else None  # noqa: E731
        return {"pos_lag_median": q(self.pos, np.median), "pos_lag_max": q(self.pos, np.max),
                "rot_err_median": q(self.rot, np.median), "rot_err_max": q(self.rot, np.max),
                "stalled_frames": sum(1 for n in self.per_frame.values() if n > 1), "catchup_steps": self.catchup,
                "max_steps_on_frame": max(self.per_frame.values(), default=0), "closes": self.closes}


def replay_actions(world, source, predicate, *, tail=TAIL_STEPS):
    """Self-replay control: the demo's own actions, open loop, then ``tail`` steps holding still."""
    watch = StageWatch(predicate)
    actions = [np.asarray(a, dtype=float) for a in source.actions]
    actions += [hold_action(float(actions[-1][6]) if actions else GRIPPER_OPEN)] * int(tail)
    stop, k = "end", 0
    for k, a in enumerate(actions, start=1):
        info = world.step(a)
        if watch.update(info.get("predicates") or {}):
            stop = "stage"
            break
        if info.get("done"):
            stop = "env_done"
            break
    return {"stage_completed": stop == "stage", "stop": stop, "steps": k, "segment_frames": len(source.actions)}


class ExpertStop(Exception):
    pass


FRAME_GAIN = 0.3        # share of each measured command-frame error taken into the estimate
FRAME_MIN_MOVE = 0.004  # m: steps moving or predicted to move less than this are not measured


class BaseFrameEstimator:
    """Measures, while driving, the angle between a base command and the motion it produces.

    The model (``command_frame_yaw``) says the base takes planar commands in the heading of the
    controller's reference. The control probe measured that in its environment; recordings of
    restored demo episodes, the human demonstrators' own actions included, showed commands in the
    current body frame (27 November 2026). So the executor starts from the model and corrects it
    online: ``offset`` is the filtered gap between the measured and the modelled direction.
    """

    def __init__(self, gain=FRAME_GAIN):
        self.gain, self.offset, self.samples = float(gain), 0.0, []

    def frame_yaw(self, obs):
        return obs.get("command_frame_yaw", 0.0) - self.offset

    def update(self, obs, action, after_mobile, gains, touching=False):
        """Fold in one base-mode step: ``obs`` before it, ``action`` sent, the mobile pose after it."""
        before = np.asarray(obs["mobile"][:2], dtype=float)
        moved = np.asarray(after_mobile[:2], dtype=float) - before
        predicted = np.asarray(gains.base, dtype=float)[:2, :2] @ np.asarray(action, dtype=float)[7:9]
        if touching or np.linalg.norm(moved) < FRAME_MIN_MOVE or np.linalg.norm(predicted) < FRAME_MIN_MOVE:
            return None
        model = obs["mobile"][2] - obs.get("command_frame_yaw", 0.0)   # world angle of the command frame
        measured = math.atan2(moved[1], moved[0]) - math.atan2(predicted[1], predicted[0])
        gap = wrap(measured - model)
        self.samples.append(gap)
        self.offset = wrap(self.offset + self.gain * wrap(gap - self.offset))
        return gap

    def summary(self, since=0):
        gaps = self.samples[since:]
        return {"frame_offset": round(self.offset, 4), "frame_samples": len(gaps),
                "frame_gap_median": round(float(np.median(gaps)), 4) if gaps else None}


def world_holding(world):
    """The world's grasp check as a bool (``SimWorld.holding`` also returns the held bodies)."""
    holding = getattr(world, "holding", None)
    if holding is None:
        return False
    out = holding()
    return bool(out[0] if isinstance(out, tuple) else out)


def hold_action(gripper):
    """Arm-mode zero motion: the arm holds its pose (achieved-mode goal), the gripper as given."""
    return action_vector(gripper=gripper, mode=ARM_MODE)


class ExpertRun:
    """Runs a program's phases on ``world``; stops at the stage, the step cap or the budget."""

    def __init__(self, world, gains, sources, predicate, *, cap, budget, align=True, scripted_grasp=False,
                 scripted_door=False):
        self.world, self.gains, self.sources = world, gains, sources
        self.align_base = bool(align)   # drive to the source's base pose relative to each step's reference
        # Another object instance than the source's (transfer, Gate R): picks are scripted top-down
        # grasps where the object fits the gripper, and places move the held object along the
        # source object's path.
        self.scripted_grasp = bool(scripted_grasp)
        # Another door than the source's: an open stage grasps each checked door's handle bar and
        # pulls it along its own arc (``scripted_door_stage``), once per run.
        self.scripted_door = bool(scripted_door)
        self.doors_scripted = False
        self.progress = None            # the running track phase, logged if a stop interrupts it
        self.watch = StageWatch(predicate) if predicate else None
        self.cap, self.budget = int(cap), int(budget)
        self.steps, self.nav_steps, self.completed, self.success = 0, 0, False, False
        self.log = []
        self.frame = BaseFrameEstimator()
        # Navigation keeps the gripper as it is: closed if the run starts holding something.
        self.gripper = GRIPPER_CLOSE if world_holding(world) else GRIPPER_OPEN

    def act(self, action, navigating=False):
        if self.steps >= self.budget or (not navigating and self.steps - self.nav_steps >= self.cap):
            raise ExpertStop("cap")
        self.gripper = float(np.asarray(action, dtype=float)[6])
        info = self.world.step(action)
        self.steps += 1
        if info.get("done"):
            raise ExpertStop("env_done")
        if navigating:
            self.nav_steps += 1
        self.success = bool(info.get("task_success"))
        predicates = info.get("predicates") or {}
        if self.watch is not None and self.watch.update(predicates):
            self.completed = True
            raise ExpertStop("stage")
        if self.success:
            # The task's last stage can succeed with the task before HOLD_STEPS have passed.
            if self.watch is not None and predicates.get(self.watch.predicate):
                self.completed = True
            raise ExpertStop("task_success")
        return info

    def base_act(self, obs, goal, gripper, *, torso=0.0, navigating=False):
        """One base-mode step toward ``goal`` in the measured command frame; returns the contact."""
        action = base_command(obs["mobile"], goal, self.gains, gripper, torso=torso, frame_yaw=self.frame.frame_yaw(obs))
        self.act(action, navigating=navigating)
        contact = getattr(self.world, "base_in_contact", None)
        hit = contact() if contact is not None else False
        self.frame.update(obs, action, self.world.observe()["mobile"], self.gains, touching=bool(hit))
        return hit

    def move_to(self, target, gripper, *, settle=True, pos_step=APPROACH_POS_STEP, rot_step=APPROACH_ROT_STEP):
        obs = self.world.observe()
        for waypoint in interpolate(obs["eef"], target, pos_step, rot_step):
            obs = self.world.observe()
            self.act(arm_command(obs["base"], obs["eef"], waypoint, self.gains, gripper))
        if settle:
            for _ in range(SETTLE_STEPS):
                obs = self.world.observe()
                if pose_error(obs["eef"], target)[0] < SETTLE_TOL:
                    break
                self.act(arm_command(obs["base"], obs["eef"], target, self.gains, gripper))

    def hold_gripper(self, gripper, steps):
        for _ in range(int(steps)):
            obs = self.world.observe()
            self.act(arm_command(obs["base"], obs["eef"], obs["eef"], self.gains, gripper))

    def release(self):
        self.hold_gripper(GRIPPER_OPEN, RELEASE_OPEN_STEPS)
        obs = self.world.observe()
        dz = RELEASE_LIFT
        ceiling_fn = getattr(self.world, "ceiling", None)
        if ceiling_fn is not None:
            axes_fn = getattr(self.world, "gripper_axes", None)
            approach = axes_fn()[0] if axes_fn is not None else None
            margin = _place_ceil_margin(obs["eef"][:3, :3], approach)
            try:
                hit = ceiling_fn("", _ceiling_probe_ring(obs["eef"][:2, 3], obs["eef"][2, 3]), GRASP_HEADROOM_PROBE)
            except Exception:
                hit = None
            if hit is not None:
                dz = min(dz, max(0.0, float(hit[1]) - margin))
        if dz > 0.01:
            up = obs["eef"].copy()
            up[2, 3] += dz
            self.move_to(up, GRIPPER_OPEN)
            obs = self.world.observe()
        back = obs["eef"].copy()
        back[:3, 3] += toward_base(obs) * RELEASE_BACKOFF
        self.move_to(back, GRIPPER_OPEN)

    def navigate(self, reference, if_needed, place=None):
        place_log = {}
        if place is not None and getattr(self.world, "place_goal", None) is not None:
            offset = place_offset(self.sources[tuple(place["source"])], place["step"], place.get("object"))
            goal, place_log = self.world.place_goal(tuple(reference), offset, place.get("object"))
        else:
            goal = self.world.navigation_goal(tuple(reference))
        if goal is None:
            return {"phase": "navigate", "skipped": "no_goal", **place_log}
        mobile = self.world.observe()["mobile"]
        if if_needed and navigation_done(mobile, goal):
            return {"phase": "navigate", "skipped": "already_there", **place_log}
        return {"phase": "navigate", **self.drive_to(goal), **place_log}

    def align(self, goal):
        """Drive so the base stands where the source's stood relative to the step's reference.

        A goal inside an obstacle moves to the nearest free pose within ``ALIGN_SHIFT_MAX``; with
        none, the base stays where it is.
        """
        mobile = self.world.observe()["mobile"]
        out = {"goal": [round(float(v), 4) for v in goal],
               "offset": round(math.hypot(goal[0] - mobile[0], goal[1] - mobile[1]), 4),
               "yaw_offset": round(abs(wrap(goal[2] - mobile[2])), 4)}
        if navigation_done(mobile, goal, NAV_FINE_POS, math.cos(NAV_FINE_YAW)):
            return {**out, "skipped": "aligned"}
        drive = self.drive_to(goal, free_goal=True)
        drive.pop("trace_every_10", None)
        return {**out, **drive}

    def drive_to(self, goal, *, free_goal=False):
        """Planned (or straight) base drive to the mobile pose ``goal``; returns the log."""
        mobile = self.world.observe()["mobile"]
        start, contact_steps = self.steps, 0
        start_dist = math.hypot(goal[0] - mobile[0], goal[1] - mobile[1])
        obstacles = getattr(self.world, "obstacles", None)
        follower, plan = None, {"plan": "straight"}
        max_steps = NAVIGATE_MAX_STEPS
        if obstacles is not None:
            shape = getattr(self.world, "base_shape", None)
            follower, plan = plan_navigation(obstacles(), mobile, goal, shape() if shape is not None else None,
                                             free_goal=free_goal)
            if plan.get("goal_blocked"):
                return {"skipped": "goal_blocked", **plan}
            goal = tuple(plan.get("free_goal") or goal)
            if follower is not None:
                drive = plan["planned_length"] / NAV_STEP_POS + plan["planned_turn"] / NAV_STEP_YAW
                max_steps = int(min(NAV_PLANNED_MAX_STEPS, max(NAVIGATE_MAX_STEPS, math.ceil(1.5 * drive))))
        trace, cosines, path, touched = [], [], 0.0, Counter()
        frame_since = len(self.frame.samples)
        for k in range(max_steps):
            obs = self.world.observe()
            mobile = obs["mobile"]
            if navigation_done(mobile, goal, NAV_FINE_POS, math.cos(NAV_FINE_YAW)):
                break
            aim = goal
            if follower is not None:
                pose = follower.target(mobile)
                if not follower.at_end():
                    aim = tuple(float(v) for v in pose)   # the path's heading: the box turns where it fits
            frame_yaw = self.frame.frame_yaw(obs)
            hit = self.base_act(obs, aim, self.gripper, navigating=True)
            touching = bool(hit)
            contact_steps += int(touching)
            if isinstance(hit, str):
                touched[hit] += 1
            after = self.world.observe()["mobile"]
            want = np.array([aim[0] - mobile[0], aim[1] - mobile[1]])
            moved = np.array([after[0] - mobile[0], after[1] - mobile[1]])
            path += float(np.linalg.norm(moved))
            if np.linalg.norm(want) > NAV_FINE_POS and np.linalg.norm(moved) > 1e-4:
                cosines.append(float(want @ moved / (np.linalg.norm(want) * np.linalg.norm(moved))))
            if k % 10 == 0:
                trace.append([round(float(v), 3) for v in (*mobile, frame_yaw)] + [int(touching)])
        mobile = self.world.observe()["mobile"]
        return {"steps": self.steps - start, "reached": navigation_done(mobile, goal),
                "goal": [float(v) for v in goal], "start_distance": round(start_dist, 4),
                "final_distance": round(math.hypot(goal[0] - mobile[0], goal[1] - mobile[1]), 4),
                "final_yaw_error": round(abs(wrap(goal[2] - mobile[2])), 4), "contact_steps": contact_steps,
                "path_length": round(path, 4), "max_steps": max_steps, **plan, **self.frame.summary(frame_since),
                "contact_bodies": dict(touched.most_common(5)),
                "heading_cos_median": round(float(np.median(cosines)), 3) if cosines else None,
                "heading_cos_below_half": sum(c < 0.5 for c in cosines), "trace_every_10": trace}

    def replay_transform(self, source, i0, reference, obs):
        """(transform, log): source world poses -> here, through the step's reference frame.

        A door reference without a measured door (here or in the source) falls back to the base.
        """
        if reference[0] == "object":
            return yaw_frame(obs["objects"][reference[1]]) @ inverse(yaw_frame(source.objects[reference[1]][i0])), {}
        if reference[0] == "door":
            doors = getattr(self.world, "doors", None)
            door, dist = match_door(source.door, doors(reference[1]) if doors is not None else [])
            if door is not None:
                return door["frame"] @ inverse(source.door["frame"]), {
                    "door": door["role"], "source_door": source.door["role"], "door_distance": round(dist, 4)}
            log = {"door": None, "door_fallback": "base"}
        else:
            log = {}
        return yaw_frame(obs["base"]) @ inverse(yaw_frame(source.base[i0])), log

    def track(self, source, step_index, reference):
        step = source.steps[step_index]
        i0 = source.at(step.start)
        obs = self.world.observe()
        if (self.scripted_door and reference[0] == "door" and step.kind == EXECUTE and self.watch is not None
                and self.watch.predicate in DOOR_OPEN_PREDICATES):
            if self.doors_scripted:
                return {"phase": "track", "kind": step.kind, "door_script": "done_earlier", "steps": 0}
            return self.scripted_door_stage(source, step, reference)
        if (step.kind == PLACE and self.scripted_grasp and reference[0] == "object"
                and source.target in obs["objects"] and reference[1] in obs["objects"]
                and world_holding(self.world)):
            placed = self.try_scripted_place(source.target, reference[1], step)
            if placed is not None:
                return placed
        drawer_log = None
        if step.kind == PICK and self.scripted_grasp and reference[0] == "object" and reference[1] in obs["objects"]:
            drawer_log = self.ensure_drawer_open_for_pick(reference[1])
            if drawer_log is not None:
                obs = self.world.observe()
        transform, ref_log = self.replay_transform(source, i0, reference, obs)
        if drawer_log is not None:
            ref_log = {**ref_log, "drawer_open": drawer_log}
        align_log = None
        if self.align_base and drawer_log is None and (reference[0] == "object" or ref_log.get("door")):
            self.progress = {"phase": "track", "kind": step.kind, "aligning": True, "_start": self.steps, **ref_log}
            align_log = self.align(align_goal(transform, source.base[i0], obs["base"], obs["mobile"]))
            obs = self.world.observe()
            transform, ref_log = self.replay_transform(source, i0, reference, obs)
            if drawer_log is not None:
                ref_log = {**ref_log, "drawer_open": drawer_log}
        if step.kind == PICK and self.scripted_grasp and reference[0] == "object":
            plan = self.plan_grasp(reference[1])
            front_refused = isinstance(plan, dict) and isinstance(plan.get("front"), dict) and "blocked" in plan["front"]
            if self.align_base and plan is not None and (plan.get("mode") == "front" or front_refused):
                # Under a shelf: stand where the way in from the front is clear, then plan again.
                ref_log = {**ref_log, "pick_stance": self.pick_stance(reference[1])}
                if ref_log["pick_stance"].get("moved"):
                    plan = self.plan_grasp(reference[1])
            if plan is not None and "grasp" in plan:
                if plan.get("mode") == "front":
                    return self.front_pick(plan, step, ref_log, align_log)
                return self.scripted_pick(plan, step, ref_log, align_log)
            ref_log = {**ref_log, "grasp": "replay", "grasp_skipped": plan or "no_box"}
        frames = range(step.start, step.end)
        grippers = [float(source.gripper[source.at(f)]) for f in frames]
        door_transforms, door_log = self.door_transforms(source, step, reference)
        door_watch = door_log.pop("_watch", None)
        ref_log = {**ref_log, **door_log}
        object_path = (step.kind == PLACE and self.scripted_grasp and source.target in source.objects
                       and source.target in obs["objects"] and world_holding(self.world))
        if object_path:
            # The grasp here is not the source's: move the object, not the hand, along the source's path.
            targets = object_path_targets(transform, [source.objects[source.target][source.at(f)] for f in frames],
                                          [source.eef[source.at(f)] for f in frames], grippers,
                                          inverse(obs["objects"][source.target]) @ obs["eef"])
            ref_log = {**ref_log, "place": "object_path"}
        elif door_transforms is not None:
            targets = [T @ source.eef[source.at(f)] for T, f in zip(door_transforms, frames)]
        else:
            targets = [transform @ source.eef[source.at(f)] for f in frames]
        hand_R = [(door_transforms[k] if door_transforms is not None else transform)[:3, :3]
                  for k in range(len(targets))]
        # The demo's own arm action still leads an object-path place: the hand turns and moves with
        # the object it holds, so the demo's hand motion is the object's to within the grasp's lever.
        feedforward = source.actions is not None
        bases = [transform @ source.base[source.at(f)] for f in frames]
        driving = [source.base_mode(f) for f in frames]
        start, base_frames = self.steps, 0
        frame_since = len(self.frame.samples)
        diag = TrackDiag()
        i, sent = 0, False
        self.progress = {"phase": "track", "kind": step.kind, "frames": len(targets), "frame_reached": 0,
                         "_start": start, "_diag": diag, **ref_log}
        if door_watch is not None:
            self.progress["_door"] = door_watch
            self.progress["door_samples"] = []
        if align_log is not None:
            self.progress["align"] = align_log
        while i < len(targets):
            self.progress["frame_reached"], self.progress["_target"] = i, targets[i]
            if door_watch is not None and i % DOOR_SAMPLE_EVERY == 0 and (
                    not self.progress["door_samples"] or self.progress["door_samples"][-1][0] != i):
                self.progress["door_samples"].append(self.door_sample(door_watch, i))
            obs = self.world.observe()
            diag.step(i)
            dz = bases[i][2, 3] - obs["base"][2, 3]
            if driving[i]:
                # The demonstrator moved the base here: move the robot base by the same planar offset.
                d = bases[i][:3, 3] - obs["base"][:3, 3]
                d_yaw = wrap(yaw_of(bases[i][:3, :3]) - yaw_of(obs["base"][:3, :3]))
                m = obs["mobile"]
                goal = (m[0] + d[0], m[1] + d[1], m[2] + d_yaw)
                self.base_act(obs, goal, grippers[i], torso=self.gains.torso_command(dz, BASE_MODE))
                base_frames += 1
                obs = self.world.observe()
                d = bases[i][:3, 3] - obs["base"][:3, 3]
                d_yaw = wrap(yaw_of(bases[i][:3, :3]) - yaw_of(obs["base"][:3, :3]))
                if math.hypot(d[0], d[1]) < TRACK_TOL and abs(d_yaw) < TRACK_YAW_TOL:
                    i += 1
                    sent = False
                continue
            if (i == 0 or driving[i - 1]) and pose_error(obs["eef"], targets[i])[0] >= TRACK_TOL:
                self.move_to(targets[i], grippers[i])   # approach the first arm frame of a run
                obs = self.world.observe()
                sent = False
            if grippers[i] >= 0.5 and (i == 0 or grippers[i - 1] < 0.5) and not sent:
                diag.close(frames[i], pose_error(obs["eef"], targets[i]))
            if not feedforward:
                # No demo actions (test sources): command the whole error, hold the frame until reached.
                action = arm_command(obs["base"], obs["eef"], targets[i], self.gains, grippers[i])
                goal = targets[i]
            else:
                # The demo's own action for this frame plus a share of the error, once; then, while the
                # next frame's pose is not reached, a share of the error alone (no repeated feedforward).
                goal = targets[min(i + 1, len(targets) - 1)]
                if not sent:
                    ff_pos, ff_rot = feedforward_arm(source.actions[source.at(frames[i])],
                                                     source.base[source.at(frames[i])][:3, :3],
                                                     obs["base"][:3, :3], hand_R[i], self.gains)
                    fb_pos, fb_rot = arm_feedback(obs["base"], obs["eef"], targets[i], self.gains)
                    a_pos, a_rot = ff_pos + FEEDBACK_GAIN * fb_pos, ff_rot + FEEDBACK_GAIN * fb_rot
                    sent = True
                else:
                    fb_pos, fb_rot = arm_feedback(obs["base"], obs["eef"], goal, self.gains)
                    a_pos, a_rot = CATCHUP_GAIN * fb_pos, CATCHUP_GAIN * fb_rot
                    diag.catchup += 1
                action = action_vector(arm_pos=np.clip(a_pos, -1, 1), arm_rot=np.clip(a_rot, -1, 1),
                                       gripper=grippers[i], mode=ARM_MODE)
            action[10] = self.gains.torso_command(dz, ARM_MODE)
            self.act(action)
            obs = self.world.observe()
            err = pose_error(obs["eef"], goal)
            # The last frame has no recorded pose after it: its demo action, once sent, finishes it.
            last = feedforward and i + 1 >= len(targets)
            if err[0] < TRACK_TOL or last:
                if not last:
                    diag.advance(err)
                i += 1
                sent = False
        samples = self.progress.get("door_samples") if door_watch is not None else None
        self.progress = None
        out = {"phase": "track", "kind": step.kind, "steps": self.steps - start, "frames": len(targets),
               "base_mode_steps": base_frames, **diag.summary(), **ref_log}
        if door_watch is not None:
            out.update(door_samples=samples + [self.door_sample(door_watch, len(targets) - 1)])
        if align_log is not None:
            out["align"] = align_log
        if base_frames:
            out.update(self.frame.summary(frame_since))
        if step.kind == PICK:
            out["holding_after"] = world_holding(self.world)
        return out

    def door_transforms(self, source, step, reference):
        """(per-frame transforms, log) keeping a door step's hand on this door's handle as it swings,
        or (None, log) without the source's measured joint track or a matched door here."""
        if reference[0] != "door" or not source.door:
            return None, {}
        q_track = source.door.get("q_track")
        doors = getattr(self.world, "doors", None)
        door, _ = match_door(source.door, doors(reference[1]) if doors is not None else [])
        if q_track is None or door is None or "axis" not in door or "axis" not in source.door:
            return None, {"door_track": False}
        q_track = np.asarray(q_track, dtype=float)
        k = np.clip(np.arange(step.start, step.end) - int(source.door.get("q_track_start", source.start)),
                    0, len(q_track) - 1)
        transforms, q_here = door_track_transforms(source.door, door, q_track[k], door["q"])
        return transforms, {"door_track": True, "_watch": (door.get("qpos_adr"), [float(v) for v in q_here]),
                            "door_q": [round(float(q_here[0]), 4), round(float(q_here[-1]), 4)],
                            "source_door_q": [round(float(q_track[k[0]]), 4), round(float(q_track[k[-1]]), 4)]}

    def source_stance(self, source, step):
        """(x, y, yaw) of the source base in its handle frame when the source closes on the handle,
        the source door's hinge side, and the source base's height above its handle then (m);
        None without a measured source door."""
        src = source.door
        if not src or "frame" not in src:
            return None
        frames = range(step.start, step.end)
        close = next((f for f in frames if float(source.gripper[source.at(f)]) >= 0.5), step.start)
        q = float(src.get("q", 0.0))
        track = src.get("q_track")
        if track is not None:
            k = int(np.clip(close - int(src.get("q_track_start", source.start)), 0, len(track) - 1))
            q = float(track[k])
        if "axis" not in src:
            q = 0.0
        handle = door_handle_frame(src, q)
        base = source.base[source.at(close)]
        rel = inverse(yaw_frame(handle)) @ yaw_frame(base)
        return ((float(rel[0, 3]), float(rel[1, 3]), yaw_of(rel[:3, :3])), int(src.get("side", 0)),
                float(base[2, 3] - handle[2, 3]))

    def raise_torso(self, z_goal):
        """Move the torso until the robot base stands at height ``z_goal``, the hand held still
        relative to the base. A log; empty when the robot has no torso the probe could move."""
        obs = self.world.observe()
        dz = float(z_goal) - float(obs["base"][2, 3])
        log = {"dz": round(dz, 4)}
        mode = self.gains.torso_mode
        if self.gains.torso_command(dz, mode) == 0.0:
            return {**log, "steps": 0}
        self.cap += DOOR_TORSO_STEPS
        best, stall, n = abs(dz), 0, 0
        for n in range(1, DOOR_TORSO_STEPS + 1):
            cmd = self.gains.torso_command(dz, mode)
            if cmd == 0.0:
                break
            if mode == BASE_MODE:
                self.base_act(obs, obs["mobile"], GRIPPER_OPEN, torso=cmd)
            else:
                action = arm_command(obs["base"], obs["eef"], obs["eef"], self.gains, GRIPPER_OPEN)
                action[10] = cmd
                self.act(action)
            obs = self.world.observe()
            dz = float(z_goal) - float(obs["base"][2, 3])
            if abs(dz) < best - 0.002:
                best, stall = abs(dz), 0
            else:
                stall += 1
                if stall >= DOOR_TORSO_STALL:
                    break
        return {**log, "left": round(dz, 4), "steps": n}

    def door_q(self, door):
        joint_q = getattr(self.world, "joint_q", None)
        if joint_q is None or door.get("qpos_adr") is None:
            return float(door["q"])
        return float(joint_q(door["qpos_adr"]))

    def scripted_door_stage(self, source, step, reference):
        """Open every door the stage's predicate checks: stand where the source stood relative to
        its handle (mirrored for a door hinged on the other side), grasp this door's handle bar from
        the front, pull it along its own arc, release; up to ``DOOR_CYCLES`` times per door."""
        self.doors_scripted = True
        start = self.steps
        doors_of = getattr(self.world, "doors", None)
        try:
            doors = doors_of(reference[1], predicate_joints=True) if doors_of is not None else []
        except TypeError:   # worlds whose doors() knows no predicate joints
            doors = doors_of(reference[1]) if doors_of is not None else []
        log = {"phase": "track", "kind": step.kind, "door_script": True, "doors": []}
        self.progress = {**log, "_start": start}
        stance = self.source_stance(source, step)
        self.progress["_door_objs"] = doors
        fractions = lambda: {str(d.get("joint", d["role"])): round(  # noqa: E731
            door_open_fraction(d, self.door_q(d)), 4) for d in doors}
        log["fractions_start"] = fractions()
        if not any(door_open_fraction(d, self.door_q(d)) < DOOR_OPEN_DONE for d in doors):
            log["door_script"] = "nothing_to_open"
        for pass_index in range(DOOR_PASSES):
            here = self.world.observe()["base"][:3, 3]
            todo = [d for d in doors if door_open_fraction(d, self.door_q(d)) < DOOR_OPEN_DONE]
            todo.sort(key=lambda d: float(np.linalg.norm(np.asarray(d["frame"])[:2, 3] - here[:2])))
            for door in todo:
                self.open_door(door, stance, log, pass_index, fractions)
        log["fractions_end"] = fractions()
        self.progress = None
        return {**log, "steps": self.steps - start}

    def open_door(self, door, stance, log, pass_index, fractions):
        """Up to ``DOOR_CYCLES`` of stance, grasp, pull and release on one door."""
        rec = {"joint": door.get("joint", door["role"]), "pass": pass_index, "type": door["type"],
               "radius": round(door["radius"], 4), "bar": door.get("bar") is not None, "cycles": []}
        log["doors"].append(rec)
        self.progress["doors"] = log["doors"]
        rec["fraction_start"] = round(door_open_fraction(door, self.door_q(door)), 4)
        for _ in range(DOOR_CYCLES):
            q0 = self.door_q(door)
            if door_open_fraction(door, q0) >= DOOR_OPEN_DONE:
                break
            self.cap += DOOR_CYCLE_STEPS
            cyc = {"q_start": round(q0, 4), "fractions": fractions()}
            rec["cycles"].append(cyc)
            obs = self.world.observe()
            axes = getattr(self.world, "gripper_axes", None)
            approach, closing, pads = axes() if axes is not None else ((0, 0, 1), (0, 1, 0), (0, 0, 0))
            if self.align_base and stance is not None:
                rel, src_side = stance[:2]
                mirror = bool(src_side and door.get("side") and src_side != door["side"])
                planned = handle_grasp(door, q0, approach, closing, pads, obs["eef"][:3, :3], obs["eef"][2, 3])
                where, cyc["stance_plan"] = door_pull_stance(door, q0, door_goal_q(door, DOOR_OPEN_GOAL),
                                                             planned[:3, 3], door_stance(door, q0, rel, mirror))
                goal = align_goal(np.eye(4), where, obs["base"], obs["mobile"])
                cyc["mirror"] = mirror
                cyc["align"] = self.align(goal)
                obs = self.world.observe()
            q0 = self.door_q(door)
            if stance is not None and len(stance) > 2:   # the base as high below this handle as the source's
                cyc["torso"] = self.raise_torso(door_handle_frame(door, q0)[2, 3] + stance[2])
                obs = self.world.observe()
            if self.around_edge(door, q0, -1, (1, 0)):   # the hand is behind this open door
                cyc["around_edge"] = "in"
                obs = self.world.observe()
            grasp = handle_grasp(door, q0, approach, closing, pads, obs["eef"][:3, :3], obs["eef"][2, 3])
            out = door_handle_frame(door, q0)[:3, 0]
            pre = grasp.copy()
            pre[:3, 3] += DOOR_PRE * out
            self.progress["_target"] = pre
            self.move_to(pre, GRIPPER_OPEN)
            self.progress["_target"] = grasp
            self.move_to(grasp, GRIPPER_OPEN)
            eef = self.world.observe()["eef"]
            pos, rot = pose_error(eef, grasp)
            cyc["grasp_error"] = [round(pos, 4), round(rot, 4)]
            if pos >= TRACK_TOL:
                contacts = getattr(self.world, "robot_contacts", None)
                if contacts is not None:
                    cyc["grasp_contacts"] = contacts()
            self.hold_gripper(GRIPPER_CLOSE, GRASP_CLOSE_STEPS)
            eef = self.world.observe()["eef"]
            q_grip = self.door_q(door)
            in_door = inverse(door_motion(door, q_grip)) @ eef   # the closed hand, fixed to the door
            slip = DOOR_SLIP if door["type"] == "hinge" else DOOR_SLIP_SLIDE
            step_q = DOOR_PULL_STEP if door["type"] == "hinge" else DOOR_PULL_STEP_SLIDE
            q_goal = door_goal_q(door, DOOR_OPEN_GOAL)
            sign = 1.0 if q_goal >= q_grip else -1.0
            q_wanted, last, stop, ahead = q_grip, False, "goal", 0
            cyc["grip"] = [self.grip_sample(door, pads, q_wanted)]
            while not last:
                q_next, last = next_pull_q(q_wanted, self.door_q(door), q_goal, step_q)
                ahead += int(sign * (self.door_q(door) - q_wanted) > 0)
                target = door_motion(door, q_next) @ in_door
                rel = inverse(self.world.observe()["base"]) @ target
                if rel[0, 3] < DOOR_REACH_MIN or math.hypot(rel[0, 3], rel[1, 3]) > DOOR_REACH_MAX:
                    stop = "reach"
                    break
                q_wanted = q_next
                self.progress["_target"] = target
                self.move_to(target, GRIPPER_CLOSE, pos_step=DOOR_PULL_POS_STEP, rot_step=DOOR_PULL_ROT_STEP)
                slipped = sign * (q_wanted - self.door_q(door)) > slip   # the door trails the hand
                if len(cyc["grip"]) <= DOOR_GRIP_TRACE or slipped:
                    cyc["grip"].append(self.grip_sample(door, pads, q_wanted, target))
                if slipped:
                    stop = "slip"
                    break
            cyc.update(stop=stop, q_wanted=round(float(q_wanted), 4), q_end=round(self.door_q(door), 4),
                       door_ahead_steps=ahead)
            if stop == "slip":   # has the bar left the fingers, or does the door not move with the hand?
                obs = self.world.observe()
                centre, b, half = door_bar(door, self.door_q(door))
                pad = obs["eef"][:3, :3] @ np.asarray(pads, dtype=float) + obs["eef"][:3, 3]
                t = float(np.clip((pad - centre) @ b, -half, half))
                cyc["bar_distance"] = round(float(np.linalg.norm(centre + t * b - pad)), 4)
                contacts = getattr(self.world, "robot_contacts", None)
                if contacts is not None:
                    cyc["slip_contacts"] = contacts()
            self.hold_gripper(GRIPPER_OPEN, RELEASE_OPEN_STEPS)
            obs = self.world.observe()
            back = obs["eef"].copy()
            back[:3, 3] += DOOR_RETREAT * door_handle_frame(door, self.door_q(door))[:3, 0]
            self.progress["_target"] = back
            self.move_to(back, GRIPPER_OPEN)
        if rec["cycles"] and self.around_edge(door, self.door_q(door), 1, (0, 1)):
            rec["around_edge"] = "out"
        rec["fraction_end"] = round(door_open_fraction(door, self.door_q(door)), 4)

    def grip_sample(self, door, pads, q_wanted, target=None):
        """[wanted q, door q, pad offset from the bar (``pad_bar_offset``), finger opening, what each
        finger touches, the rest of the robot's contacts, what the door touches, {"track": the hand's
        [position, rotation] error from ``target``, or None}] of the hand on the door now."""
        obs = self.world.observe()
        q = self.door_q(door)
        out = [round(float(q_wanted), 4), round(q, 4), pad_bar_offset(door, q, obs["eef"], pads)]
        state = getattr(self.world, "grip_state", None)
        if state is not None:
            try:
                got = state()
                out += [got.get("width"), got.get("left"), got.get("right")]
            except Exception as exc:   # keep the sample, say why the grip was not read
                out.append(f"{type(exc).__name__}: {exc}"[:120])
        contacts = getattr(self.world, "robot_contacts", None)
        if contacts is not None:
            out.append({k: v for k, v in contacts().items() if "finger" not in k.split(">")[0]})
        touch = getattr(self.world, "door_touch", None)
        if touch is not None and door.get("joint") is not None:
            try:
                out.append(touch(door["joint"]))
            except Exception as exc:   # keep the sample, say why the door was not read
                out.append(f"{type(exc).__name__}: {exc}"[:120])
        track = None
        if target is not None:
            pos, rot = pose_error(obs["eef"], target)
            track = [round(float(pos), 4), round(float(rot), 4)]
        out.append({"track": track})
        return out

    def around_edge(self, door, q, side, order):
        """When the hand is on ``side`` of the door opened to ``q``, take it around the door's free
        edge through the route's points in ``order`` (0 outer, 1 inner), keeping its orientation
        and the gripper open. True if it went."""
        eef = self.world.observe()["eef"]
        route = door_edge_route(door, q, eef[:3, 3])
        if route is None or route[2] != side:
            return False
        self.cap += DOOR_EDGE_STEPS
        for i in order:
            target = eef.copy()
            target[:3, 3] = route[i]
            self.progress["_target"] = target
            self.move_to(target, GRIPPER_OPEN)
        return True

    def door_sample(self, watch, i):
        """[frame, wanted joint value, actual joint value] of the door a door step swings."""
        adr, q_here = watch
        joint_q = getattr(self.world, "joint_q", None)
        actual = None if adr is None or joint_q is None else round(float(joint_q(adr)), 4)
        return [int(i), round(float(q_here[min(int(i), len(q_here) - 1)]), 4), actual]

    def ensure_drawer_open_for_pick(self, name):
        """If ``name`` sits inside a partially open slide drawer, pull the drawer open to
        ``DRAWER_PICK_GOAL`` so the object clears the counter overhang before picking.

        Returns a log dict when the drawer was pulled (leaving the base standing clear in front
        of the open drawer, facing the tool), or None when no partially open drawer holds ``name``.
        """
        doors_fn = getattr(self.world, "doors", None)
        if doors_fn is None:
            return None
        try:
            doors = doors_fn("drawer")
        except Exception:
            return None
        slides = [d for d in (doors or []) if d.get("type") == "slide"]
        if not slides:
            return None
        obs = self.world.observe()
        if name not in obs["objects"]:
            return None
        obj_p = obs["objects"][name][:3, 3]
        drawer, best_d = None, float("inf")
        for d in slides:
            q0 = self.door_q(d)
            if door_open_fraction(d, q0) >= DRAWER_PICK_TRIGGER:
                continue
            h0 = door_bar(d, q0)[0]
            hc = door_bar(d, 0.0)[0]
            if abs(float(obj_p[2] - h0[2])) > 0.25:
                continue
            dist = min(math.hypot(float(obj_p[0] - hc[0]), float(obj_p[1] - hc[1])),
                       math.hypot(float(obj_p[0] - h0[0]), float(obj_p[1] - h0[1])))
            if dist <= 0.65 and dist < best_d:
                drawer, best_d = d, dist
        if drawer is None:
            return None
        q0 = self.door_q(drawer)
        frac0 = door_open_fraction(drawer, q0)
        q_goal = door_goal_q(drawer, DRAWER_PICK_GOAL)
        p_goal = door_bar(drawer, q_goal)[0]
        out = door_handle_frame(drawer, q0)[:3, 0]
        out_xy = np.array([out[0], out[1], 0.0], dtype=float)
        nout = float(np.linalg.norm(out_xy))
        if nout < 1e-6:
            return None
        out_xy /= nout
        axes_fn = getattr(self.world, "gripper_axes", None)
        approach, closing, pads = axes_fn() if axes_fn is not None else ((0, 0, 1), (0, 1, 0), (0, 0, 0))
        log = {"joint": drawer.get("joint", drawer["role"]), "fraction_start": round(frac0, 4), "cycles": []}
        self.progress = {"phase": "track", "kind": PICK, "drawer_open": log, "_start": self.steps}
        if self.align_base:
            where = pose([p_goal[0] + DRAWER_PICK_STANDOFF * out_xy[0],
                          p_goal[1] + DRAWER_PICK_STANDOFF * out_xy[1], obs["base"][2, 3]],
                         rot_z(math.atan2(-out_xy[1], -out_xy[0])))
            log["align"] = self._compact_align(self.align(align_goal(np.eye(4), where, obs["base"], obs["mobile"])))
            obs = self.world.observe()
        for _ in range(DRAWER_PICK_CYCLES):
            q0 = self.door_q(drawer)
            if door_open_fraction(drawer, q0) >= DRAWER_PICK_TRIGGER:
                break
            self.cap += DOOR_CYCLE_STEPS
            obs = self.world.observe()
            grasp = handle_grasp(drawer, q0, approach, closing, pads, obs["eef"][:3, :3], obs["eef"][2, 3])
            pre = grasp.copy()
            pre[:3, 3] += DOOR_PRE * out
            self.progress["_target"] = pre
            self.move_to(pre, GRIPPER_OPEN)
            self.progress["_target"] = grasp
            self.move_to(grasp, GRIPPER_OPEN)
            self.hold_gripper(GRIPPER_CLOSE, GRASP_CLOSE_STEPS)
            eef = self.world.observe()["eef"]
            q_grip = self.door_q(drawer)
            in_door = inverse(door_motion(drawer, q_grip)) @ eef
            sign = 1.0 if q_goal >= q_grip else -1.0
            q_wanted, last, stop = q_grip, False, "goal"
            while not last:
                q_next, last = next_pull_q(q_wanted, self.door_q(drawer), q_goal, DOOR_PULL_STEP_SLIDE)
                target = door_motion(drawer, q_next) @ in_door
                rel = inverse(self.world.observe()["base"]) @ target
                if rel[0, 3] < DOOR_REACH_MIN or math.hypot(rel[0, 3], rel[1, 3]) > DOOR_REACH_MAX:
                    stop = "reach"
                    break
                q_wanted = q_next
                self.progress["_target"] = target
                self.move_to(target, GRIPPER_CLOSE, pos_step=DOOR_PULL_POS_STEP, rot_step=DOOR_PULL_ROT_STEP)
                if sign * (q_wanted - self.door_q(drawer)) > DOOR_SLIP_SLIDE:
                    stop = "slip"
                    break
            log["cycles"].append({"q_start": round(q_grip, 4), "q_end": round(self.door_q(drawer), 4), "stop": stop})
            self.hold_gripper(GRIPPER_OPEN, RELEASE_OPEN_STEPS)
            obs = self.world.observe()
            back = obs["eef"].copy()
            back[:3, 3] += DOOR_RETREAT * out
            self.progress["_target"] = back
            self.move_to(back, GRIPPER_OPEN)
            up = self.world.observe()["eef"].copy()
            up[2, 3] += 0.15
            self.progress["_target"] = up
            self.move_to(up, GRIPPER_OPEN)
        log["fraction_end"] = round(door_open_fraction(drawer, self.door_q(drawer)), 4)
        # If the slid-out tool sits off to one side of the drawer, shift laterally clear of the open front.
        if self.align_base:
            obs = self.world.observe()
            if name in obs["objects"]:
                rel = inverse(obs["base"]) @ obs["objects"][name]
                if abs(float(rel[1, 3])) > 0.20 or float(rel[0, 3]) > 0.72:
                    p_now = door_bar(drawer, self.door_q(drawer))[0]
                    lat = np.array([-out_xy[1], out_xy[0]], dtype=float)
                    obj_xy = obs["objects"][name][:2, 3]
                    shift_lat = float((obj_xy - p_now[:2]) @ lat)
                    stand = p_now[:2] + DRAWER_PICK_STANDOFF * out_xy[:2] + shift_lat * lat
                    where = pose([stand[0], stand[1], obs["base"][2, 3]],
                                 rot_z(math.atan2(-out_xy[1], -out_xy[0])))
                    log["tool_align"] = self._compact_align(
                        self.align(align_goal(np.eye(4), where, obs["base"], obs["mobile"])))
        self.progress = None
        return log

    def plan_grasp(self, name):
        """``grasp_plan`` (or ``geom_grasp_plan`` when the box is too wide) for the object ``name``."""
        box, axes = getattr(self.world, "object_box", None), getattr(self.world, "gripper_axes", None)
        if box is None or axes is None:
            return None
        got = box(name)
        if got is None:
            return None
        approach, closing, pads = axes()
        obs = self.world.observe()
        corners = box_corners(*got)
        plan = grasp_plan(corners, approach, closing, pads, obs["eef"][:3, :3])
        if isinstance(plan, dict) and "too_wide" in plan:
            pts_fn = getattr(self.world, "object_points", None)
            if pts_fn is not None:
                try:
                    pts = pts_fn(name)
                except Exception as exc:
                    plan = {**plan, "geom_error": f"{type(exc).__name__}: {exc}"[:200]}
                    pts = None
                if pts is not None and len(pts) > 0:
                    gplan = geom_grasp_plan(pts, approach, closing, pads, obs["eef"][:3, :3], base=obs["base"])
                    if gplan is not None:
                        plan = {**gplan, "bbox_width": plan["too_wide"]}
                    else:
                        plan = {**plan, "geom_grasp": "none"}
        ceiling = getattr(self.world, "ceiling", None)
        if plan is not None and "grasp" in plan and ceiling is not None:
            c_pts = ceiling_points(plan)
            if plan.get("approach_tilt", 0.0) > 0.0 and plan.get("approach_dir") is not None:
                ad = np.asarray(plan["approach_dir"], dtype=float)
                shift = np.array([-0.14 * ad[0], -0.14 * ad[1], 0.0])
                c_pts = [np.asarray(p, dtype=float) + shift for p in c_pts]
            try:
                hit = ceiling(name, c_pts, GRASP_HEADROOM_PROBE)
            except Exception as exc:   # keep the grasp, say why the check did not run
                plan["ceiling_error"] = f"{type(exc).__name__}: {exc}"[:200]
                hit = None
            headroom = None if hit is None else {"body": hit[0], "clearance": round(float(hit[1]), 4)}
            front_log = None
            if hit is not None and GRASP_FRONT_MIN_HEADROOM <= float(hit[1]) < GRASP_FRONT_HEADROOM:
                # A shelf over the object: come in from the front if the way in is clear.
                front = front_grasp_plan(corners, approach, closing, pads, obs["eef"][:3, :3], obs["base"])
                front_log = self.front_way_in(name, front)
                if front_log is None:
                    return {**front, "headroom": headroom}
            need_ceil = (_place_ceil_margin(plan["grasp"][:3, :3], approach)
                         if plan.get("approach_tilt", 0.0) > 0.0 else GRASP_CEILING)
            if hit is not None and float(hit[1]) < need_ceil:   # a shelf, a counter over a drawer:
                # the hand cannot come down from above
                out = {"blocked": hit[0], "clearance": round(float(hit[1]), 4), "width": plan["width"]}
                if plan.get("grasp_source"):
                    out["grasp_source"] = plan["grasp_source"]
                return {**out, "front": front_log} if front_log is not None else out
            # What is over the object farther up (a fridge shelf, a cabinet top), or None: free to the probe.
            plan["headroom"] = headroom
            if front_log is not None:
                plan["front"] = front_log
        return plan

    def pick_stance(self, name):
        """Drive the base to a stance for a front grasp on ``name``: the robot base
        ``PICK_STANCE_R`` from the object, facing it, with a clear corridor between them (rays at
        the pads' height across the hand's breadth, and over them for the forearm) and room for the
        base box. Of those, the one the base reaches with the least driving. A log; ``moved`` if it
        drove."""
        box, ray = getattr(self.world, "object_box", None), getattr(self.world, "ray_hit", None)
        if box is None or ray is None:
            return {"skipped": "no_rays"}
        got = box(name)
        if got is None:
            return {"skipped": "no_box"}
        corners = box_corners(*got)
        top, bottom = float(corners[:, 2].max()), float(corners[:, 2].min())
        centre = corners.mean(axis=0)
        pad = np.array([centre[0], centre[1], max((top + bottom) / 2, bottom + GRASP_FRONT_FLOOR)])
        obs = self.world.observe()
        here = obs["base"][:3, 3]
        yaw0 = math.atan2(here[1] - pad[1], here[0] - pad[0])   # from the object toward the robot now
        grid, shape = None, None
        obstacles = getattr(self.world, "obstacles", None)
        tried, clear_rays, best = 0, 0, None
        cands = []
        n = int(round(PICK_STANCE_SPREAD / PICK_STANCE_YAW_STEP))
        radii = np.arange(PICK_STANCE_R[0], PICK_STANCE_R[1] + 1e-9, PICK_STANCE_R_STEP)
        for k in range(-n, n + 1):
            yaw = yaw0 + k * PICK_STANCE_YAW_STEP
            out = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            side = np.array([-out[1], out[0], 0.0])
            for r in radii:
                where = pose([pad[0] + r * out[0], pad[1] + r * out[1], here[2]], rot_z(yaw + math.pi))
                cands.append((k, float(r), where, out, side))
        if obstacles is not None:
            shape_of = getattr(self.world, "base_shape", None)
            shape = shape_of() if shape_of is not None else bp.BaseShape()
            start = np.asarray(obs["mobile"][:2], dtype=float)
            kept, thin = [], []
            for nm, poly in obstacles():
                if not bp.point_in_polygon(start, poly):
                    kept.append(poly)
                    thin.append("door" in str(nm).lower())
            goals = [align_goal(np.eye(4), c[2], obs["base"], obs["mobile"]) for c in cands]
            if kept:
                grid = bp.NavGrid(kept, extra_points=[start] + [g[:2] for g in goals], thin=thin, shape=shape)
        else:
            goals = [align_goal(np.eye(4), c[2], obs["base"], obs["mobile"]) for c in cands]
        for (k, r, where, out, side), goal in zip(cands, goals):
            tried += 1
            if grid is not None and grid.clearance(goal) < PICK_STANCE_GAP:
                continue
            length = r - PICK_STANCE_SHORT
            starts = [pad, pad + PICK_STANCE_HAND * side, pad - PICK_STANCE_HAND * side,
                      pad + np.array([0.0, 0.0, PICK_STANCE_FOREARM])]
            try:
                if ray(name, starts, out, length) is not None:
                    continue
            except Exception as exc:
                return {"skipped": f"ray_error: {type(exc).__name__}: {exc}"[:200]}
            clear_rays += 1
            drive = math.hypot(goal[0] - obs["mobile"][0], goal[1] - obs["mobile"][1]) \
                + 0.2 * abs(wrap(goal[2] - obs["mobile"][2]))
            key = (round(drive, 6), abs(r - sum(PICK_STANCE_R) / 2))
            if best is None or key < best[0]:
                best = (key, goal, k, r, math.atan2(out[1], out[0]))
        log = {"tried": tried, "clear": clear_rays}
        if best is None:
            return {**log, "skipped": "none_clear"}
        _, goal, k, r, direction = best
        log.update({"turn": round(k * PICK_STANCE_YAW_STEP, 3), "distance": round(r, 3),
                    "direction": round(direction, 3), "goal": [round(float(v), 4) for v in goal]})
        aligned = self.align(goal)
        log["align"] = {key: aligned[key] for key in ("offset", "yaw_offset", "skipped", "plan", "reached")
                        if key in aligned}
        log["moved"] = "skipped" not in aligned or aligned["skipped"] != "goal_blocked"
        if aligned.get("skipped") == "aligned":
            log["moved"] = False
        return log

    def front_way_in(self, name, front):
        """None if the front grasp ``front`` can be used: it fits, and nothing stands between its
        entry and the object; else why not."""
        if front is None or "grasp" not in front:
            return front or "no_box"
        ray = getattr(self.world, "ray_hit", None)
        if ray is None:
            return None
        back = -np.array([math.cos(front["approach_yaw"]), math.sin(front["approach_yaw"]), 0.0])
        try:
            hit = ray(name, front_path_points(front), back, front["entry_distance"])
        except Exception as exc:   # cannot check the way in: do not go in blind
            return {"ray_error": f"{type(exc).__name__}: {exc}"[:200]}
        if hit is not None:
            return {"blocked": hit[0], "distance": round(float(hit[1]), 4)}
        return None

    def scripted_pick(self, plan, step, ref_log, align_log):
        """Top-down grasp from ``grasp_plan``: above the box, down, close, lift."""
        self.cap += GRASP_STEPS
        start = self.steps
        info = {"grasp": "scripted", **{k: v for k, v in plan.items() if k not in ("grasp", "above")}, **ref_log}
        if align_log is not None:
            info["align"] = align_log
        above = plan["above"].copy()
        lift = GRASP_LIFT
        if plan.get("top") is not None and plan.get("bottom") is not None:
            if float(plan["top"]) - float(plan["bottom"]) >= GEOM_GRASP_TILT_MIN_HEIGHT:
                lift = min(lift, 0.08)
        axes_fn = getattr(self.world, "gripper_axes", None)
        pick_approach = axes_fn()[0] if axes_fn is not None else None
        ceil_margin = _place_ceil_margin(plan["grasp"][:3, :3], pick_approach)
        hr = plan.get("headroom")
        if isinstance(hr, dict) and hr.get("clearance") is not None:
            max_dz = max(0.04, float(hr["clearance"]) - ceil_margin)
            above[2, 3] = min(above[2, 3], plan["grasp"][2, 3] + max_dz)
            lift = min(lift, max_dz)
        self.progress = {"phase": "track", "kind": PICK, "frames": step.end - step.start, "_start": start,
                         "_target": above, **info}
        self.move_to(above, GRIPPER_OPEN)
        self.progress["_target"] = plan["grasp"]
        self.move_to(plan["grasp"], GRIPPER_OPEN)
        eef = self.world.observe()["eef"]
        pos, rot = pose_error(eef, plan["grasp"])
        info["grasp_error"] = [round(pos, 4), round(rot, 4)]
        if pos >= TRACK_TOL:   # short of the grasp: which way, and what the robot is touching
            info["grasp_offset"] = [round(float(v), 4) for v in eef[:3, 3] - plan["grasp"][:3, 3]]
            contacts = getattr(self.world, "robot_contacts", None)
            if contacts is not None:
                info["grasp_contacts"] = contacts()
        self.progress.update(grasp_error=info["grasp_error"])
        self.hold_gripper(GRIPPER_CLOSE, GRASP_CLOSE_STEPS)
        up = self.world.observe()["eef"].copy()
        up[2, 3] += lift
        self.progress["_target"] = up
        self.move_to(up, GRIPPER_CLOSE)
        self.progress = None
        return {"phase": "track", "kind": PICK, "steps": self.steps - start, "frames": step.end - step.start,
                **info, "holding_after": world_holding(self.world)}

    def front_pick(self, plan, step, ref_log, align_log):
        """Grasp from the front (``front_grasp_plan``): to the entry, straight in, close, lift a
        little, straight back out."""
        self.cap += GRASP_STEPS
        start = self.steps
        info = {"grasp": "front", **{k: v for k, v in plan.items() if k not in ("grasp", "entry", "mode")}, **ref_log}
        if align_log is not None:
            info["align"] = align_log
        self.progress = {"phase": "track", "kind": PICK, "frames": step.end - step.start, "_start": start,
                         "_target": plan["entry"], **info}
        self.move_to(plan["entry"], GRIPPER_OPEN)
        eef = self.world.observe()["eef"]
        info["entry_error"] = [round(v, 4) for v in pose_error(eef, plan["entry"])]
        self.progress["_target"] = plan["grasp"]
        self.move_to(plan["grasp"], GRIPPER_OPEN)
        eef = self.world.observe()["eef"]
        pos, rot = pose_error(eef, plan["grasp"])
        info["grasp_error"] = [round(pos, 4), round(rot, 4)]
        if pos >= TRACK_TOL:   # short of the grasp: which way, and what the robot is touching
            info["grasp_offset"] = [round(float(v), 4) for v in eef[:3, 3] - plan["grasp"][:3, 3]]
            contacts = getattr(self.world, "robot_contacts", None)
            if contacts is not None:
                info["grasp_contacts"] = contacts()
        self.progress.update(grasp_error=info["grasp_error"])
        self.hold_gripper(GRIPPER_CLOSE, GRASP_CLOSE_STEPS)
        up = self.world.observe()["eef"].copy()
        up[2, 3] += GRASP_FRONT_LIFT
        self.progress["_target"] = up
        self.move_to(up, GRIPPER_CLOSE)
        out = up.copy()
        out[:3, 3] = plan["entry"][:3, 3] + (up[:3, 3] - plan["grasp"][:3, 3])
        self.progress["_target"] = out
        self.move_to(out, GRIPPER_CLOSE)
        self.progress = None
        return {"phase": "track", "kind": PICK, "steps": self.steps - start, "frames": step.end - step.start,
                **info, "holding_after": world_holding(self.world)}

    @staticmethod
    def _place_in_reach(obs, target_xy, recep_top, *, tight=True):
        rel = inverse(obs["base"]) @ pose([float(target_xy[0]), float(target_xy[1]), float(recep_top)], np.eye(3))
        rx, ry = float(rel[0, 3]), float(rel[1, 3])
        dist = math.hypot(rx, ry)
        ang = abs(math.atan2(ry, rx)) if dist > 1e-6 else 0.0
        if tight:
            ok = (PLACE_REACH_MIN_X <= rx and dist <= PLACE_REACH_MAX
                  and abs(ry) <= PLACE_REACH_MAX_Y and ang <= PLACE_REACH_MAX_ANGLE)
        else:
            ok = 0.20 <= rx and dist <= 0.85 and abs(ry) <= 0.45
        return ok, [round(rx, 4), round(ry, 4)]

    @staticmethod
    def _compact_align(aligned):
        keys = ("offset", "yaw_offset", "skipped", "plan", "reached", "final_distance", "goal_shift")
        return {k: aligned[k] for k in keys if k in aligned}

    def place_stance(self, receptacle, target_xy, recep_top):
        """Ensure the base stands in reach of ``target_xy`` on ``receptacle`` before lowering.

        Skips driving when already comfortably in reach; otherwise tries ``world.navigation_goal``
        (which faces the receptacle's fixture) and falls back to a free-stance ring around the
        receptacle when that goal is missing, blocked, or still out of reach.
        """
        obs = self.world.observe()
        ok, rel = self._place_in_reach(obs, target_xy, recep_top, tight=True)
        if ok:
            return {"skipped": "in_reach", "rel": rel}
        if not self.align_base:
            return {"skipped": "align_off", "rel": rel}
        # Before driving, pull an extended arm back into a compact carry reach.
        eef_rel = inverse(obs["base"]) @ obs["eef"]
        reach = math.hypot(float(eef_rel[0, 3]), float(eef_rel[1, 3]))
        tucked = 0.0
        if reach > PLACE_TUCK_TRIGGER:
            pull = min(PLACE_TUCK_MAX, reach - PLACE_TUCK_DIST)
            tuck = obs["eef"].copy()
            tuck[:3, 3] += toward_base(obs) * pull
            self.progress["_target"] = tuck
            self.move_to(tuck, GRIPPER_CLOSE)
            tucked = round(pull, 4)
            obs = self.world.observe()
        nav_fn = getattr(self.world, "navigation_goal", None)
        nav_goal = nav_fn(("object", receptacle)) if nav_fn is not None else None
        nav_log = None
        if nav_goal is not None:
            al = self.align(nav_goal)
            nav_log = self._compact_align(al)
            obs = self.world.observe()
            ok2, rel2 = self._place_in_reach(obs, target_xy, recep_top, tight=False)
            if ok2 and al.get("skipped") != "goal_blocked":
                return {"method": "nav_goal", "rel": rel2, "tucked": tucked, "align": nav_log}
        # Fallback: search a ring of stances facing the receptacle, checking base clearance and rays.
        here = obs["base"][:3, 3]
        cands = []
        n_ang = int(round(2 * math.pi / PLACE_STANCE_YAW_STEP))
        for k in range(n_ang):
            yaw = k * PLACE_STANCE_YAW_STEP
            out = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            for r in PLACE_STANCE_R:
                where = pose([float(target_xy[0]) + r * out[0], float(target_xy[1]) + r * out[1], float(here[2])],
                             rot_z(yaw + math.pi))
                cands.append((r, out, where))
        goals = [align_goal(np.eye(4), c[2], obs["base"], obs["mobile"]) for c in cands]
        grid = None
        obstacles = getattr(self.world, "obstacles", None)
        if obstacles is not None:
            shape_of = getattr(self.world, "base_shape", None)
            shape = shape_of() if shape_of is not None else bp.BaseShape()
            start = np.asarray(obs["mobile"][:2], dtype=float)
            kept, thin = [], []
            for nm, poly in obstacles():
                if not bp.point_in_polygon(start, poly):
                    kept.append(poly)
                    thin.append("door" in str(nm).lower())
            if kept:
                grid = bp.NavGrid(kept, extra_points=[start] + [g[:2] for g in goals], thin=thin, shape=shape)
        ray = getattr(self.world, "ray_hit", None)
        ray_pt = np.array([float(target_xy[0]), float(target_xy[1]), float(recep_top) + PLACE_ABOVE])
        tried, clear_base, clear_ray, best = 0, 0, 0, None
        for (r, out, _), goal in zip(cands, goals):
            tried += 1
            if grid is not None and grid.clearance(goal) < bp.HARD_GAP:
                continue
            clear_base += 1
            r_clear = True
            if ray is not None:
                try:
                    r_clear = ray(receptacle, [ray_pt], out, max(0.05, r - PICK_STANCE_SHORT)) is None
                except Exception:
                    r_clear = True
            if r_clear:
                clear_ray += 1
            drive = math.hypot(goal[0] - obs["mobile"][0], goal[1] - obs["mobile"][1]) \
                + 0.2 * abs(wrap(goal[2] - obs["mobile"][2]))
            key = (0 if r_clear else 1, round(drive, 6), abs(r - PLACE_STANCE_R[1]))
            if best is None or key < best[0]:
                best = (key, goal, r, r_clear)
        if best is None:
            return {"method": "ring", "skipped": "none_clear", "tried": tried, "clear": clear_base,
                    "tucked": tucked, **({"nav_align": nav_log} if nav_log is not None else {})}
        _, goal, r, r_clear = best
        al = self.align(goal)
        obs = self.world.observe()
        _, rel2 = self._place_in_reach(obs, target_xy, recep_top, tight=False)
        return {"method": "ring", "tried": tried, "clear": clear_base, "ray_clear": clear_ray,
                "used_ray_clear": r_clear, "distance": round(r, 3), "rel": rel2, "tucked": tucked,
                "align": self._compact_align(al), **({"nav_align": nav_log} if nav_log is not None else {})}

    def try_scripted_place(self, target, receptacle, step):
        """Carry a held object above ``receptacle``, lower it keeping its orientation, release, and
        retreat. Returns None (falling back to ``object_path``) when either bounding box is absent."""
        box_fn = getattr(self.world, "object_box", None)
        if box_fn is None:
            return None
        obj_box, recep_box = box_fn(target), box_fn(receptacle)
        if obj_box is None or recep_box is None:
            return None
        self.cap += PLACE_STEPS
        start = self.steps
        obs = self.world.observe()
        obj_corners, recep_corners = box_corners(*obj_box), box_corners(*recep_box)
        recep_top = float(recep_corners[:, 2].max())
        other_boxes = [(n, box_corners(*b)) for n in obs["objects"] if n not in (target, receptacle)
                       for b in [box_fn(n)] if b is not None]
        occ = occupying_objects(recep_corners, other_boxes)
        target_xy, spot_uv = scripted_place_spot(recep_corners, obs["objects"][receptacle][:3, 3],
                                                 obj_corners, obs["objects"][target][:3, 3], occ)
        info = {"place": "scripted", "target": target, "receptacle": receptacle,
                "occupying": [o[0] for o in occ], "place_xy": [round(float(v), 4) for v in target_xy],
                "place_offset": [round(float(v), 4) for v in spot_uv], "recep_top": round(recep_top, 4)}
        self.progress = {"phase": "track", "kind": PLACE, "frames": step.end - step.start,
                         "_start": start, **info}

        # 1. If trapped under a shelf or counter overhang (including long object corners like a
        #    knife blade under a counter lip), pull horizontally back toward the base until clear.
        ceiling_fn = getattr(self.world, "ceiling", None)
        axes_fn = getattr(self.world, "gripper_axes", None)
        approach = axes_fn()[0] if axes_fn is not None else None
        if ceiling_fn is not None:
            retracted, last_hit = 0.0, None
            n_ret = int(round(PLACE_RETRACT_MAX / PLACE_RETRACT_STEP))
            for _ in range(n_ret):
                obs = self.world.observe()
                cur_box = box_fn(target)
                if cur_box is None:
                    break
                oc = box_corners(*cur_box)
                o_top = np.array([oc[:, 0].mean(), oc[:, 1].mean(), float(oc[:, 2].max())])
                top_corners = oc[np.argsort(oc[:, 2])[-4:]]
                obj_pts = [o_top] + [c for c in top_corners]
                try:
                    hit_e = ceiling_fn(target, [obs["eef"][:3, 3]], PLACE_RETRACT_CEIL)
                    hit_o = ceiling_fn(target, obj_pts, PLACE_RETRACT_CEIL + 0.03)
                except Exception:
                    hit_e = hit_o = None
                hit = hit_e or hit_o
                if hit is None:
                    break
                last_hit = hit
                eef_rel = inverse(obs["base"]) @ obs["eef"]
                if math.hypot(float(eef_rel[0, 3]), float(eef_rel[1, 3])) <= DOOR_REACH_MIN + PLACE_RETRACT_STEP:
                    break
                back = obs["eef"].copy()
                back[:3, 3] += toward_base(obs) * PLACE_RETRACT_STEP
                self.progress["_target"] = back
                self.move_to(back, GRIPPER_CLOSE)
                retracted += PLACE_RETRACT_STEP
            if retracted > 0.0:
                info["retract"] = {"ceiling": last_hit[0], "clearance": round(float(last_hit[1]), 4),
                                   "distance": round(retracted, 4)}
                self.progress["retract"] = info["retract"]

        # 2. Lift clear of drawers/counters (capped below any overhead cabinet with the wrist margin),
        #    or lower from a high cabinet before a long drive.
        obs = self.world.observe()
        cur_box = box_fn(target)
        if cur_box is not None:
            oc = box_corners(*cur_box)
            obj_bottom = float(oc[:, 2].min())
            safe_bottom = recep_top + PLACE_ABOVE
            in_reach_now, _ = self._place_in_reach(obs, target_xy, recep_top, tight=True)
            ceil_margin = _place_ceil_margin(obs["eef"][:3, :3], approach)
            dz = 0.0
            if obj_bottom < safe_bottom - 0.01:
                dz = safe_bottom - obj_bottom
                if ceiling_fn is not None:
                    try:
                        hit = ceiling_fn(target, _ceiling_probe_ring(obs["eef"][:2, 3], obs["eef"][2, 3]),
                                         GRASP_HEADROOM_PROBE)
                    except Exception:
                        hit = None
                    if hit is not None:
                        dz = min(dz, max(0.0, float(hit[1]) - ceil_margin))
                    if in_reach_now:
                        r_probe_z = recep_top + PLACE_CEIL_PROBE_OFFSET
                        try:
                            hit_r = ceiling_fn(receptacle, _ceiling_probe_ring(target_xy, r_probe_z),
                                               GRASP_HEADROOM_PROBE)
                        except Exception:
                            hit_r = None
                        if hit_r is not None:
                            r_ceil_z = r_probe_z + float(hit_r[1])
                            dz = min(dz, max(0.0, r_ceil_z - ceil_margin - float(obs["eef"][2, 3])))
            elif self.align_base and not in_reach_now and obj_bottom > safe_bottom + 0.10:
                # Carrying from an upper cabinet across the kitchen: lower below open wall-cabinet doors,
                # stopping above anything directly underneath the held object.
                dz = safe_bottom - obj_bottom
                ray_fn = getattr(self.world, "ray_hit", None)
                if ray_fn is not None:
                    o_bot = np.array([oc[:, 0].mean(), oc[:, 1].mean(), obj_bottom])
                    try:
                        below = ray_fn(target, [o_bot], (0.0, 0.0, -1.0), abs(dz) + 0.04)
                    except Exception:
                        below = None
                    if below is not None:
                        dz = -max(0.0, float(below[1]) - 0.04)
            if abs(dz) > 0.01:
                moved = obs["eef"].copy()
                moved[2, 3] += dz
                self.progress["_target"] = moved
                self.move_to(moved, GRIPPER_CLOSE)
                info["lift"] = round(float(dz), 4)
                self.progress["lift"] = info["lift"]

        # 3. Position the base in reach of the receptacle.
        info["place_stance"] = self.place_stance(receptacle, target_xy, recep_top)
        self.progress["place_stance"] = info["place_stance"]

        # 4. Re-read live poses after lift/drive, clear an overhanging shelf if starting above it,
        #    then transit above, lower, open, and retreat.
        obs = self.world.observe()
        obj_box, recep_box = box_fn(target), box_fn(receptacle)
        if obj_box is not None and recep_box is not None:
            obj_corners, recep_corners = box_corners(*obj_box), box_corners(*recep_box)
            recep_top = float(recep_corners[:, 2].max())
            other_boxes = [(n, box_corners(*b)) for n in obs["objects"] if n not in (target, receptacle)
                           for b in [box_fn(n)] if b is not None]
            occ = occupying_objects(recep_corners, other_boxes)
            target_xy, spot_uv = scripted_place_spot(recep_corners, obs["objects"][receptacle][:3, 3],
                                                     obj_corners, obs["objects"][target][:3, 3], occ)
            info.update(occupying=[o[0] for o in occ], place_xy=[round(float(v), 4) for v in target_xy],
                        place_offset=[round(float(v), 4) for v in spot_uv], recep_top=round(recep_top, 4))
        ceiling_z, headroom = None, None
        if ceiling_fn is not None:
            probe_z = recep_top + PLACE_CEIL_PROBE_OFFSET
            try:
                hit = ceiling_fn(receptacle, _ceiling_probe_ring(target_xy, probe_z), GRASP_HEADROOM_PROBE)
            except Exception:
                hit = None
            if hit is not None:
                ceiling_z = probe_z + float(hit[1])
                headroom = {"body": hit[0], "clearance": round(float(ceiling_z - recep_top), 4)}
        recep_surface = None
        recep_bottom = float(recep_corners[:, 2].min())
        ray_fn = getattr(self.world, "ray_hit", None)
        if ray_fn is not None and recep_top - recep_bottom <= PLACE_SHALLOW_DEPTH:
            probe_z = recep_top + 0.05
            try:
                surf = ray_fn(target, [[float(target_xy[0]), float(target_xy[1]), probe_z]],
                              (0.0, 0.0, -1.0), (recep_top - recep_bottom) + 0.06)
            except Exception:
                surf = None
            if surf is not None and float(surf[1]) >= 0.0:
                hit_z = probe_z - float(surf[1])
                if recep_bottom - 0.005 <= hit_z <= recep_top + 0.005:
                    recep_surface = float(np.clip(hit_z, recep_bottom, recep_top))
        if recep_surface is not None and recep_top - recep_surface > 0.005:
            info["recep_surface"] = round(recep_surface, 4)
        poses = scripted_place_poses(obs["eef"], obj_corners, recep_top, target_xy,
                                     ceiling_z=ceiling_z, approach=approach,
                                     recep_surface=recep_surface, back_dir=toward_base(obs))
        info.update(headroom=headroom, above_z=poses["above_z"], place_z=poses["place_z"],
                    retreat_dir=poses["retreat_dir"])
        self.progress.update(info)

        # If the object starts above a shelf that hangs over the receptacle (e.g. bread or mug on an
        # upper shelf directly over the basket or tray), pull horizontally out past the shelf edge
        # and lower vertically first (C-shaped path) so the arm does not descend through the shelf.
        cur_obj_bot = float(obj_corners[:, 2].min())
        if ceiling_z is not None and cur_obj_bot > ceiling_z - 0.05 and poses["above"][2, 3] < obs["eef"][2, 3] - 0.05:
            pulled = 0.0
            n_out = int(round(PLACE_RETRACT_MAX / PLACE_RETRACT_STEP))
            for _ in range(n_out):
                obs = self.world.observe()
                eef_rel = inverse(obs["base"]) @ obs["eef"]
                if math.hypot(float(eef_rel[0, 3]), float(eef_rel[1, 3])) <= DOOR_REACH_MIN + PLACE_RETRACT_STEP:
                    break
                cur_box = box_fn(target)
                oc = box_corners(*cur_box) if cur_box is not None else obj_corners
                need_drop = max(0.05, float(obs["eef"][2, 3]) - poses["above"][2, 3])
                if ray_fn is not None:
                    pts = [np.array([oc[:, 0].mean(), oc[:, 1].mean(), float(oc[:, 2].min())]), obs["eef"][:3, 3]]
                    try:
                        below = ray_fn(target, pts, (0.0, 0.0, -1.0), need_drop)
                    except Exception:
                        below = None
                    if below is None:
                        break
                elif pulled >= 0.18:
                    break
                back = obs["eef"].copy()
                back[:3, 3] += toward_base(obs) * PLACE_RETRACT_STEP
                self.progress["_target"] = back
                self.move_to(back, GRIPPER_CLOSE)
                pulled += PLACE_RETRACT_STEP
            obs = self.world.observe()
            drop = obs["eef"].copy()
            drop[2, 3] = poses["above"][2, 3]
            self.progress["_target"] = drop
            self.move_to(drop, GRIPPER_CLOSE)
            info["shelf_clear"] = {"pulled": round(pulled, 4), "drop_z": round(float(drop[2, 3]), 4)}
            self.progress["shelf_clear"] = info["shelf_clear"]
            # Recompute above/place/retreat from the live pose after clearing the shelf.
            obs = self.world.observe()
            obj_box = box_fn(target)
            if obj_box is not None:
                obj_corners = box_corners(*obj_box)
                poses = scripted_place_poses(obs["eef"], obj_corners, recep_top, target_xy,
                                             ceiling_z=ceiling_z, approach=approach,
                                             recep_surface=recep_surface, back_dir=toward_base(obs))
                info.update(above_z=poses["above_z"], place_z=poses["place_z"],
                            retreat_dir=poses["retreat_dir"])
                self.progress.update(above_z=poses["above_z"], place_z=poses["place_z"],
                                     retreat_dir=poses["retreat_dir"])

        self.progress["_target"] = poses["above"]
        self.move_to(poses["above"], GRIPPER_CLOSE)
        info["above_error"] = [round(v, 4) for v in pose_error(self.world.observe()["eef"], poses["above"])]
        self.progress["above_error"] = info["above_error"]

        self.progress["_target"] = poses["place"]
        self.move_to(poses["place"], GRIPPER_CLOSE)
        pos, rot = pose_error(self.world.observe()["eef"], poses["place"])
        info["place_error"] = [round(pos, 4), round(rot, 4)]
        if pos >= TRACK_TOL:
            contacts = getattr(self.world, "robot_contacts", None)
            if contacts is not None:
                info["place_contacts"] = contacts()
        info["holding_before_release"] = world_holding(self.world)
        self.progress.update(place_error=info["place_error"], holding_before_release=info["holding_before_release"])
        if "place_contacts" in info:
            self.progress["place_contacts"] = info["place_contacts"]

        self.hold_gripper(GRIPPER_OPEN, RELEASE_OPEN_STEPS)
        self.progress["_target"] = poses["retreat"]
        self.move_to(poses["retreat"], GRIPPER_OPEN)
        self.progress = None
        return {"phase": "track", "kind": PLACE, "steps": self.steps - start, "frames": step.end - step.start,
                **info}

    def set_aside(self, tool, board):
        obs = self.world.observe()
        up = obs["eef"].copy()
        up[2, 3] += SET_ASIDE_LIFT
        self.move_to(up, GRIPPER_CLOSE)
        obs = self.world.observe()
        back = toward_base(obs)
        lateral = np.array([-back[1], back[0], 0.0])   # horizontal, perpendicular to the reach
        away = np.sign(float(lateral @ (obs["eef"][:3, 3] - obs["objects"][board][:3, 3]))) or 1.0
        side = obs["eef"].copy()
        side[:3, 3] += away * lateral * SET_ASIDE_SIDE
        self.move_to(side, GRIPPER_CLOSE)
        down = side.copy()
        down[2, 3] -= SET_ASIDE_LOWER
        self.move_to(down, GRIPPER_CLOSE)
        self.release()
        return {"phase": "set_aside", "object": tool}

    def stopped_phase(self, stop):
        """The log of the phase a stop interrupted: how far it got and how far the hand was off."""
        p = dict(self.progress)
        self.progress = None
        diag, target, watch = p.pop("_diag", None), p.pop("_target", None), p.pop("_door", None)
        door_objs = p.pop("_door_objs", None)
        out = {**p, "steps": self.steps - p.pop("_start", self.steps), "stopped": stop}
        if watch is not None:
            out["door_samples"] = list(p.get("door_samples", [])) + [self.door_sample(watch, p.get("frame_reached", 0))]
        if door_objs:
            out["door_fractions_at_stop"] = {str(d.get("joint", d["role"])): round(
                door_open_fraction(d, self.door_q(d)), 4) for d in door_objs}
        contacts = getattr(self.world, "robot_contacts", None)
        if contacts is not None:
            out["contacts_at_stop"] = contacts()
        if diag is not None:
            out.update(diag.summary())
        if target is not None:
            pos, rot = pose_error(self.world.observe()["eef"], target)
            out.update({"error_at_stop": round(float(pos), 4), "rot_error_at_stop": round(float(rot), 4)})
        if out.get("kind") == PICK:
            out["holding_after"] = world_holding(self.world)
        return out

    def tail(self, steps=TAIL_STEPS):
        """Hold still after the last phase so a predicate turning true at the end can register."""
        self.cap += int(steps)
        for _ in range(int(steps)):
            self.act(hold_action(self.gripper))

    def run(self, phases):
        stop = None
        try:
            for ph in phases:
                if ph["phase"] == "release":
                    self.release()
                    self.log.append({"phase": "release"})
                elif ph["phase"] == "navigate":
                    self.log.append(self.navigate(ph["reference"], ph.get("if_needed", True), ph.get("place")))
                elif ph["phase"] == "track":
                    self.log.append(self.track(self.sources[tuple(ph["source"])], ph["step"], ph["reference"]))
                elif ph["phase"] == "set_aside":
                    self.log.append(self.set_aside(ph["object"], ph["board"]))
                else:
                    raise ValueError(f"unknown phase {ph['phase']}")
            self.tail()
            stop = "program_end"
        except ExpertStop as exc:
            stop = str(exc)
            if self.progress is not None:
                self.log.append(self.stopped_phase(stop))
        return {"stop": stop, "expert_steps": self.steps, "navigation_steps": self.nav_steps,
                "stage_completed": self.completed, "task_success": self.success, "phases": self.log}


# ---- checks and Gate R (simulator-free) ---------------------------------------------------------

def self_replay_stages(tasks):
    """Every stage self-replay checks for ``tasks``: all R2 stages but the scripted set-aside."""
    return [k for k, spec in STAGE_SPECS.items()
            if k[0] in set(tasks) and spec["kind"] != "set_aside" and k not in EXCLUDED_STAGES]


def self_replay_summary(records, *, min_demos=SELF_REPLAY_DEMOS, threshold=SELF_REPLAY_MIN, expected=None):
    """Per stage: completion over its demos. ``expected`` stages without records fail (no demos),
    unless a ``no_sources`` record says the predicate holds at the start of every clean demo.
    ``expected`` defaults to every R2 stage of the tasks in ``records``."""
    by, starts = defaultdict(list), {}
    for r in records:
        if r.get("no_sources"):
            starts[(r["task_name"], r["predicate"])] = r.get("true_at_start_share")
            continue
        by[(r["task_name"], r["predicate"])].append(r)
    if expected is None:
        expected = self_replay_stages({r["task_name"] for r in records})
    for key in expected:
        by.setdefault(tuple(key), [])
    stages, failing = [], []
    for (task, pred), rows in sorted(by.items()):
        if not rows and starts.get((task, pred)) == 1.0:
            # True from the first frame of every clean demo: there is nothing to replay.
            stages.append({"task_name": task, "predicate": pred, "demos": 0, "completed": 0, "rate": None,
                           "true_at_start": True, "passed": True})
            continue
        done = sum(bool(r["stage_completed"]) for r in rows)
        conv = [r["convention_residual"] for r in rows if r.get("convention_residual") is not None]
        row = {"task_name": task, "predicate": pred, "demos": len(rows), "completed": done,
               "rate": round(done / len(rows), 3) if rows else 0.0, "enough_demos": len(rows) >= min_demos,
               "max_convention_residual": max(conv) if conv else None,
               "errors": sum(bool(r.get("error")) for r in rows)}
        row["passed"] = row["enough_demos"] and row["rate"] >= threshold
        stages.append(row)
        if not row["passed"]:
            failing.append(f"{task}:{pred}")
    return {"kind": "r2_self_replay", "threshold": threshold, "min_demos": min_demos, "stages": stages,
            "failing": failing, "passed": not failing and bool(stages)}


def transfer_summary(records, *, threshold=TRANSFER_MIN):
    """Per stage: completion among the runs that reached it (stages run in the ladder's order)."""
    by = defaultdict(lambda: [0, 0])
    for r in records:
        for st in r["stages"]:
            by[(r["task_name"], st["predicate"])][0] += 1
            by[(r["task_name"], st["predicate"])][1] += int(bool(st["stage_completed"]))
    stages, failing = [], []
    for (task, pred), (reached, done) in sorted(by.items()):
        rate = done / reached if reached else 0.0
        row = {"task_name": task, "predicate": pred, "reached": reached, "completed": done, "rate": round(rate, 3),
               "passed": reached > 0 and rate >= threshold}
        stages.append(row)
        if not row["passed"]:
            failing.append(f"{task}:{pred}")
    return {"kind": "r2_pretrain_transfer", "threshold": threshold, "runs": len(records), "stages": stages,
            "failing": failing, "passed": not failing and bool(stages)}


def gate_r(attempts, states, *, threshold=GATE_R_MIN_SHARE):
    """Share of class-2 states with >= 1 attempt ending in full-task success, plus the two attempt rates."""
    by = defaultdict(list)
    for a in attempts:
        by[a["parent_id"]].append(a)
    per_state = []
    for s in states:
        rows = by.get(s["parent_id"], [])
        per_state.append({"parent_id": s["parent_id"], "task_name": s["task_name"], "stage": s["stage"],
                          "attempts": len(rows), "expert_completed": sum(bool(r["stage_completed"]) for r in rows),
                          "successes": sum(bool(r["success"]) for r in rows),
                          "errors": sum(bool(r.get("error")) for r in rows)})
    n = len(per_state)
    hit = sum(p["successes"] > 0 for p in per_state)
    total = sum(p["attempts"] for p in per_state)
    by_task = defaultdict(lambda: [0, 0])
    for p in per_state:
        by_task[p["task_name"]][0] += 1
        by_task[p["task_name"]][1] += int(p["successes"] > 0)
    share = hit / n if n else 0.0
    return {
        "kind": "r2_gate_r", "threshold": threshold, "class2_states": n, "states_with_success": hit,
        "share": round(share, 4), "passed": bool(n and share >= threshold),
        "attempts": total,
        "expert_rate": round(sum(p["expert_completed"] for p in per_state) / total, 4) if total else None,
        "full_rate": round(sum(p["successes"] for p in per_state) / total, 4) if total else None,
        "by_task": {t: {"states": v[0], "with_success": v[1]} for t, v in sorted(by_task.items())},
        "states": per_state,
    }


# ---- recording attempts as training data (simulator-free) --------------------------------------

RECORD_FPS = 20               # the environment's control rate, as the LeRobot demos
RECORD_QUALITY = 8            # imageio/ffmpeg quality (0-10)
PHASES = ("expert", "policy")
ENV_ACTION_KEYS = ("action.end_effector_position", "action.end_effector_rotation", "action.gripper_close",
                   "action.base_motion", "action.control_mode")
BINARY_DIMS = (6, 11)         # gripper and control mode: stored as -1/1, the demos' raw robosuite convention
MODALITY_PATH = Path(__file__).resolve().parents[1] / "models/assets/groot_dataset_assets/PandaOmron_modality.json"
RECORDING_NAME = "frames.npz"
ATTEMPT_META = "attempt.json"


def executed_action(action):
    """12-d environment-order action from a policy dict or vector, binary dims as the env executes them."""
    if isinstance(action, dict):
        vec = np.concatenate([np.asarray(action[k], dtype=float).reshape(-1) for k in ENV_ACTION_KEYS])
    else:
        vec = np.asarray(action, dtype=float).reshape(-1).copy()
    if vec.shape != (12,):
        raise ValueError(f"expected a 12-d action, got {vec.shape}")
    for i in BINARY_DIMS:
        vec[i] = 1.0 if vec[i] >= 0.5 else -1.0
    return vec


def _imageio_writer(path, fps):
    import imageio

    return imageio.get_writer(str(path), fps=fps, quality=RECORD_QUALITY)


class AttemptRecorder:
    """Writes one attempt as XR-1 saw it: per-camera videos, named states, executed actions, phases.

    Frame t is the observation before action t. The folder is written as ``<name>.partial`` and
    renamed on ``finish``; a partial folder left by a crash is replaced.
    """

    def __init__(self, folder, *, writer_factory=_imageio_writer, fps=RECORD_FPS):
        import shutil

        from robocasa.recovery.xr1_samples import STATE_KEYS
        from robocasa.recovery.xiaomi_robotics_1_policy import CAMERA_KEYS

        self.folder = Path(folder)
        self.partial = self.folder.with_name(self.folder.name + ".partial")
        if self.folder.exists():
            raise FileExistsError(f"{self.folder} is already recorded")
        if self.partial.exists():
            shutil.rmtree(self.partial)
        self.partial.mkdir(parents=True)
        self.camera_keys, self.state_keys = tuple(CAMERA_KEYS), tuple(STATE_KEYS)
        self.writers = {k: writer_factory(self.partial / f"{k}.mp4", fps) for k in self.camera_keys}
        self.states = {k: [] for k in self.state_keys}
        self.actions, self.phases = [], []
        self.suspect_frames = 0

    def add(self, obs, action, phase):
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")
        for key in self.camera_keys:
            frame = np.ascontiguousarray(np.asarray(obs[key])[..., :3], dtype=np.uint8)
            self.writers[key].append_data(frame)
        for key in self.state_keys:
            self.states[key].append(np.asarray(obs[f"state.{key}"], dtype=np.float32).reshape(-1))
        self.actions.append(executed_action(action).astype(np.float32))
        self.phases.append(PHASES.index(phase))

    def __len__(self):
        return len(self.actions)

    def _close(self):
        for writer in self.writers.values():
            try:
                writer.close()
            except Exception:
                pass

    def finish(self, meta):
        self._close()
        n = len(self.actions)
        np.savez_compressed(self.partial / RECORDING_NAME, actions=np.stack(self.actions) if n else np.zeros((0, 12)),
                            phase=np.asarray(self.phases, dtype=np.int8),
                            **{f"state.{k}": np.stack(v) if n else np.zeros((0, 0)) for k, v in self.states.items()})
        counts = Counter(PHASES[i] for i in self.phases)
        ladder.atomic_write_json(self.partial / ATTEMPT_META, {
            **meta, "frames": n, "frames_by_phase": {p: counts.get(p, 0) for p in PHASES},
            "camera_keys": list(self.camera_keys), "fps": RECORD_FPS, "binary_dims_convention": "-1/1",
            "created_at": ladder.utc_now()})
        self.partial.rename(self.folder)
        return n

    def abort(self):
        import shutil

        self._close()
        shutil.rmtree(self.partial, ignore_errors=True)


def recorded_attempts(gate_root, *, include="success"):
    """(attempt record, recording folder) pairs from every shard's attempts.jsonl."""
    out = []
    for path in sorted(Path(gate_root).glob("**/attempts.jsonl")):
        for row in ladder.read_jsonl(path):
            if not row.get("recording") or row.get("error"):
                continue
            if include == "success" and not row.get("success"):
                continue
            folder = path.parent / row["recording"]
            if (folder / ATTEMPT_META).exists():
                out.append((row, folder))
    return sorted(out, key=lambda x: (x[0]["task_name"], x[0]["parent_id"], int(x[0]["k"])))


def export_lerobot(gate_root, output_dir, *, include="success", copy=True, log=print):
    """Recorded attempts -> one LeRobot folder per task, readable by the Step 0 sample builder.

    Columns: ``observation.state`` and ``action`` in the demos' layout (meta/modality.json is the
    PandaOmron one the demos ship), the instruction index, frame/episode indices, and
    ``annotation.r2.phase`` (0 expert, 1 policy) so training can filter frames.
    """
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq

    from robocasa.recovery import xr1_samples as xs

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty")
    modality = json.loads(MODALITY_PATH.read_text())
    layout = xs.lerobot_layout(modality)
    state_dim = max(hi for _, hi in layout["state"].values())
    by_task = defaultdict(list)
    for row, folder in recorded_attempts(gate_root, include=include):
        by_task[row["task_name"]].append((row, folder))
    info_paths = {"data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                  "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}
    summary = {}
    for task, items in sorted(by_task.items()):
        root = output_dir / task / "lerobot"
        (root / "meta").mkdir(parents=True)
        tasks, episodes, index = {}, [], 0
        for ep, (row, folder) in enumerate(items):
            meta = json.loads((folder / ATTEMPT_META).read_text())
            with np.load(folder / RECORDING_NAME, allow_pickle=False) as data:
                actions = data["actions"]
                phase = data["phase"]
                named = {k: data[f"state.{k}"] for k in xs.STATE_KEYS}
            n = len(actions)
            if n != meta["frames"] or any(len(v) != n for v in named.values()):
                raise ValueError(f"{folder}: frame counts differ")
            states = np.zeros((n, state_dim), dtype=np.float32)
            for key in xs.STATE_KEYS:
                states[:, slice(*layout["state"][key])] = named[key]
            lerobot_actions = np.zeros((n, 12), dtype=np.float32)
            start = 0
            for key, width in xs.ENV_ACTION_ORDER:
                lerobot_actions[:, slice(*layout["action"][key])] = actions[:, start:start + width]
                start += width
            instruction = meta["instruction"]
            task_index = tasks.setdefault(instruction, len(tasks))
            chunk = ep // 1000
            data_path = root / info_paths["data_path"].format(episode_chunk=chunk, episode_index=ep)
            data_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({
                "observation.state": [list(map(float, r)) for r in states],
                "action": [list(map(float, r)) for r in lerobot_actions],
                "annotation.human.task_description": [task_index] * n,
                "task_index": [task_index] * n,
                "annotation.r2.phase": phase.astype(np.int64).tolist(),
                "timestamp": (np.arange(n) / RECORD_FPS).tolist(),
                "frame_index": list(range(n)),
                "episode_index": [ep] * n,
                "index": list(range(index, index + n)),
            }), data_path)
            index += n
            for key in meta["camera_keys"]:
                dst = root / info_paths["video_path"].format(episode_chunk=chunk, video_key=layout["video"][key],
                                                             episode_index=ep)
                dst.parent.mkdir(parents=True, exist_ok=True)
                (shutil.copy2 if copy else os_link)(folder / f"{key}.mp4", dst)
            episodes.append({"episode_index": ep, "tasks": [instruction], "length": n,
                             "r2": {k: row.get(k) for k in ("parent_id", "k", "stage", "source", "success",
                                                             "stage_completed", "expert_steps", "policy_steps")},
                             "frames_by_phase": meta["frames_by_phase"]})
        (root / "meta" / "modality.json").write_text(json.dumps(modality, indent=2))
        (root / "meta" / "tasks.jsonl").write_text(
            "".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in sorted(tasks.items(), key=lambda x: x[1])))
        (root / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
        ladder.atomic_write_json(root / "meta" / "info.json", {
            "fps": RECORD_FPS, "chunks_size": 1000, **info_paths, "total_episodes": len(episodes),
            "total_frames": index, "source": "r2_gate_r_recordings", "include": include})
        summary[task] = {"episodes": len(episodes), "frames": index, "folder": str(root)}
        log(f"[export] {task}: {len(episodes)} episodes, {index} frames -> {root}")
    ladder.atomic_write_json(output_dir / "export.json", {
        "kind": "r2_lerobot_export", "gate_root": str(Path(gate_root).resolve()), "include": include,
        "tasks": summary, "git_commit": ladder.current_git_commit(), "created_at": ladder.utc_now()})
    return summary


def os_link(src, dst):
    import os

    os.link(src, dst)


# ---- simulator side -----------------------------------------------------------------------------

def _kitchen(env):
    from robocasa.recovery.failure_audit import _robocasa_env

    return _robocasa_env(env)


def gripper_holds_any(kitchen):
    """Both finger pads touch the same non-robot body (R0's ``holding`` lists task objects only)."""
    sim = kitchen.sim
    gripper = kitchen.robots[0].gripper
    gripper = gripper["right"] if isinstance(gripper, dict) else gripper
    pads = [gripper.important_geoms["left_fingerpad"], gripper.important_geoms["right_fingerpad"]]
    pad_ids = [{sim.model.geom_name2id(g) for g in side} for side in pads]
    robot_prefixes = ("robot0_", "gripper0_", "mobilebase0_")
    touched = [set(), set()]
    for c in sim.data.contact[: sim.data.ncon]:
        for mine, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            for side, ids in enumerate(pad_ids):
                if mine in ids:
                    body = sim.model.body_id2name(sim.model.geom_bodyid[other]) or ""
                    if not body.startswith(robot_prefixes):
                        touched[side].add(body)
    common = sorted(touched[0] & touched[1])
    return bool(common), common


def fixture_holding(kitchen, position):
    """The fixture an object is in or on.

    First the smallest fixture whose box contains the point (fridge, cabinet, drawer, microwave),
    else the smallest ground fixture under it (counter, stove, housing cabinet, fridge), the same
    kinds ``compute_robot_base_placement_pose`` stands the robot in front of. None if neither.
    """
    from robocasa.models.fixtures import Counter, Fridge, HousingCabinet, Stove, Stovetop
    from robocasa.utils import object_utils as OU

    ground = (Counter, Stove, Stovetop, HousingCabinet, Fridge)
    for only_2d in (False, True):
        best = []
        for fxtr in kitchen.fixtures.values():
            name = str(getattr(fxtr, "name", "")).lower()
            if any(word in name for word in ("wall", "floor", "accessor")):
                continue
            if only_2d and not isinstance(fxtr, ground):
                continue
            try:
                inside = OU.point_in_fixture(point=position, fixture=fxtr, only_2d=only_2d)
            except Exception:
                continue
            if inside:
                size = np.prod(np.asarray(getattr(fxtr, "size", [1, 1, 1]), dtype=float))
                best.append((float(size), fxtr))
        if best:
            return min(best, key=lambda x: x[0])[1]
    return None


def slide_to(goal, fixture_xy, target_xy):
    """Move a placement goal sideways (parallel to the fixture front) until it faces ``target_xy``.

    ``compute_robot_base_placement_pose`` without a reference object centres the robot on the
    fixture; with one it uses the object's initial placement, not where it is now.
    """
    x, y, yaw = goal
    facing = np.asarray(fixture_xy, dtype=float) - np.array([x, y])
    n = float(np.linalg.norm(facing))
    if n < 1e-6:
        return goal
    facing /= n
    lateral = np.array([-facing[1], facing[0]])
    t = float(lateral @ (np.asarray(target_xy, dtype=float) - np.array([x, y])))
    return (x + t * lateral[0], y + t * lateral[1], yaw)


class SimWorld:
    """World adapter on a RoboCasa gym env: poses in the observation's convention, 12-d actions."""

    def __init__(self, env, recorder=None, *, reset=True):
        self.env = env
        self.kitchen = _kitchen(env)
        if reset:   # every SimWorld follows a reset or restore, which leave stale controller goals
            reset_controllers(env)
        self.obs = ladder.live_observation(env)
        self.info = {}
        self.recorder = recorder

    def observe(self):
        o = self.obs
        base = pose(o["state.base_position"], quat_xyzw_to_mat(o["state.base_rotation"]))
        eef = base @ pose(o["state.end_effector_position_relative"],
                          quat_xyzw_to_mat(o["state.end_effector_rotation_relative"]))
        sim = self.kitchen.sim
        mid = sim.model.body_name2id("mobilebase0_base")
        R = np.asarray(sim.data.body_xmat[mid]).reshape(3, 3)
        mobile = (float(sim.data.body_xpos[mid][0]), float(sim.data.body_xpos[mid][1]), yaw_of(R))
        objects = {}
        for name in self.kitchen.objects:
            bid = self.kitchen.obj_body_id[name]
            objects[str(name)] = pose(sim.data.body_xpos[bid], quat_wxyz_to_mat(sim.data.body_xquat[bid]))
        return {"base": base, "eef": eef, "mobile": mobile, "objects": objects,
                "command_frame_yaw": self.command_frame_yaw()}

    def command_frame_yaw(self):
        """Heading change since the base controller's reference (``init_ori``, set at the episode reset)."""
        ctrl = self.kitchen.robots[0].composite_controller.part_controllers.get("base")
        if ctrl is None or getattr(ctrl, "init_ori", None) is None:
            return 0.0
        _, current = ctrl.get_base_pose()
        return wrap(yaw_of(np.asarray(current).reshape(3, 3)) - yaw_of(np.asarray(ctrl.init_ori).reshape(3, 3)))

    def holding(self):
        """Finger pads on one body, or RoboCasa's grasp check on any task object (the pad check
        missed grasps that then completed a place in the diagnostic self-replay)."""
        from robocasa.utils import object_utils as OU

        if gripper_holds_any(self.kitchen)[0]:
            return True
        for name in self.kitchen.objects:
            if str(name).startswith(es.DISTRACTOR_PREFIXES):
                continue
            try:
                if OU.check_obj_grasped(self.kitchen, name):
                    return True
            except Exception:
                pass
        return False

    def obstacles(self):
        """(name, floor-plane footprint) of every fixture that can block the base."""
        out = []
        for name, fxtr in self.kitchen.fixtures.items():
            if "floor" in str(name).lower():
                continue
            try:
                corners = np.asarray(fxtr.get_ext_sites(all_points=True, relative=False), dtype=float)
            except Exception:
                continue
            poly = bp.footprint(corners)
            if poly is not None:
                out.append((str(name), poly))
        return out + self.door_obstacles()

    def base_shape(self):
        """The mobile base's collision box and yaw axis in its body frame, measured from the model.

        Falls back to robosuite's Omron numbers (``bp.BaseShape()``) if the bodies are not found.
        """
        try:
            model, data = self.kitchen.sim.model, self.kitchen.sim.data
            bid = model.body_name2id("mobilebase0_base")
            p0, R0 = np.asarray(data.body_xpos[bid], dtype=float), np.asarray(data.body_xmat[bid]).reshape(3, 3)
            aabb = getattr(model, "geom_aabb", None)
            pts = []
            for g in range(int(model.ngeom)):
                body = model.body_id2name(int(model.geom_bodyid[g])) or ""
                if not body.startswith("mobilebase") or not (int(model.geom_contype[g]) or int(model.geom_conaffinity[g])):
                    continue
                c = bp.geom_corners(int(model.geom_type[g]), model.geom_size[g], data.geom_xpos[g], data.geom_xmat[g],
                                    float(model.geom_rbound[g]), None if aabb is None else aabb[g])
                if c[:, 2].min() <= bp.OBSTACLE_MAX_Z:
                    pts.append((c - p0) @ R0)
            pts = np.concatenate(pts, axis=0)[:, :2]
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            pivot = bp.BASE_PIVOT
            for j in range(int(model.njnt)):
                name = model.joint_id2name(j) or ""
                if name.startswith("mobilebase") and name.endswith("joint_mobile_yaw"):
                    pivot = np.asarray(model.jnt_pos[j], dtype=float)[:2]
            return bp.BaseShape(half=(hi - lo) / 2, centre=(hi + lo) / 2, pivot=pivot)
        except Exception:
            return bp.BaseShape()

    def door_obstacles(self):
        """(body, footprint) of every door body's collision geoms, where the doors are now.

        Fixture boxes cover the closed fixture; an open fridge or cabinet door stands outside it
        (the diagnostic self-replay pinned the base on open doors, 27 November 2026).
        """
        model, data = self.kitchen.sim.model, self.kitchen.sim.data
        aabb = getattr(model, "geom_aabb", None)
        corners = defaultdict(list)
        for g in range(int(model.ngeom)):
            if not (int(model.geom_contype[g]) or int(model.geom_conaffinity[g])):
                continue
            body = model.body_id2name(int(model.geom_bodyid[g])) or ""
            if "door" not in body.lower():
                continue
            corners[body].append(bp.geom_corners(
                int(model.geom_type[g]), model.geom_size[g], data.geom_xpos[g], data.geom_xmat[g],
                float(model.geom_rbound[g]), None if aabb is None else aabb[g]))
        out = []
        for body, pts in corners.items():
            poly = bp.footprint(np.concatenate(pts, axis=0))
            if poly is not None:
                out.append((body, poly))
        return out

    def doors(self, fixture, predicate_joints=False):
        """``door_reference`` of every door joint (hinge or slide) of the kitchen fixture ``fixture``.

        The handle is the mean position of the geoms named (or on bodies named) like a handle
        below the joint's body; the body origin if there are none.
        """
        fxtr = getattr(self.kitchen, fixture, None)
        if fxtr is None:
            return []
        model, data = self.kitchen.sim.model, self.kitchen.sim.data
        prefix = str(getattr(fxtr, "name", fixture))
        try:   # the joints RoboCasa's is_open reads; else every joint named for the fixture
            wanted = set(fxtr.door_joint_names or [])
        except Exception:
            wanted = set()
        if predicate_joints and getattr(fxtr, "_fridge_door_joint_names", None):
            wanted = set(fxtr._fridge_door_joint_names)   # Fridge.is_open checks the fridge doors, not the freezer
        parent = np.asarray(model.body_parentid)
        handles = []
        for g in range(int(model.ngeom)):
            body = int(model.geom_bodyid[g])
            if "handle" in (model.geom_id2name(g) or "").lower() or "handle" in (model.body_id2name(body) or "").lower():
                handles.append((g, body))
        out = []
        for j in range(int(model.njnt)):
            name = model.joint_id2name(j) or ""
            jt = int(model.jnt_type[j])
            if jt not in (2, 3) or not (name in wanted if wanted else name.startswith(prefix)):   # slide, hinge
                continue
            b = int(model.jnt_bodyid[j])
            pts = []
            for g, body in handles:
                while body not in (b, 0):
                    body = int(parent[body])
                if body == b:
                    pts.append(np.asarray(data.geom_xpos[g], dtype=float))
            handle = np.mean(pts, axis=0) if pts else np.asarray(data.body_xpos[b], dtype=float)
            door = door_reference(name[len(prefix):].lstrip("_"), "hinge" if jt == 3 else "slide", handle,
                                  data.xanchor[j], data.xaxis[j], float(data.qpos[int(model.jnt_qposadr[j])]),
                                  model.jnt_range[j])
            door["handle_geoms"] = len(pts)
            door["bar"] = self._handle_bar(door, [g for g, body in handles if self._below(body, b, parent)])
            door["width"] = self._door_width(door, b, parent)
            door["joint"], door["qpos_adr"] = name, int(model.jnt_qposadr[j])
            out.append(door)
        return out

    @staticmethod
    def _below(body, ancestor, parent):
        while body not in (ancestor, 0):
            body = int(parent[body])
        return body == ancestor

    def _door_width(self, door, body, parent):
        """How far the door's geoms (all below its joint's body) reach from its hinge axis,
        horizontally: the radius its free edge sweeps. None for a slide or without geoms."""
        if door["type"] != "hinge":
            return None
        sim = self.kitchen.sim
        m = getattr(sim.model, "_model", sim.model)
        data = sim.data
        a, u = np.asarray(door["anchor"], dtype=float), np.asarray(door["axis"], dtype=float)
        corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float)
        width = None
        for g in range(int(m.ngeom)):
            if not self._below(int(m.geom_bodyid[g]), body, parent):
                continue
            try:
                aabb = np.asarray(m.geom_aabb[g], dtype=float)
            except Exception:
                return None
            R = np.asarray(data.geom_xmat[g], dtype=float).reshape(3, 3)
            pts = np.asarray(data.geom_xpos[g], dtype=float) + (aabb[:3] + corners * aabb[3:]) @ R.T - a
            radial = pts - np.outer(pts @ u, u)
            far = float(np.max(np.linalg.norm(radial, axis=1)))
            width = far if width is None else max(width, far)
        return width

    def _handle_bar(self, door, geoms):
        """The handle bar at the closed configuration: of the door's handle geoms, the one standing
        farthest out of the door, as {centre, axis, half_length}; None without handle geoms."""
        if not geoms:
            return None
        sim = self.kitchen.sim
        m = getattr(sim.model, "_model", sim.model)
        data = sim.data
        out = door_handle_frame(door, door["q"])[:3, 0]
        best = None
        for g in geoms:
            R = np.asarray(data.geom_xmat[g], dtype=float).reshape(3, 3)
            try:
                aabb = np.asarray(m.geom_aabb[g], dtype=float)
                centre_local, half = aabb[:3], aabb[3:]
            except Exception:   # older MuJoCo: the geom's own size
                size = np.asarray(m.geom_size[g], dtype=float)
                gtype = int(m.geom_type[g])
                centre_local = np.zeros(3)
                half = size if gtype == 6 else np.array([size[0], size[0], size[1] if gtype in (3, 5) else size[0]])
            centre = np.asarray(data.geom_xpos[g], dtype=float) + R @ centre_local
            k = int(np.argmax(half))
            score = float(centre @ out)
            if best is None or score > best[0]:
                best = (score, centre, R[:, k], float(half[k]))
        _, centre, axis, half = best
        M = inverse(door_motion(door, door["q"]))
        return {"centre": [float(v) for v in M[:3, :3] @ centre + M[:3, 3]],
                "axis": [float(v) for v in M[:3, :3] @ axis], "half_length": half}

    def object_box(self, name):
        """(world pose, box centre, box half sizes) of a task object's bounding-box region, or None."""
        obj = self.kitchen.objects.get(name)
        if obj is None:
            return None
        try:
            elem = obj._regions["bbox"]["elem"]
            centre = np.array([float(v) for v in elem.get("pos", "0 0 0").split()])
            half = np.array([float(v) for v in elem.get("size").split()])
        except Exception:
            return None
        return self.observe()["objects"][str(name)], centre, half

    def object_points(self, name, *, spacing=0.012):
        """World-frame surface points sampled from all collision geoms of task object ``name``."""
        own = self.kitchen.obj_body_id.get(name)
        if own is None:
            return None
        sim = self.kitchen.sim
        m = getattr(sim.model, "_model", sim.model)
        d = getattr(sim.data, "_data", sim.data)
        parent = np.asarray(m.body_parentid)
        chunks = []
        for g in range(int(m.ngeom)):
            if not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g])):
                continue
            if not self._below(int(m.geom_bodyid[g]), int(own), parent):
                continue
            pos = np.asarray(d.geom_xpos[g], dtype=float)
            R = np.asarray(d.geom_xmat[g], dtype=float).reshape(3, 3)
            gtype = int(m.geom_type[g])
            if gtype == bp.GEOM_MESH:
                mid = int(m.geom_dataid[g])
                if mid < 0:
                    continue
                v0, nv = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                verts = np.asarray(m.mesh_vert[v0:v0 + nv], dtype=float)
                f0, nf = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
                faces = np.asarray(m.mesh_face[f0:f0 + nf], dtype=int) if nf > 0 else None
                local = _sample_mesh_points(verts, faces, spacing=spacing)
            else:
                local = _sample_primitive_points(gtype, m.geom_size[g], float(m.geom_rbound[g]), spacing=spacing)
            if len(local) > 0:
                chunks.append(local @ R.T + pos)
        if not chunks:
            return None
        pts = np.concatenate(chunks, axis=0)
        voxel = min(0.004, max(float(spacing) / 3.0, 1e-3))
        keys = np.floor(pts / voxel).astype(np.int64)
        _, keep = np.unique(keys, axis=0, return_index=True)
        return pts[np.sort(keep)]

    def gripper_axes(self):
        """(approach axis, finger-closing axis, pad midpoint) in the end-effector frame, from the
        finger pads and the gripper's root body."""
        sim = self.kitchen.sim
        gripper = self.kitchen.robots[0].gripper
        gripper = gripper["right"] if isinstance(gripper, dict) else gripper
        pads = [np.mean([sim.data.geom_xpos[sim.model.geom_name2id(g)] for g in gripper.important_geoms[side]], axis=0)
                for side in ("left_fingerpad", "right_fingerpad")]
        mid = (pads[0] + pads[1]) / 2
        root = np.asarray(sim.data.body_xpos[sim.model.body_name2id(gripper.root_body)], dtype=float)
        eef = self.observe()["eef"]
        Re = eef[:3, :3]
        return Re.T @ (mid - root), Re.T @ (pads[1] - pads[0]), Re.T @ (mid - eef[:3, 3])

    def joint_q(self, qpos_adr):
        return float(self.kitchen.sim.data.qpos[int(qpos_adr)])

    def door_touch(self, joint):
        """What the door on hinge ``joint`` touches, apart from the robot: {"contacts": {body:
        [count, deepest penetration (m)]}, "constraint" and "passive": the generalized forces on
        its joint (N m), from contacts and limits, and from damping or springs}."""
        sim = self.kitchen.sim
        m = getattr(sim.model, "_model", sim.model)
        model, data = sim.model, sim.data
        j = int(model.joint_name2id(joint))
        jb = int(m.jnt_bodyid[j])
        parent = np.asarray(m.body_parentid)
        robot = ("robot", "gripper", "mobilebase")
        seen = {}
        for i in range(int(data.ncon)):
            c = data.contact[i]
            g = (int(c.geom1), int(c.geom2))
            bodies = [int(m.geom_bodyid[x]) for x in g]
            mine = [self._below(b, jb, parent) for b in bodies]
            if mine[0] == mine[1]:
                continue
            other = bodies[1] if mine[0] else bodies[0]
            name = model.body_id2name(other) or "<unnamed>"
            if name.startswith(robot):
                continue
            count, depth = seen.get(name, (0, 0.0))
            seen[name] = (count + 1, min(depth, float(c.dist)))
        dof = int(m.jnt_dofadr[j])
        return {"contacts": {k: [n, round(d, 4)] for k, (n, d) in sorted(seen.items())[:4]},
                "constraint": round(float(data.qfrc_constraint[dof]), 3),
                "passive": round(float(data.qfrc_passive[dof]), 3)}

    def grip_state(self):
        """{"width": summed finger joint travel (m), "left"/"right": the bodies each finger touches}."""
        sim = self.kitchen.sim
        model = sim.model
        gripper = self.kitchen.robots[0].gripper
        gripper = gripper["right"] if isinstance(gripper, dict) else gripper
        try:
            width = round(float(sum(abs(float(sim.data.get_joint_qpos(j))) for j in gripper.joints)), 4)
        except Exception:
            width = None
        sides = {}
        for side in ("left", "right"):
            ids = set()
            for key in (f"{side}_finger", f"{side}_fingerpad"):
                for g in gripper.important_geoms.get(key, []):
                    try:
                        ids.add(int(model.geom_name2id(g)))
                    except Exception:
                        pass
            sides[side] = ids
        touched = {"left": set(), "right": set()}
        for i in range(int(sim.data.ncon)):
            c = sim.data.contact[i]
            for mine, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                for side, ids in sides.items():
                    if int(mine) in ids and int(other) not in sides["left"] | sides["right"]:
                        touched[side].add(model.body_id2name(int(model.geom_bodyid[int(other)])) or "<unnamed>")
        return {"width": width, **{k: sorted(v)[:3] for k, v in touched.items()}}

    def robot_contacts(self, top=6):
        """{"robot_body>other_body": count} of the robot's contacts with anything but the floor."""
        sim = self.kitchen.sim
        model = sim.model
        robot = ("robot", "gripper", "mobilebase")
        seen = Counter()
        for i in range(int(sim.data.ncon)):
            c = sim.data.contact[i]
            names = [model.body_id2name(int(model.geom_bodyid[g])) or "" for g in (c.geom1, c.geom2)]
            mine = [n.startswith(robot) for n in names]
            if mine[0] == mine[1]:
                continue
            other = names[1] if mine[0] else names[0]
            if other == "world" or "floor" in other.lower():
                continue
            seen[f"{names[0] if mine[0] else names[1]}>{other or '<unnamed>'}"] += 1
        return dict(seen.most_common(top))

    def ceiling(self, name, points, height):
        """(body, distance) of the nearest collision geom above any of ``points`` within ``height``,
        ignoring the object ``name`` and the robot; None if the space above is free."""
        return self.ray_hit(name, points, (0.0, 0.0, 1.0), height)

    def ray_hit(self, name, points, direction, length):
        """(body, distance) of the nearest collision geom along ``direction`` from any of ``points``
        within ``length``, ignoring the object ``name`` and the robot; None if the way is free."""
        import mujoco

        sim = self.kitchen.sim
        m = getattr(sim.model, "_model", sim.model)
        d = getattr(sim.data, "_data", sim.data)
        obj = self.kitchen.objects.get(name)
        own = self.kitchen.obj_body_id[name] if obj is not None else -1
        parent = np.asarray(m.body_parentid)

        def ignored(geom):
            body = int(m.geom_bodyid[geom])
            if not (int(m.geom_contype[geom]) or int(m.geom_conaffinity[geom])):
                return True   # visual only
            b = body
            while b > 0:
                if b == own:
                    return True
                b = int(parent[b])
            return (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body) or "").startswith(("robot", "gripper", "mobilebase"))

        up = np.asarray(direction, dtype=float)
        up = up / np.linalg.norm(up)
        best = None
        for p in points:
            start, travelled = np.asarray(p, dtype=float).copy(), 0.0
            while travelled < length:
                geom = np.zeros(1, dtype=np.int32)
                dist = mujoco.mj_ray(m, d, start, up, None, 1, -1, geom)
                if dist < 0 or travelled + dist >= length:
                    break
                if ignored(int(geom[0])):
                    travelled += dist + 1e-4
                    start = start + (dist + 1e-4) * up
                    continue
                if best is None or travelled + dist < best[1]:
                    body = int(m.geom_bodyid[int(geom[0])])
                    best = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body) or f"body{body}", travelled + dist)
                break
        return best

    def base_in_contact(self):
        """The mobile base touches anything but the robot and the floor (the world body).

        Returns the first such pair as "base_body>other_body" (truthy), else False.
        """
        sim = self.kitchen.sim
        model = sim.model
        for i in range(int(sim.data.ncon)):
            c = sim.data.contact[i]
            names = [model.body_id2name(int(model.geom_bodyid[g])) or "" for g in (c.geom1, c.geom2)]
            base = [n.startswith("mobilebase") for n in names]
            if not any(base):
                continue
            other = names[1] if base[0] else names[0]
            if other == "world" or "floor" in other.lower() or other.startswith(("mobilebase", "robot", "gripper")):
                continue
            mine = names[0] if base[0] else names[1]
            return f"{mine}>{other or '<unnamed>'}"
        return False

    def step(self, action):
        from robocasa.recovery.openpi_websocket_policy import _convert_action
        from robocasa.recovery.recovery_rollout import _is_task_success, _step_env
        from robocasa.recovery.subtask_eval import get_subtask_eval

        if self.recorder is not None:
            self.recorder.add(self.obs, action, "expert")
        self.obs, reward, done, info = _step_env(self.env, _convert_action(action))
        payload = (info or {}).get("subtask_eval") or get_subtask_eval(self.env) or {}
        predicates = {k: bool((v or {}).get("value")) for k, v in (payload.get("predicates") or {}).items()}
        self.info = {"predicates": predicates, "task_success": bool(_is_task_success(info, reward=reward, env=self.env)),
                     "done": bool(done), "subtask_eval": payload}
        return self.info

    def predicates(self):
        from robocasa.recovery.subtask_eval import get_subtask_eval

        payload = get_subtask_eval(self.env) or {}
        return {k: bool((v or {}).get("value")) for k, v in (payload.get("predicates") or {}).items()}

    def navigation_goal(self, reference):
        from robocasa.utils.env_utils import compute_robot_base_placement_pose

        kind, name = reference
        target = None
        if kind == "fixture":
            fxtr = getattr(self.kitchen, name, None)
        else:
            bid = self.kitchen.obj_body_id[name]
            target = np.asarray(self.kitchen.sim.data.body_xpos[bid], dtype=float)
            fxtr = fixture_holding(self.kitchen, target)
        if fxtr is None:
            return None
        pos, ori = compute_robot_base_placement_pose(self.kitchen, fxtr)
        goal = (float(pos[0]), float(pos[1]), float(ori[2]))
        if target is not None:
            goal = slide_to(goal, np.asarray(fxtr.pos, dtype=float)[:2], target[:2])
        return goal

    def place_goal(self, reference, offset, carried=None):
        """(goal, log) for a drive before a place at ``offset`` (base frame) onto a fixture.

        The fixture's top is its box's hull; the other fixtures at the top's height (a sink, a
        cooktop, a neighbour; not cabinets below it nor wall cabinets above) and the objects near
        that height, apart from what the hand carries, are kept clear (``choose_place_goal``).
        """
        goal = self.navigation_goal(reference)
        if goal is None or reference[0] != "fixture":
            return goal, {}
        fxtr = getattr(self.kitchen, reference[1], None)
        try:
            corners = np.asarray(fxtr.get_ext_sites(all_points=True, relative=False), dtype=float)
        except Exception:
            return goal, {"place_shift": None, "place_error": "no fixture box"}
        top = float(corners[:, 2].max())
        surface = bp.convex_hull(corners)
        own, others = None, []
        for name, f in self.kitchen.fixtures.items():
            if f is fxtr:
                own = str(name)
                continue
            if "floor" in str(name).lower() or "wall" in str(name).lower():
                continue
            try:
                c = np.asarray(f.get_ext_sites(all_points=True, relative=False), dtype=float)
            except Exception:
                continue
            if c[:, 2].max() < top - 0.01 or c[:, 2].min() > top + 0.05:
                continue
            hull = bp.convex_hull(c)
            if len(hull) >= 3:
                others.append((str(name), hull))
        obs = self.observe()
        hand = obs["eef"][:3, 3]
        objects = [(n, T[:2, 3]) for n, T in obs["objects"].items()
                   if n != carried and abs(float(T[2, 3]) - top) < 0.3 and np.linalg.norm(T[:3, 3] - hand) > 0.25]
        obstacles = [(n, p) for n, p in self.obstacles() if n != own]
        goal, log = choose_place_goal(goal, offset, surface, others, objects, obstacles, self.base_shape())
        log["place_offset"] = [round(float(v), 3) for v in offset]
        return goal, log

    def facts(self, task_name):
        from robocasa.utils import object_utils as OU

        obs = self.observe()
        task_objects = [n for n in obs["objects"] if not n.startswith(es.DISTRACTOR_PREFIXES)]
        held_task = []
        for name in task_objects:
            try:
                if OU.check_obj_grasped(self.kitchen, name):
                    held_task.append(name)
            except Exception:
                pass
        held_any, bodies = gripper_holds_any(self.kitchen)
        doors = {spec["fixture"]: self.doors(spec["fixture"]) for (t, _), spec in STAGE_SPECS.items()
                 if t == task_name and spec["kind"] == "fixture"}
        facts = {**obs, "held_task": held_task, "held_any": bool(held_any or held_task), "held_bodies": bodies,
                 "predicates": self.predicates(), "correct_tool": None, "doors": doors}
        if task_name == "CuttingToolSelection":
            facts["correct_tool"] = self.kitchen._CUTTING_MAP[self.kitchen.food]
        return facts


def facts_record(facts):
    """JSON-safe summary of the facts R2a used."""
    rel = {name: relative_pose(facts["base"], T) for name, T in facts["objects"].items()}
    return {"held_task": facts["held_task"], "held_any": facts["held_any"], "held_bodies": facts["held_bodies"],
            "correct_tool": facts["correct_tool"], "predicates": facts["predicates"],
            "mobile": [round(v, 4) for v in facts["mobile"]],
            "doors": {k: [door_record(d) for d in v] for k, v in (facts.get("doors") or {}).items()},
            "objects_in_base_frame": {k: [round(float(x), 4) for x in p] + [round(y, 4)] for k, (p, y) in rel.items()}}


def load_gains(path):
    data = json.loads(Path(path).read_text())
    if not data.get("ok"):
        raise ValueError(f"{path}: the control probe did not pass (ok=false); inspect it before running R2")
    return Gains.from_json(data["gains"])


def _lerobots(tasks, dataset_base, overrides):
    return {t: es.lerobot_dir(t, dataset_base, overrides) for t in tasks}


def _sources_of(programs, library, task_name):
    keys = {tuple(ph["source"]) for p in programs for ph in p["phases"] if ph["phase"] == "track"}
    out = {}
    for task, episode, predicate in keys:
        for src in library.sources(task, predicate):
            if src.episode == episode:
                out[src.key] = src
    return out


def _rel_position(obs):
    """End-effector position in the robot base frame."""
    return (inverse(obs["base"]) @ obs["eef"])[:3, 3]


def probe_world(world, reset):
    """The probe's measurements on ``world``; ``reset()`` puts it back in the probe's start state.

    Zero-motion runs of DRIFT_STEPS (a navigation's length) in each mode give the hand's drift in the
    base frame with no command at all; the executor sends no arm command while the base drives.
    Base-mode runs drive for PROBE_STEPS, then send zero motion for SETTLE_STEPS. The arm may lag
    while the base accelerates (``base_moves_arm``, per step, reported only); what the executor needs
    is that the hand ends where the zero-motion run's hand is after as many steps (``settled``). An
    arm that held its world pose instead would end offset by about the base's travel.
    """
    arm_pos, arm_rot, base = [], [], []
    leaks = {"arm_moves_base": 0.0, "base_moves_arm": 0.0, "base_moves_arm_settled": 0.0}
    base_runs = []
    drift = {}
    for name, mode in (("arm", ARM_MODE), ("base", BASE_MODE)):
        reset()
        p0 = _rel_position(world.observe())
        hold = np.zeros(12)
        hold[11] = mode
        offsets = []
        for _ in range(DRIFT_STEPS):
            world.step(hold)
            offsets.append(_rel_position(world.observe()) - p0)
        norms = [float(np.linalg.norm(o)) for o in offsets]
        drift[name] = {"max": max(norms), "final": norms[-1], "final_vector": [float(v) for v in offsets[-1]],
                       "every_10_steps": norms[9::10], "offsets": offsets}
    control = drift["base"]["offsets"][PROBE_STEPS + SETTLE_STEPS - 1]   # base-mode drift after a base run's length
    for dim in range(9):
        for amp in PROBE_AMPLITUDES:
            for sign in (1.0, -1.0):
                reset()
                start_obs = world.observe()
                a = np.zeros(12)
                if dim < 6:
                    a[dim] = sign * amp
                    a[11] = ARM_MODE
                else:
                    a[7 + dim - 6] = sign * amp
                    a[11] = BASE_MODE
                peak = 0.0
                for t in range(PROBE_STEPS):
                    before = world.observe()
                    world.step(a)
                    after = world.observe()
                    if t == 0:
                        continue  # the first step includes the controller's reaction to the restore
                    Rb = before["base"][:3, :3]
                    if dim < 6:
                        dp = Rb.T @ (after["eef"][:3, 3] - before["eef"][:3, 3])
                        drot = rotvec((Rb.T @ after["eef"][:3, :3]) @ (Rb.T @ before["eef"][:3, :3]).T)
                        unit = np.zeros(3)
                        unit[dim % 3] = sign * amp
                        (arm_pos if dim < 3 else arm_rot).append((unit, dp if dim < 3 else drot))
                        moved = math.hypot(after["mobile"][0] - before["mobile"][0],
                                           after["mobile"][1] - before["mobile"][1])
                        leaks["arm_moves_base"] = max(leaks["arm_moves_base"], moved)
                    else:
                        m0, m1 = before["mobile"], after["mobile"]
                        d = rot_z(-m0[2])[:2, :2] @ np.array([m1[0] - m0[0], m1[1] - m0[1]])
                        d = rot_z(before.get("command_frame_yaw", 0.0))[:2, :2] @ d   # in the command frame
                        unit = np.zeros(3)
                        unit[dim - 6] = sign * amp
                        base.append((unit, np.array([d[0], d[1], wrap(m1[2] - m0[2])])))
                        peak = max(peak, float(np.linalg.norm(_rel_position(after) - _rel_position(before))))
                if dim < 6:
                    continue
                moved_obs = world.observe()
                hold = np.zeros(12)
                hold[11] = BASE_MODE
                for _ in range(SETTLE_STEPS):
                    world.step(hold)
                end_obs = world.observe()
                offset = _rel_position(end_obs) - _rel_position(start_obs)
                settled = float(np.linalg.norm(offset - control))
                m0, m1 = start_obs["mobile"], moved_obs["mobile"]
                base_runs.append({"dim": dim - 6, "amplitude": amp, "sign": sign,
                                  "travel": math.hypot(m1[0] - m0[0], m1[1] - m0[1]),
                                  "turn": abs(wrap(m1[2] - m0[2])), "peak_step_lag": peak,
                                  "offset": float(np.linalg.norm(offset)), "settled": settled})
                leaks["base_moves_arm"] = max(leaks["base_moves_arm"], peak)
                leaks["base_moves_arm_settled"] = max(leaks["base_moves_arm_settled"], settled)
    for d in drift.values():
        del d["offsets"]
    torso = {}
    for mode in (ARM_MODE, BASE_MODE):
        rates = []
        for sign in (1.0, -1.0):
            reset()
            a = np.zeros(12)
            a[10], a[11] = sign * PROBE_AMPLITUDES[-1], mode
            for t in range(PROBE_STEPS):
                before = world.observe()
                world.step(a)
                if t:
                    rates.append((world.observe()["base"][2, 3] - before["base"][2, 3]) / (sign * PROBE_AMPLITUDES[-1]))
        torso[mode] = float(np.mean(rates))
    torso_mode = max(torso, key=lambda m: abs(torso[m]))
    reset()
    M_pos, r2_pos = estimate_gains(arm_pos)
    M_rot, r2_rot = estimate_gains(arm_rot)
    M_base, r2_base = estimate_gains(base)
    torso_gain = torso[torso_mode] if abs(torso[torso_mode]) >= TORSO_MIN_GAIN else 0.0
    gains = Gains(M_pos, M_rot, M_base, torso=torso_gain, torso_mode=torso_mode)
    conds = {k: float(np.linalg.cond(m)) for k, m in (("arm_pos", M_pos), ("arm_rot", M_rot), ("base", M_base))}
    checks = {"fit": min(r2_pos, r2_rot, r2_base) >= PROBE_MIN_R2,
              "conditioning": max(conds.values()) < PROBE_MAX_COND,
              "arm_moves_base": leaks["arm_moves_base"] < ARM_MOVES_BASE_TOL,
              "base_moves_arm": leaks["base_moves_arm_settled"] < ARM_HOLD_TOL,
              "drift": max(d["max"] for d in drift.values()) < DRIFT_TOL}
    backoff = np.zeros(12)
    backoff[7], backoff[11] = -PROBE_AMPLITUDES[-1], BASE_MODE

    def clear_of_contact():   # back away from the start pose's counter before turning
        reset()
        for _ in range(BACKOFF_STEPS):
            world.step(backoff)

    turn = base_frame_after_turn(world, clear_of_contact)
    frame_ok = all(row["unblocked"] >= TURN_MIN_UNBLOCKED and abs(row["median_model_residual"]) <= TURN_FRAME_TOL
                   for row in turn["turns"])
    checks["base_frame"] = bool(frame_ok and turn["start_unblocked"] == len(TURN_DIRECTIONS))
    checks = {k: bool(v) for k, v in checks.items()}
    ok = all(checks.values())
    return {"kind": "r2_control_probe", "gains": gains.to_json(), "base_frame_after_turn": turn, "checks": checks,
            "r2": {"arm_pos": r2_pos, "arm_rot": r2_rot, "base": r2_base}, "condition_numbers": conds,
            "mode_leaks": leaks, "zero_action_drift": drift, "drift_steps": DRIFT_STEPS, "base_runs": base_runs,
            "torso_by_mode": {"arm": torso[ARM_MODE], "base": torso[BASE_MODE]},
            "amplitudes": list(PROBE_AMPLITUDES), "steps": PROBE_STEPS, "settle_steps": SETTLE_STEPS,
            "ok": bool(ok)}


def run_probe(env, output, *, log=print):
    """Measure the per-step motion each unit action produces (arm in base frame, base in mobile frame)."""
    world = SimWorld(env)
    snap = ladder.capture_snapshot(env)

    def reset():
        ladder.restore_world(env, snap)
        reset_controllers(env)
        world.obs = ladder.live_observation(env)

    result = probe_world(world, reset)
    result.update(git_commit=ladder.current_git_commit(), created_at=ladder.utc_now())
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    ladder.atomic_write_json(output, result)
    runs = result["base_runs"]
    summary = {k: result[k] for k in ("ok", "checks", "r2", "condition_numbers", "mode_leaks", "torso_by_mode")}
    summary["zero_action_drift"] = {k: {"max": v["max"], "final": v["final"]}
                                    for k, v in result["zero_action_drift"].items()}
    turn = result["base_frame_after_turn"]
    summary["base_frame_after_turn"] = {
        "start": {k: [round(v["heading"], 3), round(v["distance"], 4), v["blocked"]] for k, v in turn["start"].items()},
        "turns": [{"turned": round(r["median_turned"], 3), "unblocked": r["unblocked"],
                   "median_heading_change": r["median_heading_change"],
                   "median_model_residual": r["median_model_residual"],
                   "max_model_residual": r["max_model_residual"],
                   "directions": {k: [round(d["heading_change"], 3), round(d["model_residual"], 3),
                                      round(d["distance"], 4), d["blocked"]]
                                  for k, d in r["directions"].items()}} for r in turn["turns"]]}
    summary["largest_base_travel"] = max(r["travel"] for r in runs)
    summary["largest_base_turn"] = max(r["turn"] for r in runs)
    log(json.dumps(summary, indent=2))
    return result


RESTORE_PERTURBATIONS = {   # (action index, value, mode), sent for PROBE_STEPS before the second restore
    "none": None,
    "arm_x": (0, 0.5, ARM_MODE),
    "arm_down": (2, -0.5, ARM_MODE),
    "base_x": (7, 0.5, BASE_MODE),
    "base_turn": (9, 0.5, BASE_MODE),
    "torso_up": (10, 0.5, ARM_MODE),
}
RESTORE_HOLD_STEPS = PROBE_STEPS + SETTLE_STEPS


def restore_trials(world, variants):
    """How far the hand moves, with no command, after a restore that follows each perturbation.

    ``variants`` maps a name to a restore callable. A restore that also restored the controllers
    gives the same trace after every perturbation. Each trial: restore, perturb, restore, then
    RESTORE_HOLD_STEPS of zero motion in each mode; offsets in the base frame.
    """
    trials = []
    for name, spec in RESTORE_PERTURBATIONS.items():
        for variant, restore in variants.items():
            for hold_name, hold_mode in (("arm", ARM_MODE), ("base", BASE_MODE)):
                restore()
                if spec is not None:
                    a = np.zeros(12)
                    a[spec[0]], a[11] = spec[1], spec[2]
                    for _ in range(PROBE_STEPS):
                        world.step(a)
                restore()
                start = world.observe()
                p0, m0 = _rel_position(start), start["mobile"]
                hold = np.zeros(12)
                hold[11] = hold_mode
                offsets = []
                for _ in range(RESTORE_HOLD_STEPS):
                    world.step(hold)
                    offsets.append(_rel_position(world.observe()) - p0)
                m1 = world.observe()["mobile"]
                norms = [float(np.linalg.norm(o)) for o in offsets]
                trials.append({"perturbation": name, "variant": variant, "hold_mode": hold_name,
                               "first_step": norms[0], "final": norms[-1], "max": max(norms),
                               "final_vector": [float(v) for v in offsets[-1]],
                               "base_moved": math.hypot(m1[0] - m0[0], m1[1] - m0[1]),
                               "base_turned": abs(wrap(m1[2] - m0[2]))})
    return trials


TURN_DIRECTIONS = {"forward": (7, 1.0), "back": (7, -1.0), "left": (8, 1.0), "right": (8, -1.0)}
TURN_ANGLES = (0.5, -0.5)
BLOCKED_RATIO = 0.5   # a command moving the base less than this share of its motion at the start pose
BACKOFF_STEPS = 40    # probe: back away from the start pose's counter before the turn check
TURN_FRAME_TOL = 0.1  # rad: median gap, after a turn, between a base command's direction and the frame model
DRIVE_SETTLE_STEPS = 10   # zero-motion steps before each drive of the turn check
TURN_MIN_UNBLOCKED = 2


def base_frame_after_turn(world, restore, *, turns=TURN_ANGLES, max_turn_steps=80):
    """Direction of each planar base command in the mobile frame, at the start pose and after turning.

    Commands taken in the current base frame keep their direction after a turn (change 0); commands
    taken in a frame fixed at the episode reset turn against it (change -turn). A command is marked
    blocked, and left out of the median, if the base touches something while it runs (worlds with
    ``base_in_contact``) or moves the base much less than at the start pose.
    """
    contact = getattr(world, "base_in_contact", None)

    def drive(index, sign):
        stop = np.zeros(12)
        stop[11] = BASE_MODE
        for _ in range(DRIVE_SETTLE_STEPS):   # start each drive from rest
            world.step(stop)
        a = np.zeros(12)
        a[index], a[11] = sign * PROBE_AMPLITUDES[-1], BASE_MODE
        obs0 = world.observe()
        m0, f0 = obs0["mobile"], obs0.get("command_frame_yaw", 0.0)
        touched = False
        for _ in range(PROBE_STEPS):
            world.step(a)
            touched = touched or bool(contact and contact())
        m1 = world.observe()["mobile"]
        d = rot_z(-m0[2])[:2, :2] @ np.array([m1[0] - m0[0], m1[1] - m0[1]])
        return math.atan2(d[1], d[0]), float(np.linalg.norm(d)), touched, f0

    def turn_by(angle):
        start_yaw = world.observe()["mobile"][2]
        a = np.zeros(12)
        a[9], a[11] = math.copysign(PROBE_AMPLITUDES[-1], angle), BASE_MODE
        for _ in range(max_turn_steps):
            if abs(wrap(world.observe()["mobile"][2] - start_yaw)) >= abs(angle):
                break
            world.step(a)
        return wrap(world.observe()["mobile"][2] - start_yaw)

    start = {}
    for name, (index, sign) in TURN_DIRECTIONS.items():
        restore()
        start[name] = drive(index, sign)
    out = {"start": {k: {"heading": h, "distance": d, "blocked": bool(t)} for k, (h, d, t, _) in start.items()},
           "start_unblocked": sum(not t for _, _, t, _ in start.values()), "turns": []}
    for angle in turns:
        rows, changes, residuals = {}, [], []
        for name, (index, sign) in TURN_DIRECTIONS.items():
            restore()
            turned = turn_by(angle)
            heading, dist, touched, frame = drive(index, sign)
            change = wrap(heading - start[name][0])
            # The executor's model: commands are taken in the controller's reference heading, so a
            # command's direction in the mobile frame changes by minus the change of command_frame_yaw.
            residual = wrap(change + (frame - start[name][3]))
            blocked = touched or start[name][2] or dist < BLOCKED_RATIO * start[name][1]
            rows[name] = {"turned": turned, "heading_change": change, "model_residual": residual,
                          "distance": dist, "contact": bool(touched), "blocked": bool(blocked)}
            if not blocked:
                changes.append(change)
                residuals.append(residual)
        out["turns"].append({"angle": angle, "directions": rows, "unblocked": len(changes),
                             "median_heading_change": float(np.median(changes)) if changes else None,
                             "median_model_residual": float(np.median(residuals)) if residuals else None,
                             "max_model_residual": float(np.max(np.abs(residuals))) if residuals else None,
                             "median_turned": float(np.median([r["turned"] for r in rows.values()]))})
    return out


_CONTROLLER_KEYS = ("goal", "init", "origin", "mode", "frame", "type", "ref", "last", "interp")


def _small(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return arr.round(6).reshape(-1).tolist() if arr.size <= 16 else None


def controller_inventory(env):
    """Class and goal/frame-like attributes of every part controller (robosuite internals, best effort)."""
    kitchen = _kitchen(env)
    out = []
    for i, robot in enumerate(getattr(kitchen, "robots", [])):
        cc = getattr(robot, "composite_controller", None)
        entry = {"robot": i, "composite": type(cc).__name__ if cc is not None else None, "parts": {}}
        for name, ctrl in (getattr(cc, "part_controllers", None) or {}).items():
            attrs = {}
            for key, value in sorted(vars(ctrl).items()):
                if any(k in key.lower() for k in _CONTROLLER_KEYS):
                    v = _small(value)
                    if v is not None or value is None:
                        attrs[key] = v
            entry["parts"][str(name)] = {"class": type(ctrl).__name__,
                                         "has_reset_goal": hasattr(ctrl, "reset_goal"), "attributes": attrs}
        out.append(entry)
    return out


def reset_controllers(env):
    """Point the arm and torso goals at the current state after a state-only restore.

    robosuite's own ``reset_goal`` is not used for the arm: it stores the world-frame hand pose in a
    goal that a base-frame (``input_ref_frame="base"``) controller reads in the base frame, and in
    base mode the arm holds that goal. The base controller's heading reference (``init_ori``, set at
    the episode reset) is left alone, as in the original rollout; only its velocity goal is zeroed.
    """
    kitchen = _kitchen(env)
    done = {}
    for robot in getattr(kitchen, "robots", []):
        cc = robot.composite_controller
        cc.update_state()
        for name, ctrl in cc.part_controllers.items():
            name = str(name)
            ctrl.update(force=True)
            if name in getattr(cc, "arms", ()) or hasattr(ctrl, "goal_pos"):
                ref_pos, ref_ori = np.asarray(ctrl.ref_pos), np.asarray(ctrl.ref_ori_mat)
                if getattr(ctrl, "input_ref_frame", "world") == "base":
                    R0, p0 = np.asarray(ctrl.origin_ori), np.asarray(ctrl.origin_pos)
                    ctrl.goal_pos, ctrl.goal_ori = R0.T @ (ref_pos - p0), R0.T @ ref_ori
                else:
                    ctrl.goal_pos, ctrl.goal_ori = ref_pos.copy(), ref_ori.copy()
                done[name] = "arm goal = current hand pose"
            elif hasattr(ctrl, "goal_qpos"):
                ctrl.goal_qpos = np.array(ctrl.joint_pos)
                done[name] = "joint goal = current position"
            elif hasattr(ctrl, "goal_qvel") and hasattr(ctrl, "init_ori"):
                ctrl.goal_qvel = np.zeros(len(np.atleast_1d(ctrl.goal_qvel)))
                done[name] = "base velocity goal = 0 (heading reference kept)"
    return done


def run_restore_probe(env, output, *, log=print):
    """Diagnostic: does ``restore_world`` leave controller state from the previous run behind?"""
    world = SimWorld(env, reset=False)
    snap = ladder.capture_snapshot(env)
    kitchen = _kitchen(env)
    model_xml, ep_meta = kitchen.sim.model.get_xml(), json.dumps(kitchen.get_ep_meta())

    def plain():
        ladder.restore_world(env, snap)
        world.obs = ladder.live_observation(env)

    def reset():
        ladder.restore_world(env, snap)
        reset_controllers(env)
        world.obs = ladder.live_observation(env)

    def full():
        ladder._env_method(env, "reset_to")({"model": model_xml, "states": snap["states"], "ep_meta": ep_meta})
        reset_controllers(env)
        world.obs = ladder.live_observation(env)

    result = {"kind": "r2_restore_probe", "inventory_fresh": controller_inventory(env)}
    plain()
    a = np.zeros(12)
    a[0], a[11] = 0.5, ARM_MODE
    for _ in range(PROBE_STEPS):
        world.step(a)
    plain()
    result["inventory_after_arm_move_and_restore"] = controller_inventory(env)
    result["reset_parts"] = reset_controllers(env)
    result["inventory_after_reset_controllers"] = controller_inventory(env)
    variants = {"plain": plain, "reset": reset, "full": full}
    result["trials"] = restore_trials(world, variants)
    result["base_frame_after_turn"] = {"plain": base_frame_after_turn(world, plain)}
    plain()
    result.update(hold_steps=RESTORE_HOLD_STEPS, git_commit=ladder.current_git_commit(), created_at=ladder.utc_now())
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    ladder.atomic_write_json(output, result)
    log("perturbation  variant  hold  first_step  final  max   (mm)")
    for t in result["trials"]:
        log(f"{t['perturbation']:<12}  {t['variant']:<7}  {t['hold_mode']:<4}  {1e3 * t['first_step']:9.2f}  "
            f"{1e3 * t['final']:6.2f}  {1e3 * t['max']:5.2f}")
    turn = result["base_frame_after_turn"]["plain"]
    log("start pose: " + "  ".join(f"{k} {v['heading']:+.3f} rad {1e3 * v['distance']:.1f} mm{' BLOCKED' if v['blocked'] else ''}"
                                   for k, v in turn["start"].items()))
    for row in turn["turns"]:
        log(f"after turning {row['median_turned']:+.3f} rad: median heading change "
            f"{row['median_heading_change'] if row['median_heading_change'] is None else round(row['median_heading_change'], 3)}; "
            + "  ".join(f"{k} {v['heading_change']:+.3f} rad {1e3 * v['distance']:.1f} mm{' BLOCKED' if v['blocked'] else ''}"
                        for k, v in row["directions"].items()))
    log(json.dumps({"reset_parts": result["reset_parts"]}, indent=1))
    return result


def _make_env(task, split, seed, env_interface="gym"):
    from robocasa.recovery.evaluate_recovery_benchmark import make_env

    return make_env(task, env_interface=env_interface, split=split, seed=int(seed), enable_render=True)


def convention_residual(world_obs, named):
    """Max abs difference between the live observation state and the demo's LeRobot state."""
    keys = {"base_position": "state.base_position", "end_effector_position_relative":
            "state.end_effector_position_relative"}
    diffs = [float(np.max(np.abs(np.asarray(world_obs[v]).reshape(-1) - np.asarray(named[k]).reshape(-1))))
             for k, v in keys.items()]
    for k, v in (("base_rotation", "state.base_rotation"),
                 ("end_effector_rotation_relative", "state.end_effector_rotation_relative")):
        q1, q2 = np.asarray(world_obs[v]).reshape(-1), np.asarray(named[k]).reshape(-1)
        diffs.append(float(min(np.max(np.abs(q1 - q2)), np.max(np.abs(q1 + q2)))))
    return max(diffs)


def run_self_replay(index_dir, output_dir, gains_path, *, tasks=es.PILOT_TASKS, dataset_base=None,
                    lerobot_overrides=None, demos=SELF_REPLAY_DEMOS, resume=False, stages=None,
                    action_replay=False, videos=0, log=print):
    """Each stage's own demos from their own state at the segment start (target kitchens).

    ``stages``: only these ``TASK:predicate`` stages. ``action_replay``: also replay the demo's own
    actions open loop from the same restore (a control: it separates restore and executor problems).
    ``videos``: videos of the first ``videos`` demos per stage under ``videos/``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gains = load_gains(gains_path)
    library = SourceLibrary(index_dir, _lerobots(tasks, dataset_base, lerobot_overrides))
    out_path = output_dir / "self_replay.jsonl"
    done = {(r["task_name"], r["predicate"], r["episode"]) for r in ladder.read_jsonl(out_path)} if resume else set()
    if out_path.exists() and not resume:
        raise FileExistsError(f"{out_path} exists; pass --resume")
    wanted = None if not stages else {tuple(s.split(":", 1)) for s in stages}
    for task in tasks:
        env = None
        try:
            for (t, predicate), spec in STAGE_SPECS.items():
                if (t != task or spec["kind"] == "set_aside" or (t, predicate) in EXCLUDED_STAGES
                        or (wanted is not None and (t, predicate) not in wanted)):
                    continue
                found = library.sources(task, predicate)[: int(demos)]
                if not found and (task, predicate, None) not in done:
                    record = {"task_name": task, "predicate": predicate, "episode": None, "no_sources": True,
                              "stage_completed": False, "true_at_start_share": true_at_start_share(
                                  library.rows, task, predicate), "created_at": ladder.utc_now()}
                    ladder.append_jsonl(out_path, record)
                    log(f"[self-replay] {task}:{predicate} no sources "
                        f"(true at start in {record['true_at_start_share']} of the clean demos)")
                for n, src in enumerate(found):
                    if (task, predicate, src.episode) in done:
                        continue
                    record = {"task_name": task, "predicate": predicate, "episode": src.episode,
                              "target": src.target, "created_at": ladder.utc_now(),
                              "segment_frames": src.end - src.start,
                              "first_true_after_end": None if src.first_true is None
                              else int(src.first_true - (src.segment_end or src.end))}
                    video = output_dir / "videos" / task / predicate / f"episode_{int(src.episode):06d}"
                    try:
                        if env is None:
                            env = _make_env(task, "target", 0)
                            env.reset()   # gymnasium refuses step() before the outer reset()
                        states, ep_meta, model_xml = es.load_episode(library.lerobots[task], src.episode)

                        def restore(name):
                            ladder._env_method(env, "reset_to")({"model": model_xml, "states": states[src.start],
                                                                 "ep_meta": json.dumps(ep_meta)})
                            rec = None
                            if n < int(videos) and not video.with_name(video.name + name).exists():
                                rec = AttemptRecorder(video.with_name(video.name + name))
                            return SimWorld(env, recorder=rec)

                        world = restore("")
                        record["convention_residual"] = convention_residual(
                            world.obs, library.named_state(task, src.episode, src.start))
                        if record["convention_residual"] > CONVENTION_TOL:
                            record["error"] = "convention_mismatch"
                        else:
                            facts = world.facts(task)
                            phases = stage_phases(src, spec, src.target, 0, navigate_to_fixture=False)
                            program = {"phases": phases}
                            run = ExpertRun(world, gains, {src.key: src}, predicate,
                                            cap=program_cap(program, {src.key: src}), budget=10 ** 6)
                            record.update(run.run(phases))
                            record["facts"] = facts_record(facts)
                            _finish_recording(world, record, video, "")
                            if action_replay:
                                world = restore("_actions")
                                record["action_replay"] = replay_actions(world, src, predicate)
                                _finish_recording(world, record["action_replay"], video, "_actions")
                    except Exception:
                        record["error"] = traceback.format_exc()
                        record.setdefault("stage_completed", False)
                        ladder._close(env, None)
                        env = None
                    record.setdefault("stage_completed", False)
                    ladder.append_jsonl(out_path, record)
                    replayed = record.get("action_replay")
                    log(f"[self-replay] {task}:{predicate} ep {src.episode} completed={record['stage_completed']}"
                        f" stop={record.get('stop')}"
                        f"{'' if replayed is None else ' actions=' + str(replayed['stage_completed'])}"
                        f"{' ERROR ' + record['error'].splitlines()[-1] if record.get('error') else ''}")
        finally:
            ladder._close(env, None)
    expected = [k for k in self_replay_stages(tasks) if wanted is None or k in wanted]
    summary = self_replay_summary(ladder.read_jsonl(out_path), expected=expected)
    ladder.atomic_write_json(output_dir / "self_replay_summary.json", summary)
    log(json.dumps({k: summary[k] for k in ("passed", "failing")}, indent=2))
    return summary


def _finish_recording(world, record, video, suffix):
    if world.recorder is not None:
        world.recorder.finish({"stage_completed": record.get("stage_completed"), "stop": record.get("stop")})
        record["recording"] = str(video.with_name(video.name + suffix))
        world.recorder = None


def source_door(world, fixture, restore_end):
    """(door, log) of the door a restored source opens: the fixture joint that moves most between
    the restored step start and ``restore_end()`` (which restores the segment's end)."""
    before = {d["role"]: d for d in world.doors(fixture)}
    restore_end()
    after = {d["role"]: d for d in world.doors(fixture)}
    moved = {r: abs(after[r]["q"] - d["q"]) for r, d in before.items() if r in after}
    if not moved:
        return None, {"error": f"no hinge or slide joints on {fixture}"}
    role = max(moved, key=moved.get)
    return before[role], {"moved": round(moved[role], 4), "q_end": round(after[role]["q"], 4),
                          "doors": sorted(before)}


def source_q_track(states, door, src, start_frame, end_frame, q_end):
    """The source door's joint at each source frame, read from the demo's flattened states.

    The joint's state column (MuJoCo's [time, qpos, qvel] layout, else qpos first) must agree with
    the restored simulator at the step start and the segment end; otherwise ``q_track`` is None.
    """
    states = np.asarray(states, dtype=float)
    adr = door.get("qpos_adr")
    if adr is None or q_end is None:
        return {"q_track": None, "q_track_start": int(src.start), "q_track_error": "no joint address"}
    for offset in (1, 0):
        col = int(adr) + offset
        if col >= states.shape[1]:
            continue
        if (abs(states[start_frame, col] - door["q"]) < DOOR_Q_TOL
                and abs(states[end_frame, col] - float(q_end)) < DOOR_Q_TOL):
            hi = min(int(src.end), len(states))
            return {"q_track": [round(float(v), 5) for v in states[int(src.start):hi, col]],
                    "q_track_start": int(src.start), "q_track_column": col}
    return {"q_track": None, "q_track_start": int(src.start), "q_track_error": "states disagree with the restore"}


def measure_source_doors(library, task, cache_path, *, make_env=None, max_sources=DOOR_SOURCES_MAX, log=print):
    """The door each fixture-stage source of ``task`` opened, from its demo restored once (cached).

    The first ``max_sources`` sources per stage are measured; the others have no door and rank
    last. Rows go to ``cache_path`` (JSONL) and into ``library.doors``; rows already there are reused.
    The door is read at the source's first manipulation step, at its closed configuration.
    """
    cache_path = Path(cache_path)
    have = {(r["task_name"], int(r["episode"]), r["predicate"]): r for r in ladder.read_jsonl(cache_path)
            if r.get("door_format") == DOOR_FORMAT}   # older rows lack the joint track: measured again
    library.doors.update({k: door_from_record(r["door"]) for k, r in have.items() if r.get("door")})
    todo = [(src, spec) for (t, predicate), spec in STAGE_SPECS.items() if t == task and spec["kind"] == "fixture"
            for src in library.sources(task, predicate)[: int(max_sources)] if src.key not in have]
    if not todo:
        return
    env = None
    try:
        env = (make_env or (lambda: _make_env(task, "target", 0)))()
        env.reset()   # gymnasium refuses step() before the outer reset()
        reset_to = ladder._env_method(env, "reset_to")
        for src, spec in todo:
            rec = {"task_name": task, "episode": int(src.episode), "predicate": src.predicate,
                   "fixture": spec["fixture"], "door_format": DOOR_FORMAT, "created_at": ladder.utc_now()}
            try:
                states, ep_meta, model_xml = es.load_episode(library.lerobots[task], src.episode)
                first = next((st for st in src.steps if st.kind != NAVIGATE), src.steps[0])
                reset_to({"model": model_xml, "states": states[first.start], "ep_meta": json.dumps(ep_meta)})
                end = min(int(src.segment_end or src.end), len(states)) - 1
                door, info = source_door(SimWorld(env, reset=False), spec["fixture"],
                                         lambda: reset_to({"states": states[end]}))
                rec.update(info)
                if door is not None:
                    door.update(source_q_track(states, door, src, first.start, end, info.get("q_end")))
                    rec["q_track_ok"] = door["q_track"] is not None
                    rec["door"] = door_record(door)
                    library.doors[src.key] = door
                    src.door = door
            except Exception:
                rec["error"] = traceback.format_exc()
            ladder.append_jsonl(cache_path, rec)
            log(f"[doors] {task}:{src.predicate} ep {src.episode} "
                + (f"{rec['door']['role']} {rec['door']['type']} side={rec['door']['side']} "
                   f"r={rec['door']['radius']:.3f} moved={rec['moved']} q_track={rec['q_track_ok']}" if rec.get("door")
                   else "ERROR " + rec["error"].strip().splitlines()[-1]))
    finally:
        ladder._close(env, None)


def transfer_stages(task_name, required):
    return [p for p in required if (task_name, p) in STAGE_SPECS and (task_name, p) != WRONG_TOOL_STAGE
            and (task_name, p) not in EXCLUDED_STAGES]


def run_transfer(index_dir, output_dir, gains_path, *, tasks=es.PILOT_TASKS, dataset_base=None,
                 lerobot_overrides=None, resets=TRANSFER_RESETS, base_seed=TRANSFER_BASE_SEED, split="pretrain",
                 resume=False, doors_path=None, videos=0, log=print):
    """Every stage in order from fresh pretrain-split resets, sources from the target demos.

    ``videos``: record the first ``videos`` resets per task under ``videos/<task>/seed_<seed>``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gains = load_gains(gains_path)
    library = SourceLibrary(index_dir, _lerobots(tasks, dataset_base, lerobot_overrides))
    out_path = output_dir / "transfer.jsonl"
    if out_path.exists() and not resume:
        raise FileExistsError(f"{out_path} exists; pass --resume")
    done = {(r["task_name"], int(r["environment_seed"])) for r in ladder.read_jsonl(out_path)}
    for task in tasks:
        measure_source_doors(library, task, doors_path or output_dir / "source_doors.jsonl", log=log)
        env = None
        try:
            for i in range(int(resets)):
                seed = int(base_seed) + i
                if (task, seed) in done:
                    continue
                record = {"task_name": task, "environment_seed": seed, "stages": [], "created_at": ladder.utc_now()}
                try:
                    if env is None:
                        env = _make_env(task, split, base_seed)
                    env.reset(seed=seed)
                    video = output_dir / "videos" / task / f"seed_{seed}"
                    world = SimWorld(env, recorder=AttemptRecorder(video)
                                     if i < int(videos) and not video.exists() else None)
                    from robocasa.recovery.subtask_eval import get_subtask_eval

                    required = list((get_subtask_eval(env) or {}).get("required_predicates") or [])
                    for k, predicate in enumerate(transfer_stages(task, required)):
                        facts = world.facts(task)
                        if facts["predicates"].get(predicate):
                            record["stages"].append({"predicate": predicate, "stage_completed": True,
                                                     "already_true": True})
                            continue
                        programs = plan_attempts(task, predicate, facts, library, n=i + 1)
                        program = programs[i]
                        sources = _sources_of([program], library, task)
                        run = ExpertRun(world, gains, sources, predicate, cap=program_cap(program, sources),
                                        budget=10 ** 6, scripted_grasp=True, scripted_door=True)
                        result = run.run(program["phases"])
                        if result["stage_completed"] and world.facts(task)["held_any"]:
                            ExpertRun(world, gains, sources, None, cap=10 ** 6, budget=10 ** 6).run([{"phase": "release"}])
                        record["stages"].append({"predicate": predicate, "source": program["source"],
                                                 "rank_distance": program["rank_distance"], **result})
                        if not result["stage_completed"]:
                            break
                    _finish_recording(world, {"stage_completed": all(s["stage_completed"] for s in record["stages"]),
                                              "stop": record["stages"][-1].get("stop") if record["stages"] else None},
                                      video, "")
                    if i < int(videos):
                        record["recording"] = str(video)
                except Exception:
                    record["error"] = traceback.format_exc()
                    recorder = getattr(locals().get("world"), "recorder", None)
                    if recorder is not None:
                        recorder.abort()
                    ladder._close(env, None)
                    env = None
                ladder.append_jsonl(out_path, record)
                log(f"[transfer] {task} seed={seed} " + " ".join(
                    f"{s['predicate']}={'ok' if s['stage_completed'] else 'no'}" for s in record["stages"])
                    + (" ERROR" if record.get("error") else ""))
        finally:
            ladder._close(env, None)
    summary = transfer_summary(ladder.read_jsonl(out_path))
    ladder.atomic_write_json(output_dir / "transfer_summary.json", summary)
    log(json.dumps({k: summary[k] for k in ("passed", "failing")}, indent=2))
    return summary


def continue_with_policy(env, policy, world, *, instruction, budget_left, seed, required, recorder=None):
    """XR-1 from the expert's end state: task instruction, context reset, until success or the budget."""
    from robocasa.recovery.recovery_rollout import _is_task_success, _step_env, call_policy, set_observation_instruction

    ladder.reset_policy(policy)
    ladder.seed_policy(policy, seed)
    obs = world.obs
    success, steps = False, 0
    for step in range(max(0, int(budget_left))):
        action = call_policy(policy, set_observation_instruction(obs, instruction), instruction=instruction)
        if recorder is not None:
            recorder.add(obs, action, "policy")
        obs, reward, done, info = _step_env(env, action)
        steps = step + 1
        if _is_task_success(info, reward=reward, env=env):
            success = True
            break
        if done:
            break
    world.obs = obs
    return {"policy_steps": steps, "success": success}


def run_gate_r(source_runs, alarms_path, audit_dir, index_dir, output_dir, gains_path, *, dataset_base=None,
               lerobot_overrides=None, attempts=ATTEMPTS_PER_STATE, host=None, port=None, scene_tolerance=1e-6,
               policy_args=None, shard_index=0, num_shards=1, record=True, resume=False, max_errors=20,
               doors_path=None, log=print):
    from robocasa.recovery import alarm_branching as ab

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gains = load_gains(gains_path)
    states, _ = es.load_r0(audit_dir)
    class2 = [s for s in states if s["class"] == "recoverable"]
    if any(s["stage"] == es.ALL_LATCHED for s in class2):
        raise ValueError("class-2 states without a stage; rerun R1 coverage with Amendment 2")
    source_config, parents = ab.load_sources(source_runs)
    config = ab.branch_config(source_config, k_branches=attempts, policy_args=policy_args,
                              budget_mode="fixed_fraction", budget_fraction=BUDGET_FRACTION)
    alarms = {r["parent_id"]: r for r in ladder.read_jsonl(alarms_path)}
    horizons = {s["task_name"]: int(parents[s["parent_id"]][1]["horizon"]) for s in class2}
    tasks = sorted(ladder.shard_tasks(sorted(horizons), horizons, int(num_shards), int(shard_index)))
    class2 = [s for s in class2 if s["task_name"] in tasks]
    library = SourceLibrary(index_dir, _lerobots(tasks, dataset_base, lerobot_overrides))
    runtime = ladder.Runtime(config, host=host, port=port)
    out_path = output_dir / "attempts.jsonl"
    if out_path.exists() and not resume:
        raise FileExistsError(f"{out_path} exists; pass --resume")
    plan_path = output_dir / "gate_r_plan.json"
    plan = {
        "kind": "r2_gate_r_plan", "plan_doc": "docs/recovery_harvest_finetune_plan.md",
        "source_runs": [str(Path(d).resolve()) for d in source_runs], "alarms": str(Path(alarms_path).resolve()),
        "audit_dir": str(Path(audit_dir).resolve()), "index_dir": str(Path(index_dir).resolve()),
        "gains": json.loads(Path(gains_path).read_text())["gains"], "attempts": int(attempts),
        "budget_fraction": BUDGET_FRACTION, "threshold": GATE_R_MIN_SHARE, "record": bool(record),
        "states": [s["parent_id"] for s in class2], "git_commit": ladder.current_git_commit(),
        "created_at": ladder.utc_now()}
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        frozen = ("source_runs", "alarms", "audit_dir", "index_dir", "gains", "attempts", "states", "record")
        diffs = sorted(k for k in frozen if previous.get(k) != plan[k])
        if diffs:
            raise ValueError(f"resume differs from the registered Gate R plan in {diffs}")
    else:
        ladder.atomic_write_json(plan_path, plan)
    done = {(r["parent_id"], int(r["k"])) for r in ladder.read_jsonl(out_path)}
    errors = 0
    base_seed, protocol = int(config["base_seed"]), config["seed_protocol"]
    for task in tasks:
        measure_source_doors(library, task, doors_path or output_dir / "source_doors.jsonl", log=log)
        wanted = {}
        for s in class2:
            if s["task_name"] != task:
                continue
            run_dir, parent = parents[s["parent_id"]]
            wanted[int(parent["environment_seed"])] = (s, run_dir, parent)
        env = policy = None
        try:
            for seed in range(base_seed, max(wanted) + 1):
                if protocol == "fresh_env":
                    if seed not in wanted:
                        continue
                    ladder._close(env, policy)
                    env = runtime.make_env(task, seed)
                    policy = runtime.make_policy(env)
                    env.reset()
                else:
                    if env is None:
                        env = runtime.make_env(task, base_seed)
                        policy = runtime.make_policy(env)
                    env.reset(seed=seed)
                if seed not in wanted:
                    continue
                state, run_dir, parent = wanted[seed]
                pid = state["parent_id"]
                todo = [k for k in range(int(attempts)) if (pid, k) not in done]
                if not todo:
                    continue
                rollout = ab.load_rollout(run_dir, parent)
                residual = ladder.state_residual(env, rollout["snapshots"][0]["states"])
                if residual > scene_tolerance:
                    log(f"[gate-r] {task} {pid}: scene mismatch ({residual:.3g}); skipped")
                    continue
                alarm = alarms[pid]
                snap = rollout["snapshots"][int(alarm["alarm_snapshot_index"])]
                horizon = int(parent["horizon"])
                budget = ladder.branch_budget(horizon, snap["step"], config, task)
                instruction = rollout["instruction"] or ladder.env_instruction(env, None)
                programs = None
                for k in todo:
                    record = {"parent_id": pid, "task_name": task, "stage": state["stage"],
                              "stage_source": state["stage_source"], "k": k, "environment_seed": seed,
                              "alarm_step": int(snap["step"]), "budget_steps": int(budget),
                              "created_at": ladder.utc_now()}
                    started = time.time()
                    recorder = None
                    try:
                        ladder.restore_world(env, snap)
                        ladder._refresh_sim_visuals(env, num_forwards=3)
                        if record:
                            rel = Path("recordings") / pid / f"k{k:02d}"
                            if (output_dir / rel).exists():   # recorded, but the run stopped before logging it
                                import shutil

                                shutil.rmtree(output_dir / rel)
                            recorder = AttemptRecorder(output_dir / rel)
                        world = SimWorld(env, recorder=recorder)
                        facts = world.facts(task)
                        if programs is None:
                            programs = plan_attempts(task, state["stage"], facts, library, n=int(attempts))
                        program = programs[k]
                        sources = _sources_of([program], library, task)
                        run = ExpertRun(world, gains, sources, state["stage"], cap=program_cap(program, sources),
                                        budget=budget, scripted_grasp=True, scripted_door=True)
                        result = run.run(program["phases"])
                        record.update({"source": program["source"], "rank_distance": program["rank_distance"],
                                       "facts": facts_record(facts), **result})
                        if result["task_success"]:
                            record.update({"policy_steps": 0, "success": True})
                        else:
                            world.recorder = None   # the continuation records its own frames
                            record.update(continue_with_policy(
                                env, policy, world, instruction=instruction, budget_left=budget - result["expert_steps"],
                                seed=ladder.stable_seed(pid, "r2", k), required=rollout["required_subtasks"],
                                recorder=recorder))
                        record["steps_used"] = record["expert_steps"] + record["policy_steps"]
                        if recorder is not None:
                            record["recorded_frames"] = recorder.finish({
                                "parent_id": pid, "task_name": task, "stage": state["stage"], "k": k,
                                "instruction": instruction, "source": record.get("source"),
                                "success": record["success"], "stage_completed": record["stage_completed"],
                                "expert_steps": record["expert_steps"], "policy_steps": record["policy_steps"],
                                "git_commit": ladder.current_git_commit()})
                            record["recording"] = str(rel)
                    except KeyboardInterrupt:
                        raise
                    except Exception:
                        errors += 1
                        if recorder is not None:
                            recorder.abort()
                        record.update({"error": traceback.format_exc(), "success": False,
                                       "stage_completed": False})
                    record["wall_seconds"] = time.time() - started
                    ladder.append_jsonl(out_path, record)
                    log(f"[gate-r] {task} {pid} k={k} expert={record.get('stage_completed')} "
                        f"success={record.get('success')}{' ERROR' if record.get('error') else ''}")
                    if errors >= max_errors:
                        raise RuntimeError(f"stopping after {errors} errors (see {out_path})")
        finally:
            ladder._close(env, policy)
    result = gate_r(ladder.read_jsonl(out_path), class2)
    ladder.atomic_write_json(output_dir / "gate_r.json", result)
    write_gate_r_md(result, output_dir / "gate_r.md")
    log(json.dumps({k: result[k] for k in ("passed", "share", "expert_rate", "full_rate")}, indent=2))
    return result


def write_gate_r_md(result, path):
    lines = ["# R2: Gate R", "",
             f"**{'Passed' if result['passed'] else 'Not passed'}**: {result['states_with_success']} of "
             f"{result['class2_states']} class-2 states have a full-task success among their attempts "
             f"(share {result['share']}, threshold {result['threshold']}).", "",
             f"Attempts: {result['attempts']}. Expert rate (stuck stage completed): {result['expert_rate']}. "
             f"Full rate (task success): {result['full_rate']}.", "",
             "| State | Task | Stage | Attempts | Expert completed | Successes | Errors |",
             "|---|---|---|---:|---:|---:|---:|"]
    for s in result["states"]:
        lines.append(f"| `{s['parent_id']}` | {s['task_name']} | `{s['stage']}` | {s['attempts']} | "
                     f"{s['expert_completed']} | {s['successes']} | {s['errors']} |")
    Path(path).write_text("\n".join(lines) + "\n")


# ---- CLI ----------------------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def data_args(p):
        p.add_argument("--index-dir", required=True, type=Path, help="R1 expert_segments index")
        p.add_argument("--dataset-base", type=Path, help="RoboCasa dataset root (holds v1.0/target/composite)")
        p.add_argument("--lerobot", nargs="*", default=[], help="TASK=PATH overrides of the LeRobot folder")
        p.add_argument("--gains", required=True, type=Path, help="probe-controls output")
        p.add_argument("--output-dir", required=True, type=Path)
        p.add_argument("--resume", action="store_true")

    p = sub.add_parser("probe-controls", help="measure action -> motion gains (simulator)")
    p.add_argument("--task", default="ArrangeTea")
    p.add_argument("--split", default="pretrain")
    p.add_argument("--seed", type=int, default=TRANSFER_BASE_SEED)
    p.add_argument("--output", required=True, type=Path)
    p = sub.add_parser("probe-restore", help="diagnostic: controller state left behind by a restore (simulator)")
    p.add_argument("--task", default="ArrangeTea")
    p.add_argument("--split", default="pretrain")
    p.add_argument("--seed", type=int, default=TRANSFER_BASE_SEED)
    p.add_argument("--output", required=True, type=Path)
    p = sub.add_parser("self-replay", help="executor check 1: own segment from own state (simulator)")
    data_args(p)
    p.add_argument("--tasks", nargs="*", default=list(es.PILOT_TASKS))
    p.add_argument("--demos", type=int, default=SELF_REPLAY_DEMOS)
    p.add_argument("--stages", nargs="*", default=None, help="only these TASK:predicate stages")
    p.add_argument("--action-replay", action="store_true", help="also replay the demo's own actions (control)")
    p.add_argument("--record", type=int, default=0, help="videos of the first N demos per stage")
    p = sub.add_parser("transfer", help="executor check 2: fresh pretrain-split resets (simulator)")
    data_args(p)
    p.add_argument("--tasks", nargs="*", default=list(es.PILOT_TASKS))
    p.add_argument("--resets", type=int, default=TRANSFER_RESETS)
    p.add_argument("--doors", type=Path, help="cache of the doors fixture sources open (default: in --output-dir)")
    p.add_argument("--record", type=int, default=0, help="videos of the first N resets per task")
    p = sub.add_parser("gate-r", help="expert + XR-1 at the class-2 alarm states (simulator + policy server)")
    data_args(p)
    p.add_argument("--source-runs", nargs="+", required=True, type=Path)
    p.add_argument("--alarms", required=True, type=Path, help="hs_p_alarm score-ladder rows")
    p.add_argument("--audit-dir", required=True, type=Path, help="R0 audit (decide has run)")
    p.add_argument("--attempts", type=int, default=ATTEMPTS_PER_STATE)
    p.add_argument("--doors", type=Path, help="cache of the doors fixture sources open (default: in --output-dir)")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--policy-arg", action="append", default=[], help="key=value passed to the policy factory")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--no-record", action="store_true", help="outcomes only, no videos or frames")
    p = sub.add_parser("export-lerobot", help="recorded Gate R attempts -> LeRobot folders per task (no simulator)")
    p.add_argument("--gate-r", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--include", choices=("success", "all"), default="success")
    p.add_argument("--link", action="store_true", help="hard-link the videos instead of copying")
    p = sub.add_parser("analyze", help="recompute the summaries from the records (no simulator)")
    p.add_argument("--self-replay", type=Path)
    p.add_argument("--transfer", type=Path)
    p.add_argument("--gate-r", type=Path)
    p.add_argument("--audit-dir", type=Path)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command in ("probe-controls", "probe-restore"):
        env = _make_env(args.task, args.split, args.seed)
        env.reset(seed=args.seed)
        try:
            (run_probe if args.command == "probe-controls" else run_restore_probe)(env, args.output)
        finally:
            ladder._close(env, None)
        return
    if args.command == "export-lerobot":
        print(json.dumps(export_lerobot(args.gate_r, args.output_dir, include=args.include, copy=not args.link),
                         indent=2))
        return
    if args.command == "analyze":
        out = {}
        if args.self_replay:
            out["self_replay"] = self_replay_summary(ladder.read_jsonl(Path(args.self_replay) / "self_replay.jsonl"))
        if args.transfer:
            out["transfer"] = transfer_summary(ladder.read_jsonl(Path(args.transfer) / "transfer.jsonl"))
        if args.gate_r:
            if not args.audit_dir:
                raise SystemExit("--gate-r needs --audit-dir")
            states, _ = es.load_r0(args.audit_dir)
            attempts = []
            for path in sorted(Path(args.gate_r).glob("**/attempts.jsonl")):
                attempts.extend(ladder.read_jsonl(path))
            out["gate_r"] = gate_r(attempts, [s for s in states if s["class"] == "recoverable"])
        print(json.dumps(out, indent=2, default=ladder.json_default))
        return
    common = dict(dataset_base=args.dataset_base, lerobot_overrides=es._overrides(args.lerobot), resume=args.resume)
    if args.dataset_base is None and not args.lerobot:
        raise SystemExit("pass --dataset-base or --lerobot TASK=PATH")
    if args.command == "self-replay":
        run_self_replay(args.index_dir, args.output_dir, args.gains, tasks=args.tasks, demos=args.demos,
                        stages=args.stages, action_replay=args.action_replay, videos=args.record, **common)
    elif args.command == "transfer":
        run_transfer(args.index_dir, args.output_dir, args.gains, tasks=args.tasks, resets=args.resets,
                     doors_path=args.doors, videos=args.record, **common)
    else:
        run_gate_r(args.source_runs, args.alarms, args.audit_dir, args.index_dir, args.output_dir, args.gains,
                   attempts=args.attempts, host=args.host, port=args.port,
                   policy_args=ladder._parse_policy_args(args.policy_arg), shard_index=args.shard_index,
                   num_shards=args.num_shards, record=not args.no_record, doors_path=args.doors, **common)


if __name__ == "__main__":
    main()
