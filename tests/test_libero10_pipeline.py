"""Unit tests for the LIBERO-10 (LIBERO-Long) rollout collector, specs, and bundle compatibility."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from scripts.libero_long import collect_libero10_rollouts as lcol
from scripts.libero_long import eval_libero10_benchmark as leval
from scripts.libero_long import extract_libero_vlm_scores as lvlm
from scripts.libero_long import libero_specs as lspec
from scripts.xr1_lead_time import analyze_recovery_pilot6 as pilot6
from scripts.xr1_lead_time import eval_cross_vla_rldx1 as xvla
from scripts.xr1_lead_time import eval_sota_vla_baselines_exact360 as sota
from scripts.xr1_lead_time import eval_test1_benchmark18 as t1b


class TestLiberoSpecs(unittest.TestCase):
    def test_canonical_10_tasks_and_disjoint_5_5_split(self):
        self.assertEqual(len(lspec.LIBERO10_TASKS), 10)
        self.assertEqual(len(set(lspec.LIBERO10_TASKS)), 10)
        self.assertEqual(len(lspec.LIBERO10_TRAIN5_TASKS), 5)
        self.assertEqual(len(lspec.LIBERO10_HELDOUT5_TASKS), 5)
        self.assertEqual(set(lspec.LIBERO10_TRAIN5_TASKS) & set(lspec.LIBERO10_HELDOUT5_TASKS), set())
        self.assertEqual(
            set(lspec.LIBERO10_TRAIN5_TASKS) | set(lspec.LIBERO10_HELDOUT5_TASKS),
            set(lspec.LIBERO10_TASKS),
        )
        for t in lspec.LIBERO10_TASKS:
            self.assertIn(t, lspec.LIBERO10_SHORT_NAMES)
            self.assertTrue(len(lspec.LIBERO10_SHORT_NAMES[t]) >= 5)

    def test_bddl_predicate_ids_and_questions(self):
        atoms = [
            ["in", "alphabet_soup_1", "basket_1_contain_region"],
            ["on", "porcelain_mug_1", "plate_1"],
            ["on", "white_yellow_mug_1", "plate_2"],
            ["on", "chocolate_pudding_1", "living_room_table_plate_right_region"],
            ["turnon", "flat_stove_1"],
            ["on", "moka_pot_2", "flat_stove_1_cook_region"],
            ["in", "akita_black_bowl_1", "white_cabinet_1_bottom_region"],
            ["close", "white_cabinet_1_bottom_region"],
            ["in", "black_book_1", "desk_caddy_1_back_contain_region"],
            ["in", "white_yellow_mug_1", "microwave_1_heating_region"],
            ["close", "microwave_1"],
        ]
        specs = lspec.extract_goal_specs(atoms, task_instruction="put both objects in place")
        self.assertEqual(len(specs), len(atoms))
        self.assertEqual(specs[0]["predicate_id"], "in__alphabet_soup_1__basket_1_contain_region")
        self.assertTrue(specs[0]["is_placement"])
        self.assertIn("alphabet soup can", specs[0]["question"].lower())
        self.assertIn("inside the basket", specs[0]["question"].lower())
        self.assertIn("left plate", specs[1]["question"].lower())
        self.assertIn("right plate", specs[2]["question"].lower())
        self.assertIn("to the right of the plate", specs[3]["question"].lower())
        self.assertFalse(specs[4]["is_placement"])
        self.assertIn("turned on", specs[4]["question"].lower())
        self.assertIn("#2", specs[5]["question"])
        self.assertIn("bottom drawer", specs[6]["question"].lower())
        self.assertIn("closed", specs[7]["question"].lower())
        self.assertIn("back compartment", specs[8]["question"].lower())
        self.assertIn("microwave", specs[9]["question"].lower())
        self.assertTrue(all(s["question"].endswith("Answer strictly Yes or No.") for s in specs))


class TestLiberoCollectorHelpers(unittest.TestCase):
    def test_quat2axisangle_identity_and_90deg_z(self):
        aa0 = lcol.quat2axisangle(np.array([0.0, 0.0, 0.0, 1.0]))
        np.testing.assert_allclose(aa0, np.zeros(3, dtype=np.float32), atol=1e-6)
        s = math.sin(math.pi / 4.0)
        c = math.cos(math.pi / 4.0)
        aaz = lcol.quat2axisangle(np.array([0.0, 0.0, s, c]))
        np.testing.assert_allclose(aaz, np.array([0.0, 0.0, math.pi / 2.0], dtype=np.float32), atol=1e-5)

    def test_proprio_packing_and_strict_action_causality(self):
        obs = {
            "robot0_eef_pos": np.array([0.1, -0.2, 0.3], dtype=np.float32),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float32),
            "robot0_gripper_qvel": np.array([0.01, -0.01], dtype=np.float32),
            "robot0_joint_pos": np.arange(7, dtype=np.float32) * 0.1,
            "robot0_joint_vel": np.arange(7, dtype=np.float32) * 0.01,
        }
        s8 = lcol.build_policy_state_8(obs)
        self.assertEqual(s8.shape, (8,))
        s14, f24 = lcol.build_franka_proprio_slot(obs)
        self.assertEqual(s14.shape, (14,))
        self.assertEqual(f24.shape, (24,))

        hist_14 = [s14 + float(t) for t in range(10)]
        h240 = lcol.pack_state_history_240(hist_14, step=8)
        self.assertEqual(h240.shape, (240,))
        active56 = xvla.extract_active_state_56(h240[None, :])[0]
        self.assertEqual(active56.shape, (56,))
        # Slots correspond to steps [2, 4, 6, 8]
        np.testing.assert_allclose(active56[0:14], hist_14[2])
        np.testing.assert_allclose(active56[14:28], hist_14[4])
        np.testing.assert_allclose(active56[28:42], hist_14[6])
        np.testing.assert_allclose(active56[42:56], hist_14[8])

        # Strict causality: mutating actions at t >= 5 must NOT alter summary at decision step 5
        raw_a = np.ones((20, 7), dtype=np.float32)
        raw_b = raw_a.copy()
        raw_b[5:, :] = 999.0
        dec = np.array([0, 5, 10], dtype=int)
        sum_a = lcol.summarize_libero_executed_actions(raw_a, dec, window=5)
        sum_b = lcol.summarize_libero_executed_actions(raw_b, dec, window=5)
        np.testing.assert_allclose(sum_a[0], np.zeros(18, dtype=np.float32))
        np.testing.assert_allclose(sum_a[1], sum_b[1])
        self.assertFalse(np.allclose(sum_a[2], sum_b[2]))

    def test_recovery_observations_round_trip_with_pilot6(self):
        step_vals = [
            (0, {"any_object_grasped": False, "g0": False}),
            (1, {"any_object_grasped": False, "g0": False}),
            (2, {"any_object_grasped": True, "g0": False}),
            (3, {"any_object_grasped": True, "g0": False}),
            (4, {"any_object_grasped": False, "g0": True}),
            (5, {"any_object_grasped": False, "g0": True}),
        ]
        compressed = lcol.compress_recovery_observations(step_vals)
        self.assertEqual([x["environment_step"] for x in compressed], [0, 2, 4])
        g_series = pilot6.expand_recovery_series(compressed, num_steps=5, predicate="any_object_grasped")
        self.assertEqual(g_series.tolist(), [False, False, True, True, False, False])
        p_series = pilot6.expand_recovery_series(compressed, num_steps=5, predicate="g0")
        self.assertEqual(p_series.tolist(), [False, False, False, False, True, True])


class TestLiberoBundleIntegration(unittest.TestCase):
    def _write_synthetic_shard(self, shard_dir: Path, task_idx: int, init_idx: int, success: bool) -> str:
        task_name = lspec.LIBERO10_TASKS[task_idx]
        rid = lcol.make_rollout_id(task_idx, init_idx, task_name, "pi0")
        (shard_dir / "videos").mkdir(parents=True, exist_ok=True)
        (shard_dir / "rollouts").mkdir(parents=True, exist_ok=True)
        (shard_dir / "subtasks").mkdir(parents=True, exist_ok=True)

        replan = 5
        n_steps = 40 if success else 60
        dec_steps = np.arange(0, n_steps, replan, dtype=np.int32)
        n_dec = len(dec_steps)
        rng = np.random.default_rng(100 * task_idx + init_idx)

        chunks = rng.standard_normal((n_dec, 50, 7)).astype(np.float32) * 0.1
        dit_first = rng.standard_normal((n_dec, 1024)).astype(np.float16)
        dit_mean = rng.standard_normal((n_dec, 1024)).astype(np.float16)
        dit_last = rng.standard_normal((n_dec, 1024)).astype(np.float16)
        state_hist = np.zeros((n_dec, 240), dtype=np.float32)
        state_hist[:, :14] = rng.standard_normal((n_dec, 14)).astype(np.float32)
        franka_hist = rng.standard_normal((n_dec, 96)).astype(np.float32)
        raw_act = rng.standard_normal((n_steps, 7)).astype(np.float32) * 0.1
        exec_r = lcol.summarize_libero_executed_actions(raw_act, dec_steps, replan)
        exec_w16 = lcol.summarize_libero_executed_actions(raw_act, dec_steps, 16)

        rel_video = f"videos/video--{rid}.mp4"
        rel_npz = f"rollouts/{rid}.npz"
        rel_trace = f"subtasks/{rid}.json"

        (shard_dir / rel_video).write_bytes(b"fake_mp4_header_for_unit_test")
        np.savez_compressed(
            shard_dir / rel_npz,
            inference_environment_steps=dec_steps,
            policy_action_chunks=chunks,
            dit_first=dit_first,
            dit_mean=dit_mean,
            dit_last=dit_last,
            auxiliary__observation_state_history=state_hist,
            franka_state_history=franka_hist,
            executed_actions_raw=raw_act,
            executed_actions=exec_r,
            executed_actions_w16=exec_w16,
        )

        goal_specs = lspec.extract_goal_specs(
            [["in", "alphabet_soup_1", "basket_1_contain_region"]],
            task_instruction="put the alphabet soup in the basket",
        )
        g_pid = goal_specs[0]["predicate_id"]
        step_preds = []
        for s in range(n_steps + 1):
            grasped = 10 <= s < 25
            placed = bool(success and s >= 28)
            step_preds.append(
                (
                    s,
                    {
                        "any_object_grasped": grasped,
                        "alphabet_soup_1_grasped": grasped,
                        g_pid: placed,
                        "task_success": bool(success and s == n_steps),
                    },
                )
            )
        trace = {
            "rollout_id": rid,
            "benchmark": "libero_10",
            "task_idx": task_idx,
            "task_name": task_name,
            "task_short_name": lspec.LIBERO10_SHORT_NAMES[task_name],
            "task_instruction": "put the alphabet soup in the basket",
            "model_family": "pi0",
            "checkpoint": "lerobot/pi0_libero_finetuned_v044",
            "init_state_idx": init_idx,
            "replan_steps": replan,
            "horizon": 520,
            "num_environment_steps": n_steps,
            "success": success,
            "goal_specs": goal_specs,
            "inference_records": [
                {"decision_index": i, "environment_step": int(t), "subtask_id": "subgoal_0_of_1"}
                for i, t in enumerate(dec_steps)
            ],
            "segments": [{"subtask_id": "subgoal_0_of_1", "start_step": 0, "end_step": n_steps}],
            "video_frame_environment_steps": list(range(n_steps + 1)),
            "recovery_observations": lcol.compress_recovery_observations(step_preds),
        }
        (shard_dir / rel_trace).write_text(json.dumps(trace) + "\n")

        row = {
            "rollout_id": rid,
            "benchmark": "libero_10",
            "task_idx": task_idx,
            "task_name": task_name,
            "task_short_name": lspec.LIBERO10_SHORT_NAMES[task_name],
            "task_instruction": "put the alphabet soup in the basket",
            "model_family": "pi0",
            "checkpoint": "lerobot/pi0_libero_finetuned_v044",
            "environment_seed": init_idx,
            "failed": not success,
            "success": success,
            "rollout_horizon": 520,
            "num_environment_steps": n_steps,
            "replan_steps": replan,
            "num_decisions": n_dec,
            "grasped_steps": 15,
            "goal_satisfied_final": {g_pid: success},
            "video_path": rel_video,
            "subtask_trace_path": rel_trace,
            "tensor_path": rel_npz,
            "safe_feature_path": rel_npz,
            "action_path": rel_npz,
            "elapsed_sec": 1.2,
        }
        with (shard_dir / "manifest.jsonl").open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        return rid

    def test_build_bundle_and_downstream_monitor_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            rid0 = self._write_synthetic_shard(root / "shard0", task_idx=0, init_idx=0, success=True)
            rid1 = self._write_synthetic_shard(root / "shard1", task_idx=1, init_idx=0, success=False)

            bundle_dir = root / "bundle"
            idx_payload = lcol.build_bundle([root], bundle_dir, with_siglip=False, overwrite=True)

            self.assertEqual(idx_payload["num_episodes"], 2)
            self.assertEqual(idx_payload["num_success"], 1)
            self.assertEqual(idx_payload["num_fail"], 1)
            self.assertAlmostEqual(idx_payload["overall_sr"], 0.5)
            self.assertTrue((bundle_dir / "dataset_health_summary.json").is_file())

            with np.load(bundle_dir / "perception_features.npz", allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            episodes = idx_payload["episodes"]

            # 1. Compatible with eval_cross_vla_rldx1.build_policy_invariant_matrix (148-D)
            X_inv = xvla.build_policy_invariant_matrix(arrays, episodes, include_wrist=False)
            self.assertEqual(X_inv.shape, (idx_payload["num_decisions"], 148))
            self.assertTrue(np.all(np.isfinite(X_inv)))

            # 2. Compatible with any_grasp_label_generic
            for ep in episodes:
                y_g, has_gt = xvla.any_grasp_label_generic(ep)
                self.assertTrue(has_gt)
                self.assertGreater(float(y_g.sum()), 0.0)

            # 3. Compatible with eval_sota_vla_baselines_exact360.load_raw_action_chunks
            raw_chunks = sota.load_raw_action_chunks([root], episodes, default_replan_steps=5)
            self.assertIn(rid0, raw_chunks)
            self.assertIn(rid1, raw_chunks)
            self.assertEqual(raw_chunks[rid0][0].shape[1:], (50, 7))
            self.assertEqual(raw_chunks[rid0][1], 5)

            # 4. Compatible with eval_test1_benchmark18.build_arbitrary_target_monitor_episode
            ep_fail = next(e for e in episodes if e["rollout_id"] == rid1)
            g_pid = ep_fail["goal_specs"][0]["predicate_id"]
            n_dec = len(ep_fail["decision_steps"])
            mon_ep = t1b.build_arbitrary_target_monitor_episode(
                ep_fail,
                any_grasp_dec=np.asarray(ep_fail["predicates_at_decisions"]["any_object_grasped"], dtype=bool),
                target_prob_map={g_pid: np.zeros(n_dec, dtype=np.float32)},
                target_bool_map={g_pid: np.zeros(n_dec, dtype=bool)},
                target_keys=[g_pid],
                min_grasp_steps=5,
                latch_steps=5,
            )
            self.assertEqual(mon_ep.rollout_id, rid1)
            self.assertEqual(len(mon_ep.missed_effect_age), n_dec)
            self.assertGreater(float(np.max(mon_ep.missed_effect_age)), 0.0)

    def test_duplicate_rollout_id_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run_dup"
            self._write_synthetic_shard(root / "shard0", task_idx=0, init_idx=0, success=True)
            self._write_synthetic_shard(root / "shard1", task_idx=0, init_idx=0, success=True)
            with self.assertRaises(ValueError):
                lcol.build_bundle([root], root / "bundle", with_siglip=False)

    def test_evaluate_libero_predicates_handles_kitchen_monitor_dict_signature(self):
        class _FakeKitchenSimEnv:
            robots = [type("R", (), {"gripper": "g"})()]
            objects_dict = {"moka_pot_1": "mp1"}

            def _check_grasp(self, gripper, obj):
                return obj == "mp1"

            def _eval_predicate(self, atom):
                return atom[0] == "turnon"

            def _check_success(self, monitor_dict):
                raise AssertionError("Should not invoke RoboCerebra custom _check_success(monitor_dict)")

        fake_env = type("Env", (), {"env": _FakeKitchenSimEnv()})()
        specs = lspec.extract_goal_specs(
            [["turnon", "flat_stove_1"], ["on", "moka_pot_1", "flat_stove_1_cook_region"]]
        )
        vals = lcol._evaluate_libero_predicates(fake_env, specs)
        self.assertTrue(vals["any_object_grasped"])
        self.assertTrue(vals["moka_pot_1_grasped"])
        self.assertTrue(vals[specs[0]["predicate_id"]])
        self.assertFalse(vals[specs[1]["predicate_id"]])
        self.assertFalse(vals["task_success"])

        # All goals satisfied -> task_success True
        fake_env.env._eval_predicate = lambda _atom: True
        vals2 = lcol._evaluate_libero_predicates(fake_env, specs)
        self.assertTrue(vals2["task_success"])

    def test_shell_launcher_syntax(self):
        root = Path(__file__).resolve().parents[1] / "scripts"
        for name in (
            "run_libero10_collect.sh",
            "run_libero10_overnight.sh",
            "run_libero10_full_eval.sh",
        ):
            res = subprocess.run(["bash", "-n", str(root / name)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"{name}: {res.stderr}")
        # Verify 100 rollouts produce unique IDs across repeats
        ids = {lcol.make_rollout_id(0, i, lspec.LIBERO10_TASKS[0], "pi05") for i in range(100)}
        self.assertEqual(len(ids), 100)


class _Dummy2CamVLScorer:
    """Deterministic fast mock of Libero2CamVLTernaryScorer for end-to-end local testing."""

    def score_batch(self, items, batch_size: int = 16, *, log_shapes: bool = False):
        ly, ln, lu = [], [], []
        for views, prompt in items:
            assert len(views) == 2, f"Expected 2 PIL views, got {len(views)}"
            # Encode pixel intensity from table view (higher brightness = goal satisfied!)
            arr = np.asarray(views[0], dtype=np.float32)
            mean_val = float(arr.mean()) / 255.0
            if "failed, dropped" in prompt or "stuck, mispositioned" in prompt:
                y_l = 1.5 - 2.0 * mean_val
                n_l = -1.5 + 2.0 * mean_val
            else:
                y_l = -2.0 + 4.0 * mean_val
                n_l = 2.0 - 4.0 * mean_val
            ly.append(y_l)
            ln.append(n_l)
            lu.append(-4.0)
        return (
            np.asarray(ly, dtype=np.float32),
            np.asarray(ln, dtype=np.float32),
            np.asarray(lu, dtype=np.float32),
        )


class TestLiberoEndToEndEvalSuite(unittest.TestCase):
    def _build_synthetic_policy_dataset(
        self,
        root: Path,
        model_family: str,
        *,
        eps_per_task: int = 6,
    ) -> tuple[Path, Path]:
        """Build a 10-task synthetic LIBERO-10 dataset (uses cv2 MP4 if installed, else deterministic PIL frames)."""
        from PIL import Image

        try:
            import cv2  # type: ignore
        except ImportError:
            cv2 = None

        shard = root / "shard0"
        (shard / "videos").mkdir(parents=True, exist_ok=True)
        (shard / "rollouts").mkdir(parents=True, exist_ok=True)
        (shard / "subtasks").mkdir(parents=True, exist_ok=True)

        replan = 5
        in_memory_videos: dict[str, list[np.ndarray]] = {}
        for task_idx in range(10):
            task_name = lspec.LIBERO10_TASKS[task_idx]
            goal_specs = lspec.extract_goal_specs(
                [
                    ["in", "alphabet_soup_1", "basket_1_contain_region"],
                    ["close", "microwave_1"] if task_idx % 2 == 1 else ["on", "moka_pot_1", "flat_stove_1_cook_region"],
                ],
                task_instruction=f"complete task {task_idx}",
            )
            g0, g1 = goal_specs[0]["predicate_id"], goal_specs[1]["predicate_id"]

            for init_idx in range(eps_per_task):
                success = (init_idx % 2 == 0)
                self_correct = bool(success and init_idx == 0)
                rid = lcol.make_rollout_id(task_idx, init_idx, task_name, model_family)
                n_steps = 80 if self_correct else (50 if success else 100)
                dec_steps = np.arange(0, n_steps, replan, dtype=np.int32)
                n_dec = len(dec_steps)
                rng = np.random.default_rng(1000 * task_idx + 17 * init_idx + (0 if model_family == "pi05" else 77))

                # Construct synthetic video frames where brightness reflects goal progress
                rel_video = f"videos/video--{rid}.mp4"
                vpath = shard / rel_video
                frames_bgr = []
                for s in range(n_steps + 1):
                    if self_correct:
                        bright = 220 if s >= 65 else (140 if s >= 45 else 30)
                    elif success:
                        bright = 220 if s >= 30 else 30
                    else:
                        bright = 30
                    frames_bgr.append(np.full((32, 64, 3), bright, dtype=np.uint8))

                if cv2 is not None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(vpath), fourcc, 20.0, (64, 32))
                    try:
                        for fr in frames_bgr:
                            writer.write(fr)
                    finally:
                        writer.release()
                else:
                    vpath.write_bytes(b"synthetic_video_placeholder")
                    in_memory_videos[str(vpath.resolve())] = frames_bgr

                step_preds = []
                for s in range(n_steps + 1):
                    if self_correct:
                        grasped = (5 <= s < 25) or (45 <= s < 62)
                        p0 = s >= 65
                        p1 = s >= 75
                    elif success:
                        grasped = 5 <= s < 25
                        p0 = s >= 26
                        p1 = s >= 45
                    else:
                        grasped = 5 <= s < 25
                        p0 = False
                        p1 = False
                    step_preds.append(
                        (
                            s,
                            {
                                "any_object_grasped": grasped,
                                "alphabet_soup_1_grasped": grasped,
                                g0: p0,
                                g1: p1,
                                "task_success": bool(success and s == n_steps),
                            },
                        )
                    )

                g_dec = np.array([step_preds[int(t)][1]["any_object_grasped"] for t in dec_steps], dtype=np.float32)
                state_hist = np.zeros((n_dec, 240), dtype=np.float32)
                for slot in range(4):
                    state_hist[:, slot * 60 : slot * 60 + 14] = rng.standard_normal((n_dec, 14)).astype(np.float32) * 0.2
                    state_hist[:, slot * 60 + 6] = 2.0 * g_dec - 1.0

                chunks = rng.standard_normal((n_dec, 50, 7)).astype(np.float32) * (0.1 if success else 0.35)
                dit_first = rng.standard_normal((n_dec, 32)).astype(np.float16)
                dit_mean = rng.standard_normal((n_dec, 32)).astype(np.float16)
                dit_last = (rng.standard_normal((n_dec, 32)) + (0.0 if success else 0.6)).astype(np.float16)
                franka_hist = rng.standard_normal((n_dec, 96)).astype(np.float32)
                raw_act = rng.standard_normal((n_steps, 7)).astype(np.float32) * 0.1
                exec_r = lcol.summarize_libero_executed_actions(raw_act, dec_steps, replan)
                exec_w16 = lcol.summarize_libero_executed_actions(raw_act, dec_steps, 16)

                rel_npz = f"rollouts/{rid}.npz"
                rel_trace = f"subtasks/{rid}.json"
                np.savez_compressed(
                    shard / rel_npz,
                    inference_environment_steps=dec_steps,
                    policy_action_chunks=chunks,
                    dit_first=dit_first,
                    dit_mean=dit_mean,
                    dit_last=dit_last,
                    auxiliary__observation_state_history=state_hist,
                    franka_state_history=franka_hist,
                    executed_actions_raw=raw_act,
                    executed_actions=exec_r,
                    executed_actions_w16=exec_w16,
                )
                trace = {
                    "rollout_id": rid,
                    "benchmark": "libero_10",
                    "task_idx": task_idx,
                    "task_name": task_name,
                    "task_short_name": lspec.LIBERO10_SHORT_NAMES[task_name],
                    "task_instruction": f"complete task {task_idx}",
                    "model_family": model_family,
                    "checkpoint": f"mock/{model_family}",
                    "init_state_idx": init_idx,
                    "replan_steps": replan,
                    "horizon": 100,
                    "num_environment_steps": n_steps,
                    "success": success,
                    "goal_specs": goal_specs,
                    "inference_records": [
                        {"decision_index": i, "environment_step": int(t), "subtask_id": "subgoal_0_of_2"}
                        for i, t in enumerate(dec_steps)
                    ],
                    "segments": [{"subtask_id": "subgoal_0_of_2", "start_step": 0, "end_step": n_steps}],
                    "video_frame_environment_steps": list(range(n_steps + 1)),
                    "recovery_observations": lcol.compress_recovery_observations(step_preds),
                }
                (shard / rel_trace).write_text(json.dumps(trace) + "\n")

                row = {
                    "rollout_id": rid,
                    "benchmark": "libero_10",
                    "task_idx": task_idx,
                    "task_name": task_name,
                    "task_short_name": lspec.LIBERO10_SHORT_NAMES[task_name],
                    "task_instruction": f"complete task {task_idx}",
                    "model_family": model_family,
                    "checkpoint": f"mock/{model_family}",
                    "environment_seed": init_idx,
                    "failed": not success,
                    "success": success,
                    "rollout_horizon": 100,
                    "num_environment_steps": n_steps,
                    "replan_steps": replan,
                    "num_decisions": n_dec,
                    "grasped_steps": 20,
                    "goal_satisfied_final": {g0: success, g1: success},
                    "video_path": rel_video,
                    "subtask_trace_path": rel_trace,
                    "tensor_path": rel_npz,
                    "safe_feature_path": rel_npz,
                    "action_path": rel_npz,
                    "elapsed_sec": 0.5,
                }
                with (shard / "manifest.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")

        bundle_dir = root / "bundle"
        lcol.build_bundle([root], bundle_dir, with_siglip=False, overwrite=True)

        with np.load(bundle_dir / "perception_features.npz", allow_pickle=False) as z:
            arrs = {k: z[k] for k in z.files}
        n_rows = len(arrs["dit_last"])
        rng_s = np.random.default_rng(42)
        arrs["siglip_2cam"] = rng_s.standard_normal((n_rows, 2, 16)).astype(np.float16)
        np.savez(bundle_dir / "perception_features.npz", **arrs)

        def _mem_decoder(vpath: Path, frame_indices: np.ndarray):
            frs = in_memory_videos[str(vpath.resolve())]
            out_d = {}
            for fidx in sorted(set(int(x) for x in frame_indices)):
                t_rgb, w_rgb = lvlm.split_libero_2cam_bgr(frs[fidx])
                out_d[fidx] = (Image.fromarray(t_rgb), Image.fromarray(w_rgb))
            return out_d

        vlm_dir = root / "vlm_mock"
        dummy_scorer = _Dummy2CamVLScorer()
        dec_arg = None if cv2 is not None else _mem_decoder
        for si in (0, 1):
            lvlm.extract_libero_vlm_dataset(
                bundle_dir,
                vlm_dir,
                None,
                decision_stride=2,
                batch_size=8,
                shard_idx=si,
                num_shards=2,
                merge_only=False,
                benchmark_latency=False,
                scorer=dummy_scorer,
                frame_decoder=dec_arg,
            )
        lvlm.extract_libero_vlm_dataset(
            bundle_dir,
            vlm_dir,
            None,
            decision_stride=2,
            merge_only=True,
            benchmark_latency=False,
        )
        return bundle_dir, vlm_dir

    def test_vlm_extraction_monitors_test2_closed_loop_and_numpy_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            b_pi05, v_pi05 = self._build_synthetic_policy_dataset(troot / "pi05", "pi05", eps_per_task=6)
            episodes, arrays, _ = leval.load_libero_bundle(b_pi05)
            meta_by_rid = {e["rollout_id"]: e for e in episodes}
            vlm_bundles = leval.load_vlm_bundles([f"qwen3_vl_4b={v_pi05}"])
            _, varr = vlm_bundles["qwen3_vl_4b"]

            # 1. Verify VLM BDDL perception audit + Direct Judge array keys
            audit = leval.audit_vlm_bddl_perception(episodes, varr)
            self.assertGreater(audit["overall"]["auroc"], 0.85)
            self.assertIn("in", audit["by_verb"])
            self.assertIn("on", audit["by_verb"])
            self.assertIn("close", audit["by_verb"])
            rid0 = episodes[0]["rollout_id"]
            for jn in lvlm.LIBERO_DIRECT_JUDGE_PROMPTS:
                self.assertIn(f"{rid0}::judge::{jn}::logit_diff", varr)

            # 2. Verify exact STAC-Single on 50-step overlapping chunks (replan=5)
            raw_chunks = leval.load_libero_raw_action_chunks(episodes, run_roots=[troot / "pi05"], default_replan_steps=5)
            raw_stac = leval.compute_exact_stac_scores(raw_chunks)
            self.assertEqual(len(raw_stac), 60)
            self.assertTrue(all(np.all(np.isfinite(v)) for v in raw_stac.values()))

            # 3. Verify Monitor 5-fold (Protocol 1) & True Zero-Shot 5->5 (Protocol 2B) + VLM recovery gate
            gt_grasp = {e["rollout_id"]: np.asarray(xvla.any_grasp_label_generic(e)[0], dtype=bool) for e in episodes}
            mon_objs = leval.build_libero_monitor_episodes(episodes, gt_grasp, vlm_arrays=varr)
            p1 = leval.eval_monitor_5fold_split_conformal(
                mon_objs, alphas=(0.05, 0.10), vlm_arrays_for_gate=varr, episodes_meta_by_rid=meta_by_rid
            )
            self.assertIn("full_physical", p1["metrics"]["alpha_0.05"])
            self.assertIn("full_physical_vlm_gate", p1["oof_alarms"][0.10])

            tr_objs = [e for e in mon_objs if e.task in lspec.LIBERO10_TRAIN5_TASKS]
            ho_objs = [e for e in mon_objs if e.task in lspec.LIBERO10_HELDOUT5_TASKS]
            p2b = leval.eval_monitor_zero_shot_transfer(
                tr_objs, ho_objs, alphas=(0.05, 0.10), vlm_arrays_for_gate=varr, episodes_meta_by_rid=meta_by_rid
            )
            self.assertIn("full_physical", p2b["metrics"]["alpha_0.05"])

            # 4. Verify Test-2 equal-duration matched-pair self-correction separation
            t2 = leval.eval_libero_test2_self_correction(episodes, arrays, vlm_bundles)
            self.assertEqual(t2["n_matched_pairs"], 10)
            self.assertGreaterEqual(t2["vlm_signals"]["qwen3_vl_4b"]["vlm_logit_delta"]["win_rate"], 0.8)

            # 5. Verify Exact Closed-Loop Renewal & DP suite + JSON serialization
            cl = leval.evaluate_closed_loop_suite(
                episodes,
                {
                    "global_timer": p1["oof_alarms"][0.10]["global_timer"],
                    "ours_bb_qwen3_vl_4b": p1["oof_alarms"][0.10]["full_physical"],
                    "ours_bb_qwen3_vl_4b__vlm_gate": p1["oof_alarms"][0.10]["full_physical_vlm_gate"],
                },
                reset_overheads=(0, 60),
                budget_multipliers=(1.5, 2.0),
            )
            self.assertIn("R_60", cl)
            self.assertIn("2.0H", cl["R_60"]["ours_bb_qwen3_vl_4b"]["macro_budget_sr"])
            self.assertIn("vs_no_monitor", cl["R_60"]["ours_bb_qwen3_vl_4b"])
            # Ensure strictly JSON-serializable
            json.dumps({"audit": audit, "p1": p1["metrics"], "p2b": p2b["metrics"], "t2": t2, "cl": cl})

            # 6. Verify --max-seed slicing
            eps_sub, arr_sub, _ = leval.load_libero_bundle(b_pi05, max_seed=4)
            self.assertEqual(len(eps_sub), 40)
            self.assertEqual(eps_sub[-1]["end_row"], len(arr_sub["dit_last"]))

    def test_full_vlm_sota_test1_test2_closed_loop_and_cross_vla_pipeline(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed in local macOS Python; runs full SOTA+Cross-VLA on cluster")

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            b_pi05, v_pi05 = self._build_synthetic_policy_dataset(troot / "pi05", "pi05", eps_per_task=6)
            b_pi0, v_pi0 = self._build_synthetic_policy_dataset(troot / "pi0", "pi0", eps_per_task=6)
            out_dir = troot / "eval_out"

            leval.main(
                [
                    "--primary-name", "pi05",
                    "--primary-bundle", str(b_pi05),
                    "--primary-run-roots", str(troot / "pi05"),
                    "--primary-vlm", f"qwen3_vl_4b={v_pi05}",
                    "--secondary-name", "pi0",
                    "--secondary-bundle", str(b_pi0),
                    "--secondary-run-roots", str(troot / "pi0"),
                    "--secondary-vlm", f"qwen3_vl_4b={v_pi0}",
                    "--output", str(out_dir),
                    "--alphas", "0.05", "0.10",
                    "--sota-epochs", "3",
                    "--safe-epochs", "3",
                    "--grasp-epochs", "8",
                    "--device", "cpu",
                ]
            )

            out_json = out_dir / "libero10_benchmark_summary.json"
            self.assertTrue(out_json.is_file())
            data = json.loads(out_json.read_text())

            # Verify primary & secondary core sections
            for key in ("primary", "secondary"):
                sec = data[key]
                self.assertEqual(sec["num_episodes"], 60)
                self.assertEqual(sec["num_exact_stac"], 60)
                self.assertGreater(sec["perception_grasp_loto"]["auroc"], 0.90)
                self.assertGreater(sec["perception_vlm_bddl"]["qwen3_vl_4b"]["overall"]["auroc"], 0.85)

                # Verify ALL required SOTA / Classic / SAFE / Direct-Judge baselines ran
                b_p1 = sec["test1_baselines_protocol1"]["alpha_0.05"]
                for req_base in (
                    "hide_and_seek_vla__running_max",
                    "hide_and_seek_proprio__running_max",
                    "hide_and_seek_zero_ctrl__running_max",
                    "hide_and_seek_first_ctrl__running_max",
                    "actprobe_actions__running_max",
                    "stac_single_exact__running_max",
                    "fiper_rnd_vla__running_max",
                    "fiper_rnd_proprio__running_max",
                    "fiper_rnd_siglip__running_max",
                    "pca_kmeans_vla__running_max",
                    "pca_kmeans_proprio__running_max",
                    "pca_kmeans_siglip__running_max",
                    "mahalanobis_dit_pca64__running_max",
                    "mahalanobis_siglip_pca64__running_max",
                    "mahalanobis_proprio_pca32__running_max",
                    "knn_cosine_dit_k5__running_max",
                    "safe_mlp_dit__running_max",
                    "safe_mlp_cum_dit__running_max",
                    "safe_lstm_dit__running_max",
                    "qwen3_vl_4b__direct_failure_judge__sliding_mean_w4",
                    "qwen3_vl_4b__direct_judge_ensemble__sliding_mean_w4",
                ):
                    self.assertIn(req_base, b_p1, msg=f"Missing baseline {req_base} in {key}")

                # Verify Test-2 matched pairs found and scored
                t2 = sec["test2_self_correction"]
                self.assertEqual(t2["n_matched_pairs"], 10)
                self.assertIn("vlm_logit_delta", t2["vlm_signals"]["qwen3_vl_4b"])
                self.assertGreaterEqual(t2["vlm_signals"]["qwen3_vl_4b"]["vlm_logit_delta"]["win_rate"], 0.8)

                # Verify Closed-Loop Renewal & DP (including +Test-2 vlm_gate)
                cl = sec["closed_loop_protocol1_all10"]["alpha_0.10"]["R_60"]
                self.assertIn("no_monitor", cl)
                self.assertIn("ours_bb_qwen3_vl_4b", cl)
                self.assertIn("ours_bb_qwen3_vl_4b__vlm_gate", cl)
                self.assertIn("2.0H", cl["ours_bb_qwen3_vl_4b"]["macro_budget_sr"])

            # Verify Bidirectional Cross-VLA Transfer (pi05 <-> pi0)
            for xkey in ("cross_vla_primary_to_secondary", "cross_vla_secondary_to_primary"):
                xv = data[xkey]
                self.assertGreater(xv["grasp_transfer_src_train5_to_tgt_all10"]["auroc"], 0.90)
                self.assertIn("ours_bb_qwen3_vl_4b", xv["monitor_transfer"])
                self.assertIn(
                    "alpha_0.05",
                    xv["monitor_transfer"]["ours_bb_qwen3_vl_4b"]["protocol_rb_double_zs_heldout5"],
                )
                self.assertIn(
                    "hide_and_seek_vla__running_max",
                    xv["sota_baselines_double_zs_src_train5_to_tgt_heldout5"]["alpha_0.05"],
                )

            # Verify --max-seed slicing works cleanly
            eps_sub, arr_sub, _ = leval.load_libero_bundle(b_pi05, max_seed=4)
            self.assertEqual(len(eps_sub), 40)
            self.assertEqual(eps_sub[-1]["end_row"], len(arr_sub["dit_last"]))


if __name__ == "__main__":
    unittest.main()
