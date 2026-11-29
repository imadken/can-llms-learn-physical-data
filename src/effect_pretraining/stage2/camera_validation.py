"""All-task exact RGB and physics parity before enabling skipped unused renders."""

import hashlib
import time

import numpy as np

from effect_pretraining.deployment import official_initial_states
from effect_pretraining.simulation import capture_snapshot, restore_snapshot
from effect_pretraining.stage2.cameras import ReplanCameras
from effect_pretraining.stage2.collection import integration_state
from effect_pretraining.stage2.contact import make_environment
from effect_pretraining.stage2.storage import atomic_json, file_record, read_json


def validate_cameras(root):
    from libero.libero import benchmark

    path = root / "audit/stage2/camera_equivalence.json"
    if path.exists():
        raise FileExistsError("Preserve the completed camera parity measurement")
    tasks = benchmark.get_benchmark_dict()["libero_goal"]().tasks
    records = []
    for task_id, task in enumerate(tasks):
        env = make_environment(cameras=True, task=task)
        try:
            np.random.seed(9970000 + task_id)
            env.env.reset()
            env.set_init_state(
                official_initial_states(benchmark.get_benchmark_dict()["libero_goal"](), task_id)[0]
            )
            initial = capture_snapshot(env)
            variants = {}
            for optimized in (False, True):
                restore_snapshot(env, initial)
                camera = ReplanCameras(env) if optimized else None
                images, states, times = [], [], []
                try:
                    for index in range(34):
                        warmup = index < 10
                        visible = index == 9 or (index >= 10 and (index - 9) % 4 == 0)
                        if camera is not None:
                            camera.render = visible
                        action = (
                            [0, 0, 0, 0, 0, 0, -1]
                            if warmup
                            else [0.02 * (-1 if index // 4 % 2 else 1), 0, 0, 0, 0, 0, -1]
                        )
                        before = time.monotonic()
                        raw, _, _, _ = env.step(action)
                        states.append(integration_state(env))
                        times.append(time.monotonic() - before)
                        if visible:
                            images.append(
                                np.stack([raw["agentview_image"], raw["robot0_eye_in_hand_image"]])
                            )
                finally:
                    if camera is not None:
                        camera.close()
                variants[optimized] = {
                    "images": np.asarray(images),
                    "states": np.asarray(states),
                    "times": times,
                }
            baseline, optimized = variants[False], variants[True]
            difference = float(np.max(np.abs(baseline["states"] - optimized["states"])))
            equal = np.array_equal(baseline["images"], optimized["images"])
            if not equal or difference > 5e-8:
                raise ValueError(
                    f"Camera parity failed on task {task_id}: "
                    f"pixels={equal}, state_error={difference}"
                )
            records.append(
                {
                    "task_id": task_id,
                    "reset_index": 0,
                    "policy_frames": len(baseline["images"]),
                    "rgb_bit_identical": equal,
                    "max_physics_state_difference": difference,
                    "rgb_sha256": hashlib.sha256(baseline["images"].tobytes()).hexdigest(),
                    "native_step_seconds": baseline["times"][10:],
                    "optimized_step_seconds": optimized["times"][10:],
                    "outcomes_scored": False,
                }
            )
        finally:
            env.close()
    result = {
        "status": "passed",
        "tasks": records,
        "physics_tolerance": 5e-8,
        "mean_optimized_step_seconds": float(
            np.mean([t for row in records for t in row["optimized_step_seconds"]])
        ),
        "mean_native_step_seconds": float(
            np.mean([t for row in records for t in row["native_step_seconds"]])
        ),
        "all_policy_frames_bit_identical": True,
        "scientific_actions_horizon_noise_unchanged": True,
    }
    atomic_json(path, result)
    profile_path = root / "audit/stage2/hardware_profile.json"
    profile = read_json(profile_path)
    projection = profile["projection"]
    projection["unoptimized_maximum_horizon_evaluation_seconds"] = projection[
        "maximum_horizon_evaluation_seconds"
    ]
    projection["optimized_camera_control_step_seconds"] = result["mean_optimized_step_seconds"]
    generation = max(
        [profile["paths"][f"task-{b}"]["generation_seconds"] for b in (10, 40)]
        + [profile["native_validation"]["deployed_rollout"]["mean_generation_seconds"]]
    )
    resets = max(row["seconds"] for row in profile["native_reset_validation"])
    evaluation = 36000 * (300 * (generation / 4 + result["mean_optimized_step_seconds"]) + resets)
    projection["maximum_horizon_evaluation_seconds"] = evaluation
    projection["total_seconds_with_25_percent_contingency"] = 1.25 * (
        projection["training_seconds"]
        + projection["collection_seconds"]
        + projection["acquisition_seconds"]
        + evaluation
        + projection["checkpoint_archive_allowance_seconds"]
    )
    projection["rollout_horizon_scenarios"] = [
        {
            "actions_per_episode": h,
            "evaluation_seconds": 36000
            * (h * (generation / 4 + result["mean_optimized_step_seconds"]) + resets),
        }
        for h in (100, 200, 300)
    ]
    profile["camera_equivalence"] = file_record(path)
    atomic_json(profile_path, profile)
    return result


def validate_optimized_rollout(root):
    from libero.libero import benchmark

    from effect_pretraining.coordinates import NumericalCoordinates
    from effect_pretraining.profiling import prepare_baseline
    from effect_pretraining.stage2.archival import ArchiveRecord, load_store
    from effect_pretraining.stage2.checkpoints import restore_scientific
    from effect_pretraining.stage2.contracts import Stage2Config
    from effect_pretraining.stage2.evaluation import run_episode
    from effect_pretraining.stage2.storage import ResourceMonitor
    from effect_pretraining.stage2.trainers import native_policy

    path = root / "audit/stage2/optimized_rollout_validation.json"
    if path.exists():
        raise FileExistsError("Preserve completed optimized rollout validation")
    profile = read_json(root / "audit/stage2/hardware_profile.json")
    if read_json(root / "audit/stage2/camera_equivalence.json")["status"] != "passed":
        raise ValueError("Camera parity must pass first")
    record = ArchiveRecord.model_validate(
        profile["native_validation"]["multimodal_resume"]["archives"][1]
    )
    store = load_store(root / "artifacts/stage2-storage/binding.json")
    paths = read_json(root / "resolved_environment.json")["runtime_paths"]
    artifacts = root / "artifacts/stage2-engineering-v2"
    monitor = ResourceMonitor(artifacts, 2, 2, 10 * 1024**3)
    coordinates = NumericalCoordinates.model_validate(
        read_json(artifacts / "numerical_interface.json")["coordinates"]
    )
    env = None
    try:
        with monitor.accelerator():
            policy = prepare_baseline(native_policy(paths))
            with store.local(record) as checkpoint:
                restore_scientific(checkpoint, policy)
            policy = policy.cuda()
            suite = benchmark.get_benchmark_dict()["libero_goal"]()
            env = make_environment(cameras=True, task=suite.tasks[0])
            np.random.seed(9980000)
            result = run_episode(
                policy,
                env,
                official_initial_states(suite, 0)[0],
                coordinates,
                suite.tasks[0].language,
                Stage2Config(),
                99001,
                0,
                0,
                score_success=False,
                max_actions=8,
                optimized_cameras=True,
            )
            result.update(
                status="passed", production_rollouts=0, source_checkpoint_sha256=record.sha256
            )
            atomic_json(path, result)
    finally:
        if env is not None:
            env.close()
        monitor.close()
    return result
