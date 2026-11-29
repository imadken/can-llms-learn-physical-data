"""Camera-enabled control I/O timing on preliminary reset indices, without outcomes."""

import time

import numpy as np

from effect_pretraining.deployment import official_initial_states
from effect_pretraining.stage2.collection import integration_state
from effect_pretraining.stage2.contact import make_environment
from effect_pretraining.stage2.storage import atomic_json, file_record, read_json


def profile_rollout_io(root):
    from libero.libero import benchmark

    path = root / "audit/stage2/rollout_io_profile.json"
    profile_path = root / "audit/stage2/hardware_profile.json"
    profile = read_json(profile_path)
    if profile["status"] != "passed":
        raise ValueError("Complete native model profiling first")
    if path.exists():
        return read_json(path)
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    records = []
    for task_id, task in enumerate(suite.tasks):
        env = make_environment(cameras=True, task=task)
        try:
            np.random.seed(9950000 + task_id)
            env.env.reset()
            env.set_init_state(official_initial_states(suite, task_id)[0])
            for _ in range(10):
                env.step([0, 0, 0, 0, 0, 0, -1])
            seconds = []
            for step in range(24):
                action = [0.02 * (-1 if step // 4 % 2 else 1), 0, 0, 0, 0, 0, -1]
                started = time.monotonic()
                env.step(action)
                integration_state(env)
                seconds.append(time.monotonic() - started)
            records.append(
                {
                    "task_id": task_id,
                    "reset_index": 0,
                    "steps": 24,
                    "seconds": seconds,
                    "outcomes_scored": False,
                }
            )
        finally:
            env.close()
    values = [seconds for row in records for seconds in row["seconds"]]
    result = {
        "status": "passed",
        "scope": "camera-enabled I/O; no confirmatory reset or success scoring",
        "measured_steps": 240,
        "tasks": records,
        "mean_control_step_seconds": float(np.mean(values)),
        "max_control_step_seconds": float(np.max(values)),
    }
    atomic_json(path, result)
    generation = max(
        [profile["paths"][f"task-{budget}"]["generation_seconds"] for budget in (10, 40)]
        + [profile["native_validation"]["deployed_rollout"]["mean_generation_seconds"]]
    )
    reset_seconds = max(row["seconds"] for row in profile["native_reset_validation"])
    projection = profile["projection"]
    projection["numerical_control_step_seconds"] = projection["control_step_seconds"]
    projection["camera_control_step_seconds"] = result["mean_control_step_seconds"]
    projection["control_step_seconds"] = result["mean_control_step_seconds"]
    projection["maximum_horizon_evaluation_seconds"] = 36000 * (
        300 * (generation / 4 + result["mean_control_step_seconds"]) + reset_seconds
    )
    other = (
        projection["training_seconds"]
        + projection["collection_seconds"]
        + projection["acquisition_seconds"]
    )
    projection["checkpoint_archive_allowance_seconds"] = 5 * 3600
    projection["total_seconds_with_25_percent_contingency"] = 1.25 * (
        other + projection["maximum_horizon_evaluation_seconds"] + 5 * 3600
    )
    projection["rollout_horizon_scenarios"] = [
        {
            "actions_per_episode": horizon,
            "evaluation_seconds": 36000
            * (horizon * (generation / 4 + result["mean_control_step_seconds"]) + reset_seconds),
        }
        for horizon in (100, 200, 300)
    ]
    projection["warning"] = (
        "Planning extrapolation; camera-enabled timing, full-horizon rollouts, "
        "five-hour checkpoint/NAS allowance and 25% contingency. "
        "Actual duration depends on workload and stopping times."
    )
    profile["rollout_io_profile"] = file_record(path)
    atomic_json(profile_path, profile)
    return result
