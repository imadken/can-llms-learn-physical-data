"""Development-only geometry diagnostics and the frozen Stage 2 contact approach."""

import time
from pathlib import Path

import numpy as np

from effect_pretraining.simulation import (
    ContactRecorder,
    contact_geometry,
    contact_setup,
    controller_map,
    excitation_actions,
    robot_pose,
)
from effect_pretraining.stage2.storage import atomic_json


def make_environment(cameras: bool = False, task=None):
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv

    if task is None:
        bddl = Path(get_libero_path("bddl_files")) / (
            "libero_goal/push_the_plate_to_the_front_of_the_stove.bddl"
        )
    else:
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    if cameras:
        return OffScreenRenderEnv(
            bddl_file_name=str(bddl), camera_heights=128, camera_widths=128, hard_reset=True
        )
    return ControlEnv(bddl_file_name=str(bddl), has_offscreen_renderer=False, use_camera_obs=False)


def approach(env, geometry: dict, mapping, tolerance: float = 0.01, cap: int = 240) -> dict:
    position, rotation = robot_pose(env)
    low = np.array(geometry["plate_collision_min_m"])
    high = np.array(geometry["plate_collision_max_m"])
    offset = rotation @ np.array(geometry["closed_pad_offset_local_m"])
    # Approach over the near edge, descend to its collision height, then cross the edge.
    edge = np.array([low[0] - 0.015, (low[1] + high[1]) / 2, (low[2] + high[2]) / 2])
    pads = [edge + [0, 0, 0.10], edge + [0, 0, 0.002], edge + [0.035, 0, 0.002]]
    targets = [pad - offset for pad in pads]
    actions, stages, errors = [], [], []
    stage = 0
    for _ in range(cap):
        position, _ = robot_pose(env)
        error = float(np.linalg.norm(targets[stage] - position))
        if error <= tolerance:
            stage += 1
            if stage == len(targets):
                break
        delta = targets[stage] - position
        action = np.r_[np.clip(delta / np.array(mapping.output_max[:3]), -0.2, 0.2), 0, 0, 0, 1]
        env.step(action)
        actions.append(action.tolist())
        stages.append(stage)
        errors.append(error)
    return {
        "setup_steps": len(actions),
        "waypoints_completed": stage,
        "executed_setup_actions": actions,
        "stages": stages,
        "waypoint_errors_m": errors,
        "targets_eef_m": [v.tolist() for v in targets],
        "arrival_tolerance_m": tolerance,
        "setup_cap": cap,
    }


def contact_preflight(output: Path, seeds=(930260, 930261, 930262), compare_pilot=True) -> dict:
    if output.exists():
        raise FileExistsError("Preserve completed engineering evidence; use a new attempt path")
    rows = []
    started = time.monotonic()
    for seed in seeds:
        variants = ["pilot", "stage2"] if compare_pilot else ["stage2"]
        for variant in variants:
            env = make_environment()
            try:
                np.random.seed(seed)
                env.env.reset()
                for _ in range(10):
                    env.step([0, 0, 0, 0, 0, 0, -1])
                mapping = controller_map(env)
                geometry = contact_geometry(env)
                setup = (
                    contact_setup(env, geometry, mapping)
                    if variant == "pilot"
                    else approach(env, geometry, mapping)
                )
                start, rotation = robot_pose(env)
                actions, _ = excitation_actions(
                    start,
                    rotation,
                    200,
                    np.random.default_rng(np.random.SeedSequence([930026, seed])),
                    mapping,
                )
                recorder = ContactRecorder(env)
                pairs = []
                for action in actions:
                    _, current = recorder.step(action)
                    pairs.append(current)
                rows.append(
                    {
                        "engineering_seed": seed,
                        "variant": variant,
                        "setup": setup,
                        "geometry": geometry,
                        "retained_contact_steps": sum(bool(p) for p in pairs),
                        "contact_pairs": pairs,
                        "retained_actions": actions.tolist(),
                        "post_setup_eef_position_m": start.tolist(),
                    }
                )
                waypoints = setup.get("waypoints_completed", setup.get("setup_waypoints_completed"))
                print(
                    f"Contact engineering: variant={variant}, seed={seed}, "
                    f"waypoints={waypoints}, "
                    f"retained_contact_steps={rows[-1]['retained_contact_steps']}",
                    flush=True,
                )
            finally:
                env.close()
    result = {
        "scope": "development-only; no demonstrations or task-success queries",
        "production_episodes": 0,
        "rows": rows,
        "status": "passed"
        if any(r["retained_contact_steps"] for r in rows if r["variant"] == "stage2")
        else "failed",
        "seconds": time.monotonic() - started,
    }
    atomic_json(output, result)
    return result
