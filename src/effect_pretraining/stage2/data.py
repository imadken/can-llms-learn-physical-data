"""Frozen fresh corpus schedule, nested demos, and reset-bank provenance."""

import hashlib
from pathlib import Path

import h5py
import numpy as np

from effect_pretraining.coordinates import endpoint_effect, nominal_effect
from effect_pretraining.effect_scaling import fit_effect_transform
from effect_pretraining.stage2.contracts import Stage2Config
from effect_pretraining.stage2.storage import atomic_json, digest, read_json, verify_record


def episode_schedule(config: Stage2Config) -> list[dict]:
    return [
        {
            "episode_id": episode,
            "split": "train" if episode < 400 else "development" if episode < 450 else "evaluation",
            "intended_reset": "contact_attempt" if episode % 2 else "free_motion",
            "native_reset_seed": config.collection_seed + episode,
            "action_seed": [config.collection_seed, episode],
            "retained_steps": config.retained_steps,
        }
        for episode in range(config.episodes)
    ]


def demonstration_manifest(root: Path, config: Stage2Config) -> list[dict]:
    source = read_json(root / "audit/demonstration_split_manifest.json")
    if [task["task_id"] for task in source] != list(range(10)):
        raise ValueError("Demonstration tasks must retain the official task order")
    result = []
    for task in source:
        path = Path(task["demonstration_path"])
        if digest(path) != task["demonstration_sha256"]:
            raise ValueError(f"Pinned demonstration source changed: {path}")
        with h5py.File(path, "r") as data:
            names = sorted(data["data"])
            permutation = np.random.default_rng(
                np.random.SeedSequence([config.demonstration_seed, task["task_id"]])
            ).permutation(len(names))
            valid, excluded = [], []
            for index in permutation:
                name = names[index]
                group = data["data"][name]
                try:
                    count = len(group["actions"])
                    if group["actions"].shape != (count, 7) or count < 17:
                        raise ValueError("Incomplete physical action chunk")
                    for field, width in (
                        ("actions", 7),
                        ("obs/ee_pos", 3),
                        ("obs/ee_ori", 3),
                        ("obs/gripper_states", 2),
                    ):
                        values = group[field][:]
                        if values.shape != (count, width) or not np.isfinite(values).all():
                            raise ValueError(f"Invalid numeric field {field}")
                    for camera in ("agentview_rgb", "eye_in_hand_rgb"):
                        image = group[f"obs/{camera}"]
                        if image.shape != (count, 128, 128, 3) or image.dtype != np.uint8:
                            raise ValueError("Invalid native camera field")
                    valid.append(
                        {
                            "trajectory_id": name,
                            "action_count": count,
                            "complete_window_count": count - 16,
                        }
                    )
                except (KeyError, ValueError) as error:
                    excluded.append({"trajectory_id": name, "technical_reason": str(error)})
            if len(valid) < 45:
                raise ValueError(
                    f"Task {task['task_id']} lacks 40 valid train + 5 validation demos"
                )
            chosen = []
            for position, item in enumerate(valid[:45]):
                chosen.append(
                    item
                    | {
                        "split": "train" if position < 40 else "validation",
                        "budgets": [10, 40] if position < 10 else [40] if position < 40 else [],
                    }
                )
            assert len({item["trajectory_id"] for item in chosen}) == 45
            result.append(
                {
                    "task_id": task["task_id"],
                    "task_name": task["task_name"],
                    "language": task["language"],
                    "demonstration_path": str(path),
                    "demonstration_sha256": task["demonstration_sha256"],
                    "selected_trajectories": chosen,
                    "technical_exclusions": excluded,
                    "available_trajectories": len(names),
                    "unused_valid_trajectories": [v["trajectory_id"] for v in valid[45:]],
                    "alignment": "post-action obs[j] -> actions[j+1:j+17]",
                }
            )
    return result


def reset_manifest(config: Stage2Config, demonstrations: list[dict]) -> dict:
    from libero.libero import benchmark, get_libero_path

    from effect_pretraining.deployment import official_initial_states

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    tasks = []
    for task_id, task in enumerate(suite.tasks):
        if demonstrations[task_id]["task_name"] != task.name:
            raise ValueError("Demonstration/reset task identities differ")
        states = official_initial_states(suite, task_id)
        if len(states) < 50 or not np.isfinite(states[20:50]).all():
            raise ValueError("All 30 prescribed fresh reset entries must be valid")
        path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        exact_matches = []
        with h5py.File(demonstrations[task_id]["demonstration_path"], "r") as data:
            for item in demonstrations[task_id]["selected_trajectories"]:
                raw = np.asarray(data["data"][item["trajectory_id"]]["states"][0])
                if raw.shape == states.shape[1:]:
                    matches = np.where(
                        np.all(np.isclose(states[20:50], raw[None], atol=1e-8, rtol=0), axis=1)
                    )[0]
                    exact_matches.extend(
                        {"trajectory_id": item["trajectory_id"], "reset_index": int(index + 20)}
                        for index in matches
                    )
        tasks.append(
            {
                "task_id": task_id,
                "task_name": task.name,
                "language": task.language,
                "initial_states_path": str(path),
                "initial_states_sha256": digest(path),
                "selected_entries": list(range(20, 50)),
                "available_shape": list(states.shape),
                "selected_entries_sha256": hashlib.sha256(states[20:50].tobytes()).hexdigest(),
                "bddl_path": str(bddl),
                "bddl_sha256": digest(bddl),
                "observed_raw_initial_state_matches": exact_matches,
                "demonstration_disjointness": "unresolved; absent exact matches do not prove "
                "independence after demonstration warmup/conversion",
            }
        )
    return {
        "tasks": tasks,
        "same_bank_for_early_and_final": True,
        "disjoint_from_pilot_entry_indices": True,
        "evaluation_rng": config.evaluation_seed,
        "action_limit": config.rollout_actions,
        "warmup_actions": config.warmup_actions,
        "execute_before_replan": config.actions_per_replan,
        "flow_steps": config.flow_steps,
        "preliminary_entry_indices": list(range(20)),
    }


def prepare_corpus_arrays(artifacts: Path, config: Stage2Config) -> dict:
    from effect_pretraining.coordinates import ControllerMap, NumericalCoordinates

    interface = read_json(artifacts / "numerical_interface.json")
    mapping = ControllerMap.model_validate(interface["controller_map"])
    coordinates = NumericalCoordinates.model_validate(interface["coordinates"])
    schedule = read_json(artifacts / "inputs/episodes.json")
    records = {
        int(p.stem.split("_")[-1]): read_json(p)
        for p in (artifacts / "corpus/records").glob("episode_*.json")
    }
    for split in ("train", "development", "evaluation"):
        for category in ("free_motion", "contact_attempt"):
            if not any(
                item["split"] == split
                and item["intended_reset"] == category
                and records[item["episode_id"]]["status"] == "complete"
                for item in schedule
            ):
                raise ValueError("A required numerical split/category has no valid episode")
    states, actions, nominal, measured, ids, contacts = [], [], [], [], [], []
    evaluation = []
    heldout = {
        key: []
        for key in ("states", "actions", "nominal", "measured", "ids", "contact", "development")
    }
    for item in schedule:
        episode = item["episode_id"]
        record = records[episode]
        if record["status"] != "complete":
            continue
        for artifact in record["files"]:
            verify_record(artifact)
        path = artifacts / "corpus/episodes" / f"episode_{episode:03d}.npz"
        with np.load(path, allow_pickle=False) as saved:
            for offset in range(len(saved["actions"]) - 15):
                chunk = saved["actions"][offset : offset + 16]
                ideal = nominal_effect(
                    saved["positions"][offset], saved["rotations"][offset], chunk, mapping
                )
                actual = endpoint_effect(
                    saved["positions"][offset],
                    saved["rotations"][offset],
                    saved["positions"][offset + 16],
                    saved["rotations"][offset + 16],
                )
                if item["split"] == "train":
                    states.append(coordinates.state(saved["states"][offset]))
                    actions.append(coordinates.action(chunk))
                    nominal.append(ideal)
                    measured.append(actual)
                    ids.append((episode, offset))
                    contacts.append(bool(saved["robot_object_contact"][offset : offset + 16].any()))
                else:
                    heldout["states"].append(coordinates.state(saved["states"][offset]))
                    heldout["actions"].append(coordinates.action(chunk))
                    heldout["nominal"].append(ideal)
                    heldout["measured"].append(actual)
                    heldout["ids"].append((episode, offset))
                    heldout["contact"].append(
                        bool(saved["robot_object_contact"][offset : offset + 16].any())
                    )
                    heldout["development"].append(item["split"] == "development")
                    evaluation.append(
                        {
                            "episode_id": episode,
                            "offset": offset,
                            "split": item["split"],
                            "nominal": ideal.tolist(),
                            "measured": actual.tolist(),
                            "contact": bool(
                                saved["robot_object_contact"][offset : offset + 16].any()
                            ),
                        }
                    )
    transform = fit_effect_transform(np.asarray(nominal), ids, training_episode_ids=range(400))
    output = artifacts / "numerical_arrays.npz"
    np.savez_compressed(
        output,
        states=np.asarray(states, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        nominal_z=transform.apply(nominal).astype(np.float32),
        measured_z=transform.apply(measured).astype(np.float32),
        nominal=np.asarray(nominal),
        measured=np.asarray(measured),
        ids=np.asarray(ids),
        contact=np.asarray(contacts),
    )
    atomic_json(artifacts / "effect_transform.json", transform.model_dump())
    atomic_json(artifacts / "heldout_windows.json", evaluation)
    np.savez_compressed(
        artifacts / "heldout_arrays.npz", **{k: np.asarray(v) for k, v in heldout.items()}
    )
    return {
        "training_windows": len(ids),
        "arrays_sha256": digest(output),
        "transform_sha256": digest(artifacts / "effect_transform.json"),
    }
