"""One-attempt scheduled collection with atomic episode evidence and safe resume."""

import os
import time
from pathlib import Path

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict

from effect_pretraining.coordinates import ControllerMap, NumericalCoordinates
from effect_pretraining.simulation import (
    ContactRecorder,
    capture_snapshot,
    contact_geometry,
    controller_map,
    excitation_actions,
    numerical_coordinates,
    robot_pose,
    robot_state,
    save_snapshot,
)
from effect_pretraining.stage2.contact import approach, make_environment
from effect_pretraining.stage2.contracts import Stage2Config
from effect_pretraining.stage2.storage import (
    atomic_json,
    file_record,
    read_json,
    verify_record,
)


class NumericalInterface(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    controller_map: ControllerMap
    coordinates: NumericalCoordinates
    control_frequency_hz: float
    physics_timestep_seconds: float


def store_interface(path: Path, value: dict):
    candidate = NumericalInterface.model_validate(value)
    if path.exists() and NumericalInterface.model_validate(read_json(path)) != candidate:
        raise ValueError("Numerical interface changed across episodes")
    atomic_json(path, candidate.model_dump(mode="json"))


def atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    with np.load(temporary, allow_pickle=False) as saved:
        for name in saved.files:
            value = saved[name]
            if value.dtype.kind in "fc" and not np.isfinite(value).all():
                raise ValueError(f"Nonfinite collected field: {name}")
    temporary.replace(path)


def integration_state(env):
    result = np.empty(
        mujoco.mj_stateSize(env.sim.model._model, mujoco.mjtState.mjSTATE_INTEGRATION)
    )
    mujoco.mj_getState(
        env.sim.model._model, env.sim.data._data, result, mujoco.mjtState.mjSTATE_INTEGRATION
    )
    return result


def collect_episode(directory: Path, item: dict, config: Stage2Config) -> dict:
    episode = item["episode_id"]
    record_path = directory / "records" / f"episode_{episode:03d}.json"
    if record_path.exists():
        previous = read_json(record_path)
        if previous["status"] == "started":
            previous.update(
                status="invalid", invalid_reason="interrupted native attempt; never replaced"
            )
            atomic_json(record_path, previous)
        for record in previous.get("files", []):
            verify_record(record)
        return previous
    started = time.monotonic()
    record = item | {"status": "started", "files": [], "retained_transitions": 0}
    atomic_json(record_path, record)
    env = None
    rows = {
        key: []
        for key in (
            "states",
            "positions",
            "rotations",
            "integration_states",
            "actions",
            "robot_object_contact",
            "controller_goals",
            "step_wall_seconds",
        )
    }
    pairs = []
    try:
        env = make_environment()
        np.random.seed(item["native_reset_seed"])
        # Use exactly one native attempt, avoiding the public wrapper's infinite retries.
        env.env.reset()
        for _ in range(config.warmup_actions):
            env.step([0, 0, 0, 0, 0, 0, -1])
        mapping = controller_map(env)
        interface = {
            "controller_map": mapping.model_dump(),
            "coordinates": numerical_coordinates(env).model_dump(),
            "control_frequency_hz": env.env.control_freq,
            "physics_timestep_seconds": env.env.model_timestep,
        }
        interface_path = directory.parent / "numerical_interface.json"
        store_interface(interface_path, interface)
        setup = {"setup_steps": 0, "executed_setup_actions": []}
        if item["intended_reset"] == "contact_attempt":
            geometry = contact_geometry(env)
            setup = approach(
                env, geometry, mapping, config.setup_arrival_tolerance_m, config.setup_cap
            )
            record["geometry"] = geometry
        record["setup"] = setup
        model = directory / "models" / f"episode_{episode:03d}.xml"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_text(env.sim.model.get_xml())
        record["files"].append(file_record(model))
        commands, boundary = excitation_actions(
            *robot_pose(env),
            config.retained_steps,
            np.random.default_rng(np.random.SeedSequence(item["action_seed"])),
            mapping,
        )
        recorder = ContactRecorder(env)
        for offset in range(config.retained_steps + 1):
            state = robot_state(env)
            position, rotation = robot_pose(env)
            rows["states"].append(state)
            rows["positions"].append(position)
            rows["rotations"].append(rotation)
            rows["integration_states"].append(integration_state(env))
            if item["split"] != "train" and offset in config.snapshot_offsets:
                path = directory / "snapshots" / f"ep{episode:03d}_t{offset:03d}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                save_snapshot(path, capture_snapshot(env))
                record["files"].append(file_record(path))
            if offset == config.retained_steps:
                break
            before = time.monotonic()
            _, contacts = recorder.step(commands[offset])
            rows["step_wall_seconds"].append(time.monotonic() - before)
            rows["actions"].append(commands[offset])
            rows["robot_object_contact"].append(bool(contacts))
            pairs.append(contacts)
            controller = env.robots[0].controller
            rows["controller_goals"].append(np.r_[controller.goal_pos, controller.goal_ori.ravel()])
        payload = directory / "episodes" / f"episode_{episode:03d}.npz"
        atomic_npz(
            payload,
            **{k: np.asarray(v) for k, v in rows.items()},
            boundary_reflections=boundary,
            setup_actions=np.asarray(setup["executed_setup_actions"]).reshape(-1, 7),
        )
        pair_path = directory / "episodes" / f"episode_{episode:03d}_contacts.json"
        atomic_json(pair_path, pairs)
        record["files"].extend((file_record(payload), file_record(pair_path)))
        record.update(
            status="complete",
            retained_transitions=len(commands),
            actual_contact_steps=sum(rows["robot_object_contact"]),
        )
    except BaseException as error:
        partial = directory / "episodes" / f"episode_{episode:03d}_invalid.npz"
        # Preserve partial raw evidence even when the native attempt fails.
        partial.parent.mkdir(parents=True, exist_ok=True)
        with partial.open("wb") as stream:
            np.savez_compressed(stream, **{k: np.asarray(v) for k, v in rows.items()})
        record["files"].append(file_record(partial))
        record.update(
            status="invalid",
            invalid_reason=f"{type(error).__name__}: {error}",
            retained_transitions=len(rows["actions"]),
        )
        if not isinstance(error, Exception):
            raise
    finally:
        if env is not None:
            env.close()
        record["seconds"] = time.monotonic() - started
        atomic_json(record_path, record)
    return record


def collect_corpus(artifacts: Path, config: Stage2Config, monitor) -> dict:
    schedule = read_json(artifacts / "inputs/episodes.json")
    records = []
    for item in schedule:
        monitor.check()
        record = collect_episode(artifacts / "corpus", item, config)
        records.append(record)
        print(
            f"collection: episode {item['episode_id'] + 1}/{len(schedule)}; "
            f"status={record['status']}",
            flush=True,
        )
    result = {
        "scheduled_attempts": len(records),
        "valid_episodes": sum(r["status"] == "complete" for r in records),
        "valid_transitions": sum(
            r["retained_transitions"] for r in records if r["status"] == "complete"
        ),
        "invalid_episodes": [r["episode_id"] for r in records if r["status"] != "complete"],
        "records": [
            file_record(artifacts / "corpus/records" / f"episode_{r['episode_id']:03d}.json")
            for r in records
        ],
    }
    atomic_json(artifacts / "corpus/summary.json", result)
    return result
