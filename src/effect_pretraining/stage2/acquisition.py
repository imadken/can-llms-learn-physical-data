"""Frozen same-context target pairs and per-seed native acquisition controls."""

import shutil
from pathlib import Path

import numpy as np
import torch

from effect_pretraining.acquisition import score_effect, summarize_scores
from effect_pretraining.coordinates import (
    ControllerMap,
    NumericalCoordinates,
    endpoint_effect,
    nominal_effect,
)
from effect_pretraining.effect_scaling import EffectTransform
from effect_pretraining.simulation import (
    excitation_actions,
    load_snapshot,
    restore_snapshot,
    robot_pose,
)
from effect_pretraining.stage2.archival import ArchiveRecord
from effect_pretraining.stage2.checkpoints import CheckpointRepository, restore_scientific
from effect_pretraining.stage2.collection import atomic_npz, integration_state
from effect_pretraining.stage2.contact import make_environment
from effect_pretraining.stage2.storage import atomic_json, file_record, read_json, verify_record
from effect_pretraining.stage2.trainers import numerical_model


def prepare_bank(artifacts, config, monitor):
    directory = artifacts / "acquisition-bank"
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        result = read_json(manifest_path)
        for row in result["files"]:
            verify_record(row)
        return result
    directory.mkdir(parents=True, exist_ok=True)
    schedule = read_json(artifacts / "inputs/episodes.json")
    interface = read_json(artifacts / "numerical_interface.json")
    mapping = ControllerMap.model_validate(interface["controller_map"])
    coordinates = NumericalCoordinates.model_validate(interface["coordinates"])
    selected = []
    rng = np.random.default_rng(config.acquisition_seed)
    for category in ("free_motion", "contact_attempt"):
        candidates = [
            (item["episode_id"], offset)
            for item in schedule
            if item["split"] == "evaluation" and item["intended_reset"] == category
            for offset in config.snapshot_offsets
        ]
        for index in rng.permutation(len(candidates))[: config.acquisition_snapshots_per_category]:
            episode, offset = candidates[index]
            selected.append(
                {"episode_id": episode, "offset": offset, "intended_category": category}
            )
    if len(selected) != 2 * config.acquisition_snapshots_per_category:
        raise ValueError("Prespecified acquisition bank is incomplete")
    states, positions, rotations, nominal, measured = [], [], [], [], []
    files = []
    for index, item in enumerate(selected):
        monitor.check()
        episode, offset = item["episode_id"], item["offset"]
        record = read_json(artifacts / "corpus/records" / f"episode_{episode:03d}.json")
        if record["status"] != "complete":
            raise ValueError(
                "Selected bank episode is invalid; never select a favorable replacement"
            )
        for kind, source in (
            ("snapshot", artifacts / "corpus/snapshots" / f"ep{episode:03d}_t{offset:03d}.npz"),
            ("model", artifacts / "corpus/models" / f"episode_{episode:03d}.xml"),
        ):
            target = directory / f"{index:03d}-{kind}{source.suffix}"
            shutil.copyfile(source, target)
            item[kind] = file_record(target)
            files.append(item[kind])
        with np.load(
            artifacts / "corpus/episodes" / f"episode_{episode:03d}.npz", allow_pickle=False
        ) as data:
            p, r = data["positions"][offset], data["rotations"][offset]
            states.append(coordinates.state(data["states"][offset]))
            commands0 = data["actions"][offset : offset + 16]
        commands1, _ = excitation_actions(
            p,
            r,
            16,
            np.random.default_rng(
                np.random.SeedSequence([config.acquisition_seed, episode, offset, 1])
            ),
            mapping,
        )
        env = make_environment()
        try:
            env.reset_from_xml_string(Path(item["model"]["path"]).read_text())
            snapshot = load_snapshot(Path(item["snapshot"]["path"]))
            k, d = [], []
            for reference, commands in enumerate((commands0, commands1)):
                restore_snapshot(env, snapshot)
                trace = []
                for action in commands:
                    env.step(action)
                    trace.append(integration_state(env))
                ideal = nominal_effect(p, r, commands, mapping)
                actual = endpoint_effect(p, r, *robot_pose(env))
                k.append(ideal)
                d.append(actual)
                path = directory / f"{index:03d}-reference{reference}.npz"
                atomic_npz(
                    path,
                    actions=commands,
                    integration_states=np.asarray(trace),
                    nominal=ideal,
                    measured=actual,
                )
                files.append(file_record(path))
            positions.append(p)
            rotations.append(r)
            nominal.append(k)
            measured.append(d)
        finally:
            env.close()
    target = directory / "targets.npz"
    atomic_npz(
        target,
        states=np.asarray(states, dtype=np.float32),
        positions=np.asarray(positions),
        rotations=np.asarray(rotations),
        nominal=np.asarray(nominal),
        measured=np.asarray(measured),
    )
    files.append(file_record(target))
    result = {
        "snapshots": selected,
        "files": files,
        "targets": len(selected) * 2,
        "selection": (
            "Seeded category-stratified schedule, before outcomes; "
            "two reference chunks at the same snapshot"
        ),
        "acquisition_not_a_selection_gate": True,
    }
    atomic_json(manifest_path, result)
    return result


def acquisition_rule(rows, seeds, expected_targets=64):
    result = {}
    for regime in ("K", "D"):
        values = {}
        for seed in seeds:
            native = [
                row
                for row in rows
                if row["seed"] == seed
                and row["regime"] == regime
                and row["domain"] == ("nominal" if regime == "K" else "measured")
            ]
            expected = {
                (snapshot, target) for snapshot in range(expected_targets // 2) for target in (0, 1)
            }
            for mode in ("matched", "masked", "P", "mismatched"):
                keys = [(row["snapshot"], row["target"]) for row in native if row["mode"] == mode]
                if len(keys) != expected_targets or set(keys) != expected:
                    raise ValueError("Acquisition control matrix is incomplete or duplicated")
            groups = {
                mode: summarize_scores(
                    [
                        r
                        for r in rows
                        if r["seed"] == seed
                        and r["regime"] == regime
                        and r["domain"] == ("nominal" if regime == "K" else "measured")
                        and r["mode"] == mode
                    ]
                )
                for mode in ("matched", "masked", "P", "mismatched")
            }
            if any(group["targets"] == 0 for group in groups.values()):
                raise ValueError("Acquisition requires every per-seed native control")
            matched = groups["matched"]
            attainment = all(
                matched["joint_attainment_percent"] - groups[other]["joint_attainment_percent"]
                >= 10
                for other in ("masked", "P")
            )
            errors = all(
                matched[key] < groups[other][key]
                for other in ("masked", "P")
                for key in ("mean_translation_error_mm", "mean_rotation_error_degrees")
            )
            values[str(seed)] = {"groups": groups, "criterion_met": attainment and errors}
            supplied = [
                {
                    key.removeprefix("supplied_"): value
                    for key, value in row.items()
                    if key.startswith("supplied_")
                }
                for row in native
                if row["mode"] == "mismatched"
            ]
            if supplied and all("joint_attained" in row for row in supplied):
                values[str(seed)]["mismatched_supplied_goal"] = summarize_scores(supplied)
        result[regime] = {
            "seeds": values,
            "established_all_six": all(row["criterion_met"] for row in values.values()),
            "passing_seeds": sum(row["criterion_met"] for row in values.values()),
            "no_training_selection": True,
        }
    return result


def evaluate_acquisition(context, job, *, dose=5000, output_root=None):
    with context.monitor.accelerator():
        return _evaluate_acquisition(context, job, dose=dose, output_root=output_root)


def _evaluate_acquisition(context, job, *, dose=5000, output_root=None):
    config = context.config
    base = context.artifacts / "acquisition" if output_root is None else output_root
    directory = base / f"{job.job_id}-u{dose}"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = read_json(context.artifacts / "acquisition-bank/manifest.json")
    for item in manifest["files"]:
        verify_record(item)
    with np.load(context.artifacts / "acquisition-bank/targets.npz", allow_pickle=False) as data:
        bank = {key: data[key].copy() for key in data.files}
    interface = read_json(context.artifacts / "numerical_interface.json")
    coordinates = NumericalCoordinates.model_validate(interface["coordinates"])
    mapping = ControllerMap.model_validate(interface["controller_map"])
    transform = EffectTransform.model_validate(
        read_json(context.artifacts / "effect_transform.json")
    )
    model = numerical_model(context.paths, context.artifacts, job.seed).cuda()
    repository = CheckpointRepository(
        context.artifacts / "jobs" / f"num-{job.regime}-s{job.seed}",
        context.store,
        config.numerical_checkpoints,
    )
    checkpoint = ArchiveRecord.model_validate(
        repository.catalog()["scientific"][str(dose)]["archive"]
    )
    with context.store.local(checkpoint) as path:
        meta = restore_scientific(path, model)
        if meta["job_id"] != f"num-{job.regime}-s{job.seed}" or meta["update"] != dose:
            raise ValueError("Acquisition policy identity/dose mismatch")
        if (
            getattr(context, "lock_sha", None) is not None
            and meta["provenance"]["lock_sha256"] != context.lock_sha
        ):
            raise ValueError("Acquisition source belongs to another protocol")
    records = []
    env = make_environment()
    try:
        for index, item in enumerate(manifest["snapshots"]):
            context.monitor.check()
            path = directory / f"snapshot-{index:03d}.json"
            if path.exists():
                records.extend(read_json(path))
                continue
            env.reset_from_xml_string(verify_record(item["model"]).read_text())
            snapshot = load_snapshot(verify_record(item["snapshot"]))
            p, r = bank["positions"][index], bank["rotations"][index]
            state = torch.from_numpy(bank["states"][index : index + 1]).cuda()
            generator = torch.Generator().manual_seed(
                int(
                    np.random.SeedSequence(
                        [config.acquisition_seed, job.seed, item["episode_id"], item["offset"]]
                    ).generate_state(1)[0]
                )
            )
            noise = torch.randn(1, 16, 32, generator=generator).cuda()
            rows = []
            spaces = ("nominal", "measured") if job.regime in ("P", "K") else ("measured",)
            for domain in spaces:
                goals = bank[domain][index]
                generated = {}
                cases = (
                    [("P", None)]
                    if job.regime == "P"
                    else [("matched0", 0), ("matched1", 1), ("masked", None)]
                )
                for case, supplied in cases:
                    effect = np.zeros(6) if supplied is None else transform.apply(goals[supplied])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        chunk = (
                            model.generate(
                                state,
                                torch.tensor(effect[None], dtype=torch.float32, device="cuda"),
                                torch.tensor([case == "masked"], device="cuda"),
                                noise,
                            )[0]
                            .float()
                            .cpu()
                            .numpy()
                        )
                    commands = coordinates.action(chunk, inverse=True)
                    clipped = np.clip(commands, coordinates.action_min, coordinates.action_max)
                    if domain == "nominal":
                        realized = nominal_effect(p, r, commands, mapping)
                        trace = np.empty((0,))
                    else:
                        restore_snapshot(env, snapshot)
                        trace = []
                        for action in clipped:
                            env.step(action)
                            trace.append(integration_state(env))
                        realized = endpoint_effect(p, r, *robot_pose(env))
                    generated[case] = realized
                    atomic_npz(
                        directory / f"{index:03d}-{domain}-{case}.npz",
                        commands=commands,
                        executed=clipped,
                        realized=realized,
                        integration_states=np.asarray(trace),
                    )
                for target in (0, 1):
                    modes = (
                        [("P", "P", target)]
                        if job.regime == "P"
                        else [
                            ("matched", f"matched{target}", target),
                            ("masked", "masked", target),
                            ("mismatched", f"matched{1 - target}", 1 - target),
                        ]
                    )
                    for mode, case, supplied in modes:
                        row = {
                            "seed": job.seed,
                            "regime": job.regime,
                            "domain": domain,
                            "mode": mode,
                            "snapshot": index,
                            "target": target,
                            "dose": dose,
                            **score_effect(generated[case], goals[target]),
                        }
                        row.update(
                            {
                                "supplied_" + k: v
                                for k, v in score_effect(generated[case], goals[supplied]).items()
                            }
                        )
                        rows.append(row)
                    zero = {
                        "seed": job.seed,
                        "regime": job.regime,
                        "domain": domain,
                        "mode": "zero",
                        "snapshot": index,
                        "target": target,
                        "dose": dose,
                        **score_effect(np.zeros(6), goals[target]),
                    }
                    rows.append(zero)
            atomic_json(path, rows)
            records.extend(rows)
    finally:
        env.close()
        del model
        __import__("gc").collect()
        torch.cuda.empty_cache()
    atomic_json(directory / "scores.json", records)
    context.manager.archive_milestone(directory, completed=True, consumers_complete=True)
    return {
        "scores": file_record(directory / "scores.json"),
        "checkpoint_sha256": checkpoint.sha256,
    }
