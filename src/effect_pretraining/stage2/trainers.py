"""Shared native update primitives and resumable Stage 2 fit integration."""

import gc
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from effect_pretraining.coordinates import NumericalCoordinates
from effect_pretraining.effect_scaling import initialize_projector, reference_indices
from effect_pretraining.native_flow import NumericalFlow, load_native_policy, pad_native
from effect_pretraining.profiling import multimodal_loss, optimizer_for, prepare_baseline
from effect_pretraining.stage2.archival import ArchiveRecord
from effect_pretraining.stage2.checkpoints import (
    CheckpointMetadata,
    CheckpointRepository,
    frozen_digest,
    parameter_digest,
    restore_resumable,
)
from effect_pretraining.stage2.contracts import Stage2Config
from effect_pretraining.stage2.planning import learning_rate, numerical_id
from effect_pretraining.stage2.storage import atomic_json, digest, read_json, verify_record
from effect_pretraining.training_data import DemonstrationSampler, paired_update


def arrays_at(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def native_policy(paths):
    root = Path(__file__).resolve().parents[3]
    expected = read_json(root / "resolved_environment.json")["model"]["weight_sha256"]
    if digest(Path(paths["checkpoint"]) / "model.safetensors") != expected:
        raise ValueError("Immutable common base checkpoint changed")
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if available < 12 * 1024**3:
        from effect_pretraining.stage2.storage import StopRequested

        raise StopRequested("Native model admission requires 12 GiB available host memory")
    return load_native_policy(Path(paths["checkpoint"]), Path(paths["vlm_assets"]))


def calibrate_projectors(artifacts: Path, paths: dict, seeds) -> dict:
    arrays = arrays_at(artifacts / "numerical_arrays.npz")
    subset = reference_indices(len(arrays["states"]))
    policy = native_policy(paths)
    with torch.no_grad():
        tokens = policy.model.state_proj(pad_native(torch.from_numpy(arrays["states"][subset]), 32))
    records = {}
    for seed in seeds:
        projector, calculation = initialize_projector(
            tokens, torch.from_numpy(arrays["nominal_z"][subset]), 800000 + seed
        )
        if calculation["status"] != "calibrated":
            raise ValueError("Training-only projector calibration is degenerate")
        target = artifacts / "projectors" / f"seed-{seed}.safetensors"
        target.parent.mkdir(parents=True, exist_ok=True)
        save_file(projector.state_dict(), str(target))
        records[str(seed)] = calculation | {"path": str(target), "sha256": digest(target)}
    atomic_json(artifacts / "projectors/manifest.json", records)
    return records


def numerical_model(paths, artifacts, seed):
    policy = native_policy(paths)
    path = artifacts / "projectors" / f"seed-{seed}.safetensors"
    expected = read_json(artifacts / "projectors/manifest.json")[str(seed)]
    if digest(path) != expected["sha256"]:
        raise ValueError("Projector initialization changed")
    projector = torch.nn.Linear(6, policy.model.state_proj.out_features)
    projector.load_state_dict(load_file(str(path)))
    return NumericalFlow(policy.model, projector).eval()


def transfer_action_weights(policy, payload, *, seed, regime, update):
    meta = CheckpointMetadata.model_validate(payload["metadata"])
    if meta.job_id != numerical_id(regime, seed) or meta.update != update:
        raise ValueError("Transfer source regime/seed/dose mismatch")
    if parameter_digest(payload["trainable"]) != payload["parameter_sha256"]:
        raise ValueError("Transfer checkpoint parameter digest mismatch")
    expected = {
        name
        for name, p in policy.named_parameters()
        if p.requires_grad and not name.startswith("model.state_proj.")
    }
    mapped = {
        "model." + name.removeprefix("native."): value
        for name, value in payload["trainable"].items()
        if name.startswith("native.")
    }
    if set(mapped) != expected:
        raise ValueError("Strict native action transfer key coverage failed")
    expected_frozen = {
        "native." + name: value
        for name, value in policy.model.state_dict().items()
        if "model." + name not in expected
    }
    if parameter_digest(expected_frozen) != payload["frozen_sha256"]:
        raise ValueError("Numerical source and ordinary policy have different frozen parameters")
    current = dict(policy.named_parameters())
    for name, value in mapped.items():
        if current[name].shape != value.shape or current[name].dtype != value.dtype:
            raise ValueError("Transfer architecture/precision mismatch")
    policy.load_state_dict(mapped, strict=False)
    if parameter_digest(mapped) != parameter_digest({name: current[name] for name in mapped}):
        raise ValueError("Transferred parameter values differ")
    if any("effect_projector" in name for name, _ in policy.named_parameters()):
        raise ValueError("Temporary conditioning leaked into deployed architecture")
    return parameter_digest(mapped)


def numerical_step(model, optimizer, arrays, seed, update, regime, microbatch):
    batch = paired_update(arrays, model.native, seed, update)
    if regime == "C":
        effects = torch.from_numpy(arrays["calibrated_z"][batch.indices])
    elif regime in ("P", "K", "D"):
        effects = {
            "P": torch.zeros_like(batch.nominal_z),
            "K": batch.nominal_z,
            "D": batch.measured_z,
        }[regime]
    else:
        raise ValueError("Unknown numerical conditioning regime")
    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, 128, microbatch):
        sl = slice(start, start + microbatch)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(
                batch.states[sl].to(device),
                effects[sl].to(device),
                batch.masked[sl].to(device),
                batch.actions[sl].to(device),
                noise=batch.noise[sl].to(device),
                time=batch.time[sl].to(device),
            )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite numerical loss")
        (loss * microbatch / 128).backward()
        total += float(loss.detach()) * microbatch / 128
    finish_step(model, optimizer)
    return total


def task_step(policy, optimizer, sampler, seed, update, microbatch):
    batch = sampler.sample(seed, update, 32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(np.random.SeedSequence([seed, 32000, update]).generate_state(1)[0]))
        noise = policy.model.sample_noise((32, 16, 32), "cpu")
        flow_time = policy.model.sample_time(32, "cpu")
    device = next(policy.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, 32, microbatch):
        sl = slice(start, start + microbatch)
        micro = {
            key: value[sl].to(device) if isinstance(value, torch.Tensor) else value[sl]
            for key, value in batch.items()
            if key != "window_ids"
        }
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = multimodal_loss(policy, micro, noise[sl].to(device), flow_time[sl].to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite multimodal loss")
        (loss * microbatch / 32).backward()
        total += float(loss.detach()) * microbatch / 32
    finish_step(policy, optimizer)
    return total


def finish_step(model, optimizer):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite native gradients")
    optimizer.step()
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()


def run_updates(model, optimizer, step, repository, metadata, monitor, *, interval=250):
    catalog = repository.catalog()
    if catalog["completed"]:
        return read_json(repository.directory / "fit.json")
    initial = 0
    if catalog["resumable"]:
        path = verify_record(catalog["resumable"][-1])
        saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        expected = metadata.model_copy(update={"update": saved["metadata"]["update"]})
        restore_resumable(path, model, optimizer, expected)
        initial = expected.update
    frozen = frozen_digest(model)
    timing_path = repository.directory / "timing.json"
    timing = (
        read_json(timing_path)
        if timing_path.exists()
        else {"update_seconds": {}, "checkpoint_seconds": 0.0}
    )
    last_saved = initial
    try:
        for update in range(initial + 1, metadata.total_updates + 1):
            monitor.check()
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(update, metadata.total_updates)
            started = time.monotonic()
            loss = step(update)
            timing["update_seconds"][str(update)] = time.monotonic() - started
            with (repository.directory / "loss.jsonl").open("a") as stream:
                stream.write(
                    __import__("json").dumps(
                        {
                            "update": update,
                            "loss": loss,
                            "learning_rate": optimizer.param_groups[0]["lr"],
                        }
                    )
                    + "\n"
                )
            if (
                update % interval == 0
                or update in repository.scientific_updates
                or update == metadata.total_updates
            ):
                if frozen_digest(model) != frozen:
                    raise ValueError("Frozen parameters changed during training")
                before = time.monotonic()
                repository.save(model, optimizer, metadata.model_copy(update={"update": update}))
                timing["checkpoint_seconds"] += time.monotonic() - before
                atomic_json(timing_path, timing)
                last_saved = update
                monitor.flush()
                print(
                    f"training: {metadata.job_id}; "
                    f"completed_updates={update}/{metadata.total_updates}",
                    flush=True,
                )
    except BaseException:
        # Save only a completed optimizer step. A mid-step interrupt resumes the last boundary.
        # Resource/stop checks occur before an update; do not serialize partial gradients.
        atomic_json(timing_path, timing)
        raise
    if last_saved != metadata.total_updates:
        raise ValueError("Final recovery boundary missing")
    result = {
        "job_id": metadata.job_id,
        "completed_updates": metadata.total_updates,
        "training_seconds": sum(timing["update_seconds"].values()),
        "checkpoint_seconds": timing["checkpoint_seconds"],
        "frozen_sha256": frozen,
        "effective_batch": 128 if metadata.architecture == "NumericalFlow" else 32,
        "native_precision": "FP32 trainable masters/Adam; native frozen dtypes; BF16 autocast",
    }
    if metadata.configuration.get("regime") == "E":
        result["extra_task_training_seconds"] = sum(
            seconds for update, seconds in timing["update_seconds"].items() if int(update) > 10000
        )
    atomic_json(repository.directory / "fit.json", result)
    return result


def fit_job(context, job, *, transfer_update=5000):
    with context.monitor.accelerator():
        return _fit_job(context, job, transfer_update=transfer_update)


def _fit_job(context, job, *, transfer_update=5000):
    config: Stage2Config = context.config
    total = config.numerical_updates if job.kind == "numerical" else config.task_updates
    if job.regime == "E":
        total = read_json(context.artifacts / "compute_allocation.json")[str(job.budget)][
            "total_updates"
        ]
    points = (
        config.numerical_checkpoints
        if job.kind == "numerical"
        else (config.early_task_updates, total)
    )
    repository = CheckpointRepository(
        context.artifacts / "jobs" / job.job_id, context.store, points
    )
    repository.directory.mkdir(parents=True, exist_ok=True)
    if repository.catalog()["completed"]:
        return read_json(repository.directory / "fit.json")
    sampler = None
    torch.manual_seed(job.seed)
    if job.kind == "numerical":
        model = numerical_model(context.paths, context.artifacts, job.seed).cuda()
        prepared = read_json(context.artifacts / "jobs/numerical-data/result.json")
        if digest(context.artifacts / "numerical_arrays.npz") != prepared["arrays_sha256"]:
            raise ValueError("Frozen numerical training arrays changed")
        arrays = arrays_at(context.artifacts / "numerical_arrays.npz")
        if job.regime == "C":
            if (
                digest(context.artifacts / "calibrated_nominal_labels.npz")
                != prepared["calibrated_labels_sha256"]
            ):
                raise ValueError("Frozen calibrated labels changed")
            arrays.update(arrays_at(context.artifacts / "calibrated_nominal_labels.npz"))
        data_sha = digest(context.artifacts / "numerical_arrays.npz")
        source_sha = None
    else:
        model = prepare_baseline(native_policy(context.paths))
        source_sha = None
        if job.regime in ("P", "K", "D", "C"):
            source = CheckpointRepository(
                context.artifacts / "jobs" / numerical_id(job.regime, job.seed),
                context.store,
                config.numerical_checkpoints,
            )
            row = ArchiveRecord.model_validate(
                source.catalog()["scientific"][str(transfer_update)]["archive"]
            )
            with context.store.local(row) as path:
                payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
                if payload["metadata"]["provenance"]["lock_sha256"] != context.lock_sha:
                    raise ValueError("Transfer source belongs to another protocol")
                source_sha = transfer_action_weights(
                    model, payload, seed=job.seed, regime=job.regime, update=transfer_update
                )
                del payload
        model = model.cuda()
        coordinates = NumericalCoordinates.model_validate(
            read_json(context.artifacts / "numerical_interface.json")["coordinates"]
        )
        sampler = DemonstrationSampler(
            context.artifacts / "inputs/demonstrations.json", coordinates, budget=job.budget
        )
        for row in sampler.manifest:
            if digest(Path(row["demonstration_path"])) != row["demonstration_sha256"]:
                sampler.close()
                raise ValueError("Frozen demonstration dataset changed")
        data_sha = digest(context.artifacts / "inputs/demonstrations.json")
    optimizer = optimizer_for(model)
    meta = CheckpointMetadata(
        job_id=job.job_id,
        architecture="NumericalFlow" if job.kind == "numerical" else "OrdinarySmolVLA",
        base_checkpoint={
            "sha256": read_json(context.root / "audit/stage2/shared_assets.json")["base_model"][
                "sha256"
            ]
        },
        configuration={
            "warmup_fraction": 0.1,
            "config_sha256": context.config_sha,
            "budget": job.budget,
            "seed": job.seed,
            "regime": job.regime,
            "transfer_update": transfer_update if job.kind == "task" else None,
        },
        provenance={
            "data_sha256": data_sha,
            "transfer_sha256": source_sha,
            "lock_sha256": context.lock_sha,
            "conditioning_labels_sha256": digest(
                context.artifacts / "calibrated_nominal_labels.npz"
            )
            if job.kind == "numerical" and job.regime == "C"
            else None,
        },
        update=0,
        total_updates=total,
    )
    step = (
        (
            lambda update, model=model, optimizer=optimizer: numerical_step(
                model, optimizer, arrays, job.seed, update, job.regime, config.numerical_microbatch
            )
        )
        if job.kind == "numerical"
        else (
            lambda update, model=model, optimizer=optimizer: task_step(
                model, optimizer, sampler, job.seed, update, config.task_microbatch
            )
        )
    )
    try:
        result = run_updates(
            model,
            optimizer,
            step,
            repository,
            meta,
            context.monitor,
            interval=config.checkpoint_interval,
        )
        context.manager.complete(repository)
        return result
    finally:
        if sampler is not None:
            sampler.close()
        del optimizer, model
        gc.collect()
        torch.cuda.empty_cache()
