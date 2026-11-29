"""Paired 30-reset evaluation; technical faults never become measured failures."""

import gc
import time

import numpy as np
import torch

from effect_pretraining.coordinates import NumericalCoordinates
from effect_pretraining.deployment import (
    generate_ordinary,
    observation_batch,
    official_initial_states,
)
from effect_pretraining.profiling import prepare_baseline
from effect_pretraining.stage2.archival import ArchiveRecord
from effect_pretraining.stage2.cameras import camera_scope
from effect_pretraining.stage2.checkpoints import CheckpointRepository, restore_scientific
from effect_pretraining.stage2.collection import atomic_npz, integration_state
from effect_pretraining.stage2.contact import make_environment
from effect_pretraining.stage2.contracts import DiagnosticOutcome, Outcome
from effect_pretraining.stage2.planning import task_id
from effect_pretraining.stage2.storage import (
    atomic_json,
    digest,
    file_record,
    read_json,
)
from effect_pretraining.stage2.trainers import native_policy


def episode_noise(config, seed, task, entry, replan):
    generator = torch.Generator().manual_seed(
        int(
            np.random.SeedSequence(
                [config.evaluation_seed, seed, task, entry, replan]
            ).generate_state(1)[0]
        )
    )
    return torch.randn(1, 16, 32, generator=generator)


def run_episode(
    policy,
    env,
    initial_state,
    coordinates,
    language,
    config,
    seed,
    task,
    entry,
    *,
    score_success,
    max_actions=None,
    actions=None,
    trace=None,
    optimized_cameras=False,
):
    """Run one native episode. Engineering callers disable outcome access explicitly."""
    actions = [] if actions is None else actions
    trace = [] if trace is None else trace
    limit = (
        config.rollout_actions if max_actions is None else min(max_actions, config.rollout_actions)
    )
    device = next(policy.parameters()).device
    env.env.reset()
    raw = env.set_init_state(initial_state)
    with camera_scope(env, optimized_cameras) as camera:
        for warmup in range(config.warmup_actions):
            if camera is not None:
                camera.render = warmup == config.warmup_actions - 1
            raw, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        trace.append(integration_state(env))
        success, replan = False, 0
        generation_seconds = []
        while len(actions) < limit and not success:
            before = time.monotonic()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                chunk = generate_ordinary(
                    policy,
                    observation_batch(raw, coordinates, language),
                    episode_noise(config, seed, task, entry, replan).to(device),
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            generation_seconds.append(time.monotonic() - before)
            commands = chunk[0, : config.actions_per_replan].float().cpu().numpy()
            if not np.isfinite(commands).all():
                raise FloatingPointError("Nonfinite deployed actions")
            for command in commands:
                if camera is not None:
                    camera.render = (len(actions) + 1) % config.actions_per_replan == 0
                physical = np.clip(
                    coordinates.action(command, inverse=True),
                    coordinates.action_min,
                    coordinates.action_max,
                )
                raw, _, _, _ = env.step(physical)
                actions.append(physical)
                trace.append(integration_state(env))
                if score_success:
                    success = bool(env.env._check_success())
                if success or len(actions) == limit:
                    break
            replan += 1
        return {
            "success": success if score_success else None,
            "actions": len(actions),
            "outcomes_scored": score_success,
            "replans": replan,
            "mean_generation_seconds": float(np.mean(generation_seconds)),
        }


def evaluate_job(context, job, *, fit_override=None):
    with context.monitor.accelerator():
        return _evaluate_job(context, job, fit_override=fit_override)


def _evaluate_job(context, job, *, fit_override=None):
    from libero.libero import benchmark

    config = context.config
    bank = read_json(context.artifacts / "inputs/resets.json")
    bank_sha = digest(context.artifacts / "inputs/resets.json")
    fit = task_id(job.regime, job.seed, job.budget) if fit_override is None else fit_override
    schema = DiagnosticOutcome if job.regime == "C" else Outcome
    total = (
        config.task_updates
        if job.regime != "E"
        else read_json(context.artifacts / "compute_allocation.json")[str(job.budget)][
            "total_updates"
        ]
    )
    point = config.early_task_updates if job.checkpoint == "early" else total
    repository = CheckpointRepository(
        context.artifacts / "jobs" / fit, context.store, (config.early_task_updates, total)
    )
    record = ArchiveRecord.model_validate(repository.catalog()["scientific"][str(point)]["archive"])
    policy = prepare_baseline(native_policy(context.paths))
    with context.store.local(record) as path:
        meta = restore_scientific(path, policy)
        if meta["job_id"] != fit or meta["update"] != point:
            raise ValueError("Evaluation checkpoint identity mismatch")
        if (
            getattr(context, "lock_sha", None) is not None
            and meta["provenance"]["lock_sha256"] != context.lock_sha
        ):
            raise ValueError("Evaluation source belongs to another protocol")
    policy = policy.cuda()
    coordinates = NumericalCoordinates.model_validate(
        read_json(context.artifacts / "numerical_interface.json")["coordinates"]
    )
    directory = context.artifacts / "jobs" / job.job_id
    (directory / "episodes").mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    started = time.monotonic()
    try:
        for task_id_value, task in enumerate(suite.tasks):
            task_manifest = bank["tasks"][task_id_value]
            if (
                task_manifest["task_name"] != task.name
                or task_manifest["language"] != task.language
            ):
                raise ValueError("Frozen task order/instruction changed")
            for name in ("initial_states", "bddl"):
                if (
                    digest(__import__("pathlib").Path(task_manifest[f"{name}_path"]))
                    != task_manifest[f"{name}_sha256"]
                ):
                    raise ValueError("Frozen evaluation environment input changed")
            entries = official_initial_states(suite, task_id_value)
            for entry in task_manifest["selected_entries"]:
                context.monitor.check()
                output = directory / "episodes" / f"task{task_id_value:02d}-reset{entry:02d}.json"
                attempts = 0
                if output.exists():
                    existing = schema.model_validate(read_json(output))
                    if (
                        existing.policy_sha256 != record.sha256
                        or existing.evaluation_bank_sha256 != bank_sha
                    ):
                        raise ValueError("Resume would mix policy/reset banks")
                    if existing.status == "valid":
                        continue
                    attempts = len(list((directory / "faults").glob(f"{output.stem}-*.json")))
                    if attempts >= 2:
                        raise RuntimeError(
                            "Prespecified one technical retry exhausted; review required"
                        )
                env = None
                actions, trace = [], []
                raw_record = {
                    "regime": job.regime,
                    "seed": job.seed,
                    "budget": job.budget,
                    "checkpoint": job.checkpoint,
                    "task_id": task_id_value,
                    "reset_index": entry,
                    "policy_sha256": record.sha256,
                    "evaluation_bank_sha256": bank_sha,
                    "status": "technical_fault",
                    "success": None,
                    "actions": 0,
                }
                try:
                    np.random.seed(
                        int(
                            np.random.SeedSequence(
                                [config.evaluation_seed, job.seed, task_id_value, entry]
                            ).generate_state(1)[0]
                        )
                    )
                    env = make_environment(cameras=True, task=task)
                    result = run_episode(
                        policy,
                        env,
                        entries[entry],
                        coordinates,
                        task.language,
                        config,
                        job.seed,
                        task_id_value,
                        entry,
                        score_success=True,
                        optimized_cameras=True,
                        actions=actions,
                        trace=trace,
                    )
                    success = result["success"]
                    raw_record.update(status="valid", success=success, actions=len(actions))
                    evidence = directory / "traces" / f"{output.stem}.npz"
                    atomic_npz(
                        evidence,
                        actions=np.asarray(actions),
                        integration_states=np.asarray(trace),
                    )
                    xml = env.sim.model.get_xml()
                    xml_sha = __import__("hashlib").sha256(xml.encode()).hexdigest()
                    model_path = directory / "traces/models" / f"{xml_sha}.xml"
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    if not model_path.exists():
                        model_path.write_text(xml)
                    atomic_json(
                        directory / "traces" / f"{output.stem}-evidence.json",
                        {"model": file_record(model_path), "trace": file_record(evidence)},
                    )
                except Exception as error:
                    raw_record.update(
                        error=f"{type(error).__name__}: {error}", actions=len(actions)
                    )
                    partial = directory / "faults" / f"{output.stem}-{attempts + 1}.npz"
                    partial.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        partial, actions=np.asarray(actions), integration_states=np.asarray(trace)
                    )
                    atomic_json(
                        directory / "faults" / f"{output.stem}-{attempts + 1}.json",
                        raw_record | {"partial_evidence": file_record(partial)},
                    )
                    atomic_json(output, schema.model_validate(raw_record).model_dump())
                    raise

                finally:
                    if env is not None:
                        env.close()
                atomic_json(output, schema.model_validate(raw_record).model_dump())
                context.monitor.flush()
            print(f"evaluation: {job.job_id}; tasks_complete={task_id_value + 1}/10", flush=True)

    finally:
        del policy
        gc.collect()
        torch.cuda.empty_cache()
    rows = [
        schema.model_validate(read_json(p)) for p in sorted((directory / "episodes").glob("*.json"))
    ]
    if len(rows) != 300 or any(row.status != "valid" for row in rows):
        raise ValueError("Incomplete evaluation; inference prohibited")
    result = {
        "episodes": 300,
        "policy_sha256": record.sha256,
        "evaluation_bank_sha256": bank_sha,
        "seconds": time.monotonic() - started,
        "outcomes_hidden_from_progress": True,
    }
    atomic_json(directory / "evaluation.json", result)
    context.manager.archive_milestone(directory / "traces", completed=True, consumers_complete=True)
    if (directory / "faults").exists():
        context.manager.archive_milestone(
            directory / "faults", completed=True, consumers_complete=True
        )
    return result
