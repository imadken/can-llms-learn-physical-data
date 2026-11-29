"""Bounded, disposable native integration tests; never a production worker."""

import gc
import time
from types import SimpleNamespace

import numpy as np
import torch

from effect_pretraining.coordinates import NumericalCoordinates
from effect_pretraining.deployment import (
    generate_ordinary,
    observation_batch,
    official_initial_states,
)
from effect_pretraining.profiling import optimizer_for, prepare_baseline
from effect_pretraining.stage2.acquisition import prepare_bank
from effect_pretraining.stage2.archival import load_store
from effect_pretraining.stage2.checkpoints import (
    CheckpointMetadata,
    frozen_digest,
    parameter_digest,
    restore_resumable,
    save_resumable,
    save_scientific,
    trainable_parameters,
)
from effect_pretraining.stage2.collection import collect_corpus
from effect_pretraining.stage2.contact import make_environment
from effect_pretraining.stage2.contracts import Job, Stage2Config
from effect_pretraining.stage2.data import prepare_corpus_arrays
from effect_pretraining.stage2.planning import compute_allocation, learning_rate
from effect_pretraining.stage2.protocol import prepare_inputs, validate_environment
from effect_pretraining.stage2.storage import (
    ResourceMonitor,
    atomic_json,
    read_json,
)
from effect_pretraining.stage2.storage_budget import StorageAwareManager, StoragePolicy
from effect_pretraining.stage2.trainers import (
    arrays_at,
    calibrate_projectors,
    native_policy,
    numerical_model,
    numerical_step,
    task_step,
    transfer_action_weights,
)
from effect_pretraining.training_data import DemonstrationSampler

ENGINEERING_SEED = 99001


def engineering_corpus(root):
    config = Stage2Config(
        collection_seed=9952026, acquisition_seed=9972026, acquisition_snapshots_per_category=2
    )
    artifacts = root / "artifacts/stage2-engineering-v2"
    artifacts.mkdir(parents=True, exist_ok=True)
    schedule = [
        {
            "episode_id": index,
            "split": "train" if index < 4 else "development" if index < 6 else "evaluation",
            "intended_reset": "contact_attempt" if index % 2 else "free_motion",
            "native_reset_seed": config.collection_seed + index,
            "action_seed": [config.collection_seed, index],
            "retained_steps": 200,
        }
        for index in range(8)
    ]
    atomic_json(artifacts / "inputs/episodes.json", schedule)
    monitor = ResourceMonitor(artifacts, 1, 1, 10 * 1024**3)
    try:
        result = collect_corpus(artifacts, config, monitor)
        if result["valid_episodes"] != 8:
            raise ValueError("Engineering corpus has technical faults; do not replace attempts")
        prepare_corpus_arrays(artifacts, config)
        bank = prepare_bank(artifacts, config, monitor)
        result.update(
            scope="8 development-only episodes; not confirmatory corpus",
            production_episodes=0,
            bank_targets=bank["targets"],
            mean_episode_seconds=float(
                np.mean(
                    [
                        read_json(artifacts / "corpus/records" / f"episode_{i:03d}.json")["seconds"]
                        for i in range(8)
                    ]
                )
            ),
        )
        atomic_json(root / "audit/stage2/collection_validation.json", result)
        return result
    finally:
        monitor.close()


def optimizer_digest(optimizer):
    flattened = {}
    for index, values in optimizer.state_dict()["state"].items():
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                flattened[f"{index}/{name}"] = value
    return parameter_digest(flattened)


def resume_proof(model, optimizer, step, metadata, directory, store):
    directory.mkdir(parents=True, exist_ok=True)
    full = directory / "resume.pt"
    scientific = directory / "scientific.pt"
    save_resumable(full, model, optimizer, metadata)
    save_scientific(scientific, model, metadata)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(metadata.update + 1, metadata.total_updates)
    step(metadata.update + 1)
    expected = parameter_digest(trainable_parameters(model))
    expected_opt = optimizer_digest(optimizer)
    restore_resumable(full, model, optimizer, metadata)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(metadata.update + 1, metadata.total_updates)
    step(metadata.update + 1)
    if (
        parameter_digest(trainable_parameters(model)) != expected
        or optimizer_digest(optimizer) != expected_opt
    ):
        raise ValueError("Native CUDA interrupted/resumed update differs")
    records = [store.archive(path, evict=True).model_dump() for path in (full, scientific)]
    return {
        "exact_parameters_after_next_update": True,
        "exact_optimizer_after_next_update": True,
        "update": metadata.update + 1,
        "archives": records,
    }


def hardware_profile(root, *, recover_pre_update_fault=False):
    from libero.libero import benchmark

    target = root / "audit/stage2/hardware_profile.json"
    if target.exists():
        prior = read_json(target)
        history = target.with_name("hardware_profile_attempt1_preupdate_cuda.json")
        if not (
            recover_pre_update_fault
            and prior["status"] == "failed"
            and not prior["paths"]
            and not prior.get("completed_native_updates", 0)
            and "out of memory" in prior.get("error", "")
            and not history.exists()
        ):
            raise FileExistsError("Preserve profiling evidence; review the failed attempt first")
        target.replace(history)
    validate_environment(root)
    config = Stage2Config()
    production = root / "artifacts/stage2-v1"
    prepare_inputs(root, production, config)
    artifacts = root / "artifacts/stage2-engineering-v2"
    if not (root / "audit/stage2/collection_validation.json").exists():
        raise ValueError("Run bounded collection validation first")
    paths = read_json(root / "resolved_environment.json")["runtime_paths"]
    store = load_store(root / "artifacts/stage2-storage/binding.json")
    arrays = arrays_at(artifacts / "numerical_arrays.npz")
    coordinates = NumericalCoordinates.model_validate(
        read_json(artifacts / "numerical_interface.json")["coordinates"]
    )
    calibrate_projectors(artifacts, paths, (ENGINEERING_SEED,))
    report = {
        "status": "running",
        "production_experiments": 0,
        "completed_native_updates": 0,
        "engineering_seed": ENGINEERING_SEED,
        "paths": {},
        "native_validation": {},
        "fixed_effective_batches": [128, 32],
        "compute_definition": (
            "Synchronized update seconds including data sampling; "
            "excludes model/checkpoint construction and acquisition"
        ),
    }
    monitor = ResourceMonitor(artifacts / "profiling", 2, 2, 10 * 1024**3)
    (artifacts / "profiling").mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Native CUDA/BF16 required; no fallback precision")
        report["gpu"] = torch.cuda.get_device_name(0)
        with monitor.accelerator():
            transfer = None
            for kind in ("numerical", "task-10", "task-40"):
                monitor.check()
                sampler = None
                if kind == "numerical":
                    model = numerical_model(paths, artifacts, ENGINEERING_SEED).cuda()
                else:
                    model = prepare_baseline(native_policy(paths))
                    transfer_action_weights(
                        model, transfer, seed=ENGINEERING_SEED, regime="K", update=25
                    )
                    model = model.cuda()
                    sampler = DemonstrationSampler(
                        production / "inputs/demonstrations.json",
                        coordinates,
                        budget=int(kind.split("-")[1]),
                    )
                optimizer = optimizer_for(model)
                frozen = frozen_digest(model)
                rows = []
                torch.cuda.reset_peak_memory_stats()
                step = (
                    (
                        lambda u, model=model, optimizer=optimizer: numerical_step(
                            model,
                            optimizer,
                            arrays,
                            ENGINEERING_SEED,
                            u,
                            "K",
                            config.numerical_microbatch,
                        )
                    )
                    if kind == "numerical"
                    else (
                        lambda u, model=model, optimizer=optimizer, sampler=sampler: task_step(
                            model, optimizer, sampler, ENGINEERING_SEED, u, config.task_microbatch
                        )
                    )
                )
                for update in range(1, 26):
                    monitor.check()
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate(update, 5000 if kind == "numerical" else 10000)
                    torch.cuda.synchronize()
                    before = time.monotonic()
                    loss = step(update)
                    report["completed_native_updates"] += 1
                    seconds = time.monotonic() - before
                    rows.append(
                        {
                            "update": update,
                            "seconds": seconds,
                            "phase": "warmup" if update <= 5 else "measured",
                            "loss": loss,
                        }
                    )
                    atomic_json(target, report)
                    print(
                        f"engineering profile: {kind}; update={update}/25; seconds={seconds:.3f}",
                        flush=True,
                    )
                if frozen != frozen_digest(model):
                    raise ValueError("Frozen native parameters changed")
                report["paths"][kind] = {
                    "warmup_updates": 5,
                    "measured_updates": 20,
                    "mean_update_seconds": float(np.mean([r["seconds"] for r in rows[5:]])),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "updates": rows,
                }
                meta = CheckpointMetadata(
                    job_id=f"num-K-s{ENGINEERING_SEED}"
                    if kind == "numerical"
                    else f"engineering-{kind}",
                    architecture="NumericalFlow" if kind == "numerical" else "OrdinarySmolVLA",
                    base_checkpoint={
                        "sha256": read_json(root / "resolved_environment.json")["model"][
                            "weight_sha256"
                        ]
                    },
                    configuration={"warmup_fraction": 0.1},
                    provenance={"scope": "disposable engineering"},
                    update=25,
                    total_updates=5000 if kind == "numerical" else 10000,
                )
                if kind == "numerical":
                    transfer = {
                        "metadata": meta.model_dump(),
                        "trainable": trainable_parameters(model),
                        "frozen_sha256": frozen_digest(model),
                    }
                    transfer["parameter_sha256"] = parameter_digest(transfer["trainable"])
                    state = torch.from_numpy(arrays["states"][:1]).cuda()
                    noise = torch.randn(1, 16, 32, device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        a = model.generate(
                            state,
                            torch.zeros(1, 6, device="cuda"),
                            torch.ones(1, dtype=torch.bool, device="cuda"),
                            noise,
                        )
                        b = model.generate(
                            state,
                            torch.ones(1, 6, device="cuda"),
                            torch.ones(1, dtype=torch.bool, device="cuda"),
                            noise,
                        )
                    if not torch.equal(a, b):
                        raise ValueError("Masked effect altered native generated actions")
                    report["native_validation"]["masked_goal_invariance"] = True
                    before = time.monotonic()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        model.generate(
                            state,
                            torch.zeros(1, 6, device="cuda"),
                            torch.zeros(1, dtype=torch.bool, device="cuda"),
                            noise,
                        )
                    torch.cuda.synchronize()
                    report["numerical_generation_seconds"] = time.monotonic() - before
                    report["native_validation"]["numerical_resume"] = resume_proof(
                        model, optimizer, step, meta, artifacts / "profiling/numerical", store
                    )
                    del a, b, state, noise
                else:
                    sample = sampler.sample(ENGINEERING_SEED, 26, 1)
                    sample.pop("window_ids")
                    before = time.monotonic()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        generated = generate_ordinary(
                            model, sample, torch.randn(1, 16, 32, device="cuda")
                        )
                    torch.cuda.synchronize()
                    if generated.shape != (1, 16, 7) or not torch.isfinite(generated).all():
                        raise ValueError("Ordinary transferred inference failed")
                    report["paths"][kind]["generation_seconds"] = time.monotonic() - before
                    report["paths"][kind]["conditioning_removed"] = True
                    if kind == "task-10":
                        from effect_pretraining.stage2.evaluation import run_episode

                        suite = benchmark.get_benchmark_dict()["libero_goal"]()
                        env = make_environment(cameras=True, task=suite.tasks[0])
                        try:
                            np.random.seed(9940000)
                            report["native_validation"]["deployed_rollout"] = run_episode(
                                model,
                                env,
                                official_initial_states(suite, 0)[0],
                                coordinates,
                                suite.tasks[0].language,
                                config,
                                ENGINEERING_SEED,
                                0,
                                0,
                                score_success=False,
                                max_actions=8,
                            )
                        finally:
                            env.close()
                        report["native_validation"]["multimodal_resume"] = resume_proof(
                            model, optimizer, step, meta, artifacts / "profiling/task-10", store
                        )
                    del generated, sample
                if sampler is not None:
                    sampler.close()
                del step, optimizer, model
                gc.collect()
                torch.cuda.empty_cache()
                atomic_json(target, report)
            del transfer
        from effect_pretraining.stage2.acquisition import evaluate_acquisition

        scientific = report["native_validation"]["numerical_resume"]["archives"][1]
        atomic_json(
            artifacts / "jobs" / f"num-K-s{ENGINEERING_SEED}" / "checkpoints.json",
            {
                "scientific": {"25": {"archive": scientific}},
                "resumable": [],
                "completed": False,
                "required_scientific_updates": list(config.numerical_checkpoints),
            },
        )
        manager = StorageAwareManager(artifacts, store, StoragePolicy())
        context = SimpleNamespace(
            root=root,
            artifacts=artifacts,
            config=config,
            paths=paths,
            store=store,
            manager=manager,
            monitor=monitor,
        )
        report["native_validation"]["acquisition"] = evaluate_acquisition(
            context,
            Job(
                job_id="engineering-acquisition-K",
                kind="acquisition",
                regime="K",
                seed=ENGINEERING_SEED,
            ),
            dose=25,
        )
        suite = benchmark.get_benchmark_dict()["libero_goal"]()
        reset_samples = []
        for task_id, task in enumerate(suite.tasks):
            monitor.check()
            before = time.monotonic()
            env = make_environment(cameras=True, task=task)
            try:
                np.random.seed(9940000 + task_id)
                env.env.reset()
                raw = env.set_init_state(official_initial_states(suite, task_id)[0])
                for _ in range(10):
                    raw, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                batch = observation_batch(raw, coordinates, task.language)
                if batch["observation.state"].shape != (1, 8):
                    raise ValueError("Native task state dimensions differ")
                reset_samples.append(
                    {
                        "task_id": task_id,
                        "initial_state_index": 0,
                        "seconds": time.monotonic() - before,
                        "outcomes_scored": False,
                    }
                )
            finally:
                env.close()
        report["native_reset_validation"] = reset_samples
        numerical = report["paths"]["numerical"]["mean_update_seconds"]
        allocation = {
            str(b): compute_allocation(
                5000 * numerical, report["paths"][f"task-{b}"]["mean_update_seconds"]
            )
            for b in (10, 40)
        }
        training = 18 * 5000 * numerical + sum(
            (30 * 10000 + 6 * allocation[str(b)]["extra_updates"])
            * report["paths"][f"task-{b}"]["mean_update_seconds"]
            for b in (10, 40)
        )
        corpus = read_json(root / "audit/stage2/collection_validation.json")
        step_seconds = float(
            np.mean(np.load(artifacts / "corpus/episodes/episode_000.npz")["step_wall_seconds"])
        )
        generation = max(report["paths"][f"task-{b}"]["generation_seconds"] for b in (10, 40))
        evaluation = 36000 * (
            300 * (generation / 4 + step_seconds) + max(r["seconds"] for r in reset_samples)
        )
        acquisition = (
            2112 * report["numerical_generation_seconds"] + (1344 * 16 + 1024) * step_seconds
        )
        report["projection"] = {
            "training_seconds": training,
            "collection_seconds": corpus["mean_episode_seconds"] * 500,
            "maximum_horizon_evaluation_seconds": evaluation,
            "acquisition_seconds": acquisition,
            "provisional_E_allocation": allocation,
            "allocation_freezes_from_actual_5000_update_fit": True,
            "control_step_seconds": step_seconds,
            "total_seconds_with_25_percent_contingency": 1.25
            * (training + evaluation + acquisition + corpus["mean_episode_seconds"] * 500),
            "warning": (
                "Extrapolation assumes all 36000 rollouts reach 300 actions. "
                "Checkpoint/NAS overhead is additional; duration is not guaranteed."
            ),
        }
        report.update(status="passed", wall_seconds=time.monotonic() - started)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        monitor.close()
        atomic_json(target, report)
    return report
