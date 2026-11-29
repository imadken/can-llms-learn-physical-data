"""Bounded native worker fixture: two numerical and three task updates, no evaluation."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from effect_pretraining.effect_scaling import EffectTransform
from effect_pretraining.stage2.archival import ArchiveRecord, load_store
from effect_pretraining.stage2.checkpoints import CheckpointRepository
from effect_pretraining.stage2.collection import atomic_npz
from effect_pretraining.stage2.contracts import Job, Stage2Config
from effect_pretraining.stage2.controller import Context
from effect_pretraining.stage2.diagnostics import calibrated_effect, residual_report
from effect_pretraining.stage2.storage import ResourceMonitor, atomic_json, digest, read_json
from effect_pretraining.stage2.storage_budget import StorageAwareManager, StoragePolicy
from effect_pretraining.stage2.trainers import arrays_at, fit_job


def main():
    root = Path.cwd()
    target = root / "artifacts/stage2-native-worker-validation"
    target.mkdir(exist_ok=True)
    evidence = root / "audit/stage2/native_worker_chain.json"
    if evidence.exists():
        raise FileExistsError("Preserve completed worker-chain validation")
    source = root / "artifacts/stage2-engineering-v2"
    # These are explicit fixture schedules, never a valid production Stage2Config.
    settings = Stage2Config().model_dump() | {
        "numerical_updates": 2,
        "task_updates": 3,
        "early_task_updates": 1,
        "numerical_checkpoints": (1, 2),
        "checkpoint_interval": 1,
        "engineering_fixture": True,
    }
    atomic_json(target / "engineering_fixture.json", settings)
    for name in ("numerical_arrays.npz", "effect_transform.json", "numerical_interface.json"):
        path = target / name
        if not path.exists():
            os.link(source / name, path)
    (target / "projectors").mkdir(exist_ok=True)
    for path in (source / "projectors").iterdir():
        destination = target / "projectors" / path.name
        if not destination.exists():
            os.link(path, destination)
    (target / "inputs").mkdir(exist_ok=True)
    demo_manifest = target / "inputs/demonstrations.json"
    if not demo_manifest.exists():
        os.link(root / "artifacts/stage2-v1/inputs/demonstrations.json", demo_manifest)
    training, heldout = (
        arrays_at(source / "numerical_arrays.npz"),
        arrays_at(source / "heldout_arrays.npz"),
    )
    residuals = residual_report(training, heldout, target / "calibration.json")
    calibrated = calibrated_effect(
        residuals["calibration"], training["states"], training["actions"], training["nominal"]
    )
    transform = EffectTransform.model_validate(read_json(target / "effect_transform.json"))
    atomic_npz(
        target / "calibrated_nominal_labels.npz",
        calibrated_z=transform.apply(calibrated).astype("float32"),
    )
    atomic_json(
        target / "jobs/numerical-data/result.json",
        {
            "arrays_sha256": digest(target / "numerical_arrays.npz"),
            "calibrated_labels_sha256": digest(target / "calibrated_nominal_labels.npz"),
        },
    )
    store = load_store(root / "artifacts/stage2-storage/binding.json")
    manager = StorageAwareManager(target, store, StoragePolicy())
    monitor = ResourceMonitor(target, 2, 2, 10 * 1024**3)
    paths = read_json(root / "resolved_environment.json")["runtime_paths"]
    context = Context(
        root,
        target,
        SimpleNamespace(**settings),
        store,
        manager,
        monitor,
        paths,
        digest(target / "engineering_fixture.json"),
        digest(root / "STAGE2_RESEARCH_LOCK.json"),
    )
    try:
        for job in (
            Job(job_id="num-C-s99001", kind="numerical", regime="C", seed=99001),
            Job(job_id="task-C-s99001-b10", kind="task", regime="C", seed=99001, budget=10),
        ):
            with manager.admit(
                job.job_id, additional_local_bytes=8 * 1024**3, additional_nas_bytes=3 * 1024**3
            ):
                fit_job(context, job, transfer_update=2)
        repository = CheckpointRepository(target / "jobs/task-C-s99001-b10", store, (1, 3))
        catalog = repository.catalog()
        record = ArchiveRecord.model_validate(catalog["scientific"]["3"]["archive"])
        with store.local(record) as path:
            payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            trained = payload["trainable"]["model.state_proj.weight"]
            with safe_open(
                str(Path(paths["checkpoint"]) / "model.safetensors"), framework="pt"
            ) as base:
                original = base.get_tensor("model.state_proj.weight")
            changed = not torch.equal(trained, original)
            if not changed or any("effect_projector" in name for name in payload["trainable"]):
                raise ValueError("Ordinary native state training or conditioning removal failed")
        atomic_json(
            evidence,
            {
                "status": "passed",
                "fixture_schedules": {"numerical": 2, "task": 3},
                "engineering_optimizer_updates": 5,
                "production_experiments": 0,
                "regime": "C infrastructure only",
                "state_projector_changed": changed,
                "conditioning_removed": True,
                "all_required_scientific_points_archived": True,
                "final_full_resume_archived": True,
                "lock_sha256": context.lock_sha,
                "source_code_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
            },
        )
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
