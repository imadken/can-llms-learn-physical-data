"""Peak SSD admission, cumulative NAS forecasting, and sequential archival barriers."""

import hashlib
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from effect_pretraining.stage2.archival import ArchiveRecord, NasUnavailable, TieredStore
from effect_pretraining.stage2.checkpoints import CheckpointRepository
from effect_pretraining.stage2.contracts import Stage2Config
from effect_pretraining.stage2.planning import campaign_jobs, workload
from effect_pretraining.stage2.storage import (
    atomic_json,
    exclusive,
    file_record,
    read_json,
    verify_record,
)

GIB = 1024**3


class StoragePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    active_jobs: int = Field(default=1, ge=1, le=1)
    recovery_slots: int = Field(default=2, ge=2, le=2)
    minimum_free_local_bytes: int = 10 * GIB
    additional_working_limit_bytes: int = 32 * GIB
    minimum_free_nas_bytes: int = 10 * GIB
    numerical_dataset_allowance_bytes: int = 2 * GIB
    milestone_output_allowance_bytes: int = GIB
    log_allowance_bytes: int = GIB


def projection(
    numerical_weights: int,
    task_weights: int,
    config: Stage2Config,
    policy: StoragePolicy,
    *,
    rollout_state_width: int,
    historical_bytes: int = 0,
) -> dict:
    numerical_scientific = 18 * len(config.numerical_checkpoints)
    task_scientific = 60 * 2
    scientific = numerical_scientific * numerical_weights + task_scientific * task_weights
    # Final resumable bundles reuse scientific weights and add only two FP32 Adam moments.
    final_training_state = 18 * 2 * numerical_weights + 60 * 2 * task_weights
    full_old = numerical_scientific * 3 * numerical_weights + task_scientific * 3 * task_weights
    largest = max(numerical_weights, task_weights)
    components = {
        "two_active_recovery_slots": 6 * largest,
        "next_atomic_recovery_write": 3 * largest,
        "scientific_atomic_write": largest,
        "final_optimizer_state_atomic_write": 2 * largest,
        "on_demand_staging": 3 * largest,
        "numerical_dataset": policy.numerical_dataset_allowance_bytes,
        "current_milestone_outputs": policy.milestone_output_allowance_bytes,
        "logs_and_manifests": policy.log_allowance_bytes,
    }
    peak = sum(components.values())
    # Conservative uncompressed ceiling, not a claim that compression always attains a ratio.
    rollouts = 36000 * (300 * (rollout_state_width + 7) * 8 + 64 * 1024)
    nas = (
        scientific
        + final_training_state
        + rollouts
        + policy.numerical_dataset_allowance_bytes
        + policy.log_allowance_bytes
    )
    if peak > policy.additional_working_limit_bytes:
        raise ValueError("The stated local working envelope cannot cover atomic/staging peaks")
    return {
        "workload": workload(config),
        "scientific_checkpoint_count": numerical_scientific + task_scientific,
        "completed_resumable_bundle_count": 78,
        "before_full_state_checkpoint_bytes": full_old,
        "after_scientific_weight_bytes": scientific,
        "after_final_optimizer_rng_state_bytes": final_training_state,
        "after_cumulative_checkpoint_bytes": scientific + final_training_state,
        "peak_additional_local_components": components,
        "peak_additional_local_bytes": peak,
        "minimum_free_local_reserve_bytes": policy.minimum_free_local_bytes,
        "local_admission_bytes": peak + policy.minimum_free_local_bytes,
        "configured_local_envelope_bytes": policy.additional_working_limit_bytes,
        "rollout_state_width_bound": rollout_state_width,
        "nas_uncompressed_rollout_upper_bytes": rollouts,
        "nas_numerical_data_allowance_bytes": policy.numerical_dataset_allowance_bytes,
        "nas_logs_metadata_serialization_allowance_bytes": policy.log_allowance_bytes,
        "additional_nas_bytes": nas,
        "historical_migration_bytes": historical_bytes,
        "nas_capacity_required_with_history_and_reserve_bytes": nas
        + historical_bytes
        + policy.minimum_free_nas_bytes,
        "shared_assets_already_local_are_not_copied": True,
        "optional_diagnostics_not_in_primary_budget": True,
        "production_launched": False,
    }


class StorageAwareManager:
    """Storage barrier for campaign workers; it cannot launch a training loop itself."""

    def __init__(self, root: Path, store: TieredStore, policy: StoragePolicy):
        self.root, self.store, self.policy = root, store, policy
        self.store.require_local(root)
        self.store.local_reserve = policy.minimum_free_local_bytes
        self.store.nas_reserve = policy.minimum_free_nas_bytes

    def pending_completed_jobs(self) -> list[Path]:
        return [
            path.parent
            for path in self.root.glob("jobs/*/checkpoints.json")
            if (
                read_json(path).get("completion_requested") and not read_json(path).get("completed")
            )
            or (read_json(path).get("completed") and read_json(path).get("resumable"))
        ]

    def flush_pending(self) -> None:
        for directory in self.pending_completed_jobs():
            catalog = read_json(directory / "checkpoints.json")
            CheckpointRepository(
                directory, self.store, tuple(catalog["required_scientific_updates"])
            ).archive_completed()

    @contextmanager
    def admit(self, job_id: str, *, additional_local_bytes: int, additional_nas_bytes: int):
        if not job_id or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for c in job_id
        ):
            raise ValueError("Unsafe job ID")
        self.root.mkdir(parents=True, exist_ok=True)
        with exclusive(self.root / "active-job.lock"):
            self.store.guard.verify()
            self.flush_pending()
            marker = self.root / "active-job.json"
            if marker.exists():
                prior = read_json(marker)
                if prior["job_id"] != job_id:
                    raise RuntimeError(
                        "Resume the pending recovery job before admitting another job"
                    )
            occupied = sum(
                p.stat().st_size for p in self.root.rglob("*") if p.is_file() and not p.is_symlink()
            )
            if occupied + additional_local_bytes > self.policy.additional_working_limit_bytes:
                raise OSError("Rolling local working-space envelope exhausted")
            self.store.capacity(additional_local_bytes, local=True)
            self.store.capacity(additional_nas_bytes, local=False)
            atomic_json(
                marker,
                {
                    "job_id": job_id,
                    "state": "active",
                    "additional_local_bytes": additional_local_bytes,
                },
            )
            try:
                yield self.root / "jobs" / job_id
            except BaseException as error:
                atomic_json(
                    marker,
                    {
                        "job_id": job_id,
                        "state": "paused_for_recovery",
                        "error_type": type(error).__name__,
                    },
                )
                raise
            else:
                marker.unlink(missing_ok=True)

    def complete(self, repository: CheckpointRepository) -> dict:
        catalog = repository.catalog()
        catalog.update(
            completion_requested=True,
            required_scientific_updates=list(repository.scientific_updates),
        )
        atomic_json(repository.catalog_path, catalog)
        return repository.archive_completed()

    def archive_milestone(
        self, directory: Path, *, completed: bool, consumers_complete: bool = False
    ) -> list[dict]:
        import tarfile

        if not completed or not consumers_complete:
            raise ValueError(
                "Never evict active/incomplete outputs or data still needed by consumers"
            )
        if not directory.absolute().is_relative_to(self.root.absolute()):
            raise ValueError("Milestone is outside this campaign's working directory")
        manifest = directory / "archived-milestone.json"
        if manifest.exists():
            result = read_json(manifest)
            self.store.verify_remote(ArchiveRecord.model_validate(result["archive"]))
            for item in result["members"]:
                path = Path(item["path"])
                if path.suffix != ".json" and path.exists():
                    verify_record(item).unlink()
            return [result["archive"]]
        files = [
            p
            for p in sorted(directory.rglob("*"))
            if p.is_file() and not p.is_symlink() and not p.name.startswith(".")
        ]
        self.store.capacity(sum(p.stat().st_size for p in files) + 1024**2, local=True)
        bundle = directory / ".stage2-evidence.tar"
        members = []
        with tarfile.open(bundle, "w:") as archive:
            for path in files:
                members.append(file_record(path) | {"member": str(path.relative_to(directory))})
                archive.add(path, arcname=members[-1]["member"], recursive=False)
        # Validate every member; NPZ evidence is already lossless compressed.
        with tarfile.open(bundle, "r:") as archive:
            for item in members:
                with archive.extractfile(item["member"]) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                        raise ValueError("Milestone archive member mismatch")
        record = self.store.archive(bundle, evict=True)
        atomic_json(
            manifest,
            {
                "archive": record.model_dump(),
                "members": members,
                "metadata_json_retained_locally": True,
            },
        )
        self.store.verify_remote(record)
        for item in members:
            path = Path(item["path"])
            if path.suffix != ".json":
                verify_record(item).unlink()
        return [record.model_dump()]

    @contextmanager
    def staged_milestone(self, manifest: Path):
        import shutil
        import tarfile

        value = read_json(manifest)
        record = ArchiveRecord.model_validate(value["archive"])
        target = self.store.staging / f"unpacked-{record.sha256}"
        with exclusive(self.store.staging / f".{record.sha256}.unpack-lease"):
            with self.store.local(record) as bundle:
                self.store.capacity(sum(item["bytes"] for item in value["members"]), local=True)
                with tarfile.open(bundle, "r:") as source:
                    for item in value["members"]:
                        relative = Path(item["member"])
                        if relative.is_absolute() or ".." in relative.parts:
                            raise ValueError("Unsafe archived milestone member")
                        member = source.getmember(item["member"])
                        if not member.isfile():
                            raise ValueError("Milestones restore only regular data files")
                        path = target / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        if path.exists():
                            verify_record(item | {"path": str(path)})
                            continue
                        temp = path.with_name(f".{path.name}.partial")
                        with source.extractfile(member) as raw, temp.open("wb") as output:
                            shutil.copyfileobj(raw, output)
                        verify_record(item | {"path": str(temp)})
                        temp.replace(path)
                try:
                    yield target
                finally:
                    try:
                        self.store.verify_remote(record)
                    except (NasUnavailable, OSError, ValueError):
                        pass
                    else:
                        shutil.rmtree(target)


def storage_dry_run(config: Stage2Config) -> dict:
    jobs = campaign_jobs(config)
    return {
        "jobs": len(jobs),
        "numerical_fits": sum(j.kind == "numerical" for j in jobs),
        "downstream_fits": sum(j.kind == "task" for j in jobs),
        "evaluation_jobs": sum(j.kind == "evaluation" for j in jobs),
        "active_training_jobs_at_once": 1,
        "milestone_policy": "archive and verify before admitting the next worker",
        "production_gate": "paused pending author review of revised storage plan",
        "production_launched": False,
    }
