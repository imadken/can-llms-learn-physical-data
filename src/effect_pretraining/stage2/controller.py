"""Sequential, dependency-checked controller with explicit final-review authorization."""

import signal
from dataclasses import dataclass
from pathlib import Path

from effect_pretraining.stage2.archival import load_store
from effect_pretraining.stage2.contracts import Stage2Config
from effect_pretraining.stage2.planning import campaign_jobs
from effect_pretraining.stage2.protocol import verify_protocol
from effect_pretraining.stage2.storage import (
    ResourceMonitor,
    atomic_json,
    digest,
    exclusive,
    file_record,
    read_json,
    verify_record,
)
from effect_pretraining.stage2.storage_budget import StorageAwareManager, StoragePolicy


@dataclass
class Context:
    root: Path
    artifacts: Path
    config: Stage2Config
    store: object
    manager: StorageAwareManager
    monitor: ResourceMonitor
    paths: dict
    config_sha: str
    lock_sha: str


class Controller:
    def __init__(self, context, workers, jobs=None, validator=None):
        self.context, self.workers = context, workers
        self.validator = validator
        self.jobs = campaign_jobs(context.config) if jobs is None else jobs
        self.path = context.artifacts / "campaign.json"
        self.validate_dag()

    def validate_dag(self):
        seen = set()
        for job in self.jobs:
            if job.job_id in seen or not set(job.dependencies) <= seen:
                raise ValueError(
                    "DAG has duplicate, missing, cyclic, or non-topological dependencies"
                )
            if job.kind not in self.workers:
                raise ValueError(f"No execution worker: {job.kind}")
            seen.add(job.job_id)

    def state(self):
        state = (
            read_json(self.path)
            if self.path.exists()
            else {"jobs": {}, "lock_sha256": self.context.lock_sha}
        )
        if state["lock_sha256"] != self.context.lock_sha:
            raise ValueError("An existing campaign cannot change protocol lock")
        for row in state["jobs"].values():
            if row["status"] == "complete":
                for output in row["outputs"]:
                    verify_record(output)
        return state

    def run(self, *, only=None):
        context = self.context
        with exclusive(context.artifacts / "controller.lock"):
            state = self.state()
            selected = (
                self.jobs if only is None else [job for job in self.jobs if job.job_id == only]
            )
            if not selected:
                raise ValueError("Unknown milestone")
            for job in selected:
                if state["jobs"].get(job.job_id, {}).get("status") == "complete":
                    continue
                if any(
                    state["jobs"].get(dep, {}).get("status") != "complete"
                    for dep in job.dependencies
                ):
                    raise RuntimeError("Milestone dependencies are incomplete")
                for dependency in job.dependencies:
                    for output in state["jobs"][dependency]["outputs"]:
                        verify_record(output)
                if self.validator is not None and self.validator() != context.lock_sha:
                    raise ValueError("Protocol changed between milestones")
                context.monitor.check()
                directory = context.artifacts / "jobs" / job.job_id
                directory.mkdir(parents=True, exist_ok=True)
                state["jobs"][job.job_id] = {"status": "running", "kind": job.kind}
                atomic_json(self.path, state)
                try:
                    # Includes next atomic checkpoint, staging, one milestone, and reserves.
                    with context.manager.admit(
                        job.job_id,
                        additional_local_bytes=10 * 1024**3,
                        additional_nas_bytes=3 * 1024**3,
                    ):
                        result = self.workers[job.kind](context, job)
                        result_path = directory / "result.json"
                        atomic_json(result_path, result)
                        state["jobs"][job.job_id] = {
                            "status": "complete",
                            "kind": job.kind,
                            "outputs": [file_record(result_path)],
                        }
                        atomic_json(self.path, state)
                except BaseException as error:
                    state["jobs"][job.job_id] = {
                        "status": "paused",
                        "kind": job.kind,
                        "error_type": type(error).__name__,
                    }
                    atomic_json(self.path, state)
                    raise
                finally:
                    context.monitor.flush()
                completed = sum(row["status"] == "complete" for row in state["jobs"].values())
                print(
                    f"campaign: completed {job.job_id}; jobs_complete={completed}/{len(self.jobs)}",
                    flush=True,
                )
            return state


def launch(
    root, artifacts, *, wall_hours, accelerator_hours, approval=None, resume=False, only=None
):
    from effect_pretraining.stage2.workers import worker_map

    lock_sha = verify_protocol(root, artifacts)
    gate = read_json(root / "audit/stage2/readiness_gate.json")
    if gate["status"] != "ready_for_author_review" or gate["lock_sha256"] != lock_sha:
        raise ValueError("A passing, matching readiness review package is required")
    authorization = artifacts / "production_authorization.json"
    if resume:
        if not authorization.exists() or read_json(authorization)["lock_sha256"] != lock_sha:
            raise ValueError("Resume requires a prior explicit production review authorization")
    else:
        if approval != lock_sha:
            raise ValueError(
                "Pass --confirm-production-review with the exact lock SHA256 after final review"
            )
        atomic_json(authorization, {"lock_sha256": lock_sha, "explicit_operator_review": True})
    config = Stage2Config.model_validate(read_json(root / "configs/stage2_locked.json"))
    policy = StoragePolicy.model_validate(read_json(root / "configs/stage2_storage.json")["policy"])
    store = load_store(root / "artifacts/stage2-storage/binding.json")
    store.capacity(42 * 1024**3 - policy.minimum_free_local_bytes, local=True)
    if not resume:
        store.capacity(180 * 1024**3, local=False)
    manager = StorageAwareManager(artifacts, store, policy)
    monitor = ResourceMonitor(
        artifacts, wall_hours, accelerator_hours, policy.minimum_free_local_bytes
    )
    context = Context(
        root,
        artifacts,
        config,
        store,
        manager,
        monitor,
        read_json(root / "resolved_environment.json")["runtime_paths"],
        digest(root / "configs/stage2_locked.json"),
        lock_sha,
    )
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, lambda *_: setattr(monitor, "stop_requested", True))
    try:
        return Controller(
            context, worker_map(), validator=lambda: verify_protocol(root, artifacts, assets=False)
        ).run(only=only)
    finally:
        monitor.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
