"""Exact-precision scientific weights and complete, rolling training recovery state."""

import hashlib
import json
import os
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from effect_pretraining.stage2.archival import ArchiveRecord, TieredStore
from effect_pretraining.stage2.storage import atomic_json, file_record, read_json, verify_record


class CheckpointMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    job_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    architecture: str
    base_checkpoint: dict[str, str]
    configuration: dict
    provenance: dict
    update: int = Field(ge=0)
    total_updates: int = Field(gt=0)


def parameter_digest(values: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(values.items()):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(json.dumps(list(value.shape)).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def trainable_parameters(model) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.named_parameters()
        if value.requires_grad
    }


def frozen_digest(model) -> str:
    trained = {name for name, p in model.named_parameters() if p.requires_grad}
    return parameter_digest(
        {name: value for name, value in model.state_dict().items() if name not in trained}
    )


def rng_state() -> dict:
    state = np.random.get_state()
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        "python": random.getstate(),
        "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
    }


def restore_rng(state: dict, *, cuda: bool) -> None:
    torch.set_rng_state(state["torch_cpu"])
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], np.array(value[1], dtype=np.uint32), *value[2:]))
    if cuda:
        if not state["torch_cuda"]:
            raise ValueError("A CUDA resume requires its saved CUDA RNG states")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def atomic_torch(path: Path, payload: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    # Check the actual serialized archive, rather than trusting a successful write call.
    check = torch.load(temporary, map_location="cpu", weights_only=True, mmap=True)
    if check["format"] != payload["format"] or check["metadata"] != payload["metadata"]:
        raise ValueError("Checkpoint read-after-write validation failed")
    if "trainable" in check and parameter_digest(check["trainable"]) != check["parameter_sha256"]:
        raise ValueError("Serialized parameter digest mismatch")
    del check
    record = file_record(temporary)
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return record | {"path": str(path.absolute())}


def save_scientific(path: Path, model, metadata: CheckpointMetadata) -> dict:
    weights = trainable_parameters(model)
    return atomic_torch(
        path,
        {
            "format": "stage2-scientific-v1",
            "trainable": weights,
            "parameter_sha256": parameter_digest(weights),
            "frozen_sha256": frozen_digest(model),
            "metadata": metadata.model_dump(),
            "precision": {name: str(tensor.dtype) for name, tensor in weights.items()},
        },
    )


def save_resumable(
    path: Path, model, optimizer, metadata: CheckpointMetadata, scheduler=None
) -> dict:
    weights = trainable_parameters(model)
    scheduler_record = (
        {"kind": type(scheduler).__qualname__, "state": scheduler.state_dict()}
        if scheduler is not None
        else {
            "kind": "stateless-linear-cosine",
            "state": {
                "total_updates": metadata.total_updates,
                "warmup_fraction": metadata.configuration.get("warmup_fraction", 0.1),
                "last_update": metadata.update,
            },
        }
    )
    return atomic_torch(
        path,
        {
            "format": "stage2-resumable-v1",
            "trainable": weights,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler_record,
            "rng": rng_state(),
            "progress": {"completed_updates": metadata.update},
            "parameter_sha256": parameter_digest(weights),
            "frozen_sha256": frozen_digest(model),
            "metadata": metadata.model_dump(),
        },
    )


def _load_weights(model, payload: dict, expected: CheckpointMetadata | None = None) -> None:
    metadata = CheckpointMetadata.model_validate(payload["metadata"])
    if expected is not None and metadata != expected:
        raise ValueError("Checkpoint configuration/provenance/progress mismatch")
    if parameter_digest(payload["trainable"]) != payload["parameter_sha256"]:
        raise ValueError("Checkpoint weight digest mismatch")
    names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if names != set(payload["trainable"]):
        raise ValueError("Strict trainable-key coverage failed")
    if frozen_digest(model) != payload["frozen_sha256"]:
        raise ValueError("Frozen base parameters differ from the checkpoint")
    current = dict(model.named_parameters())
    for name, value in payload["trainable"].items():
        if current[name].shape != value.shape or current[name].dtype != value.dtype:
            raise ValueError("Architecture or exact weight precision mismatch")
    model.load_state_dict(payload["trainable"], strict=False)
    if parameter_digest({name: current[name] for name in names}) != payload["parameter_sha256"]:
        raise ValueError("Reconstructed parameters differ")


def restore_scientific(path: Path, model, expected=None) -> dict:
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if payload["format"] != "stage2-scientific-v1":
        raise ValueError("Not a scientific weights-only checkpoint")
    _load_weights(model, payload, expected)
    return payload["metadata"]


def _clone_state(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_state(item) for item in value)
    return value


def restore_payload(payload: dict, model, optimizer, expected=None, scheduler=None) -> dict:
    if payload["format"] not in {"stage2-resumable-v1", "stage2-resume-reference-v1"}:
        raise ValueError("Not complete resumable state")
    _load_weights(model, payload, expected)
    optimizer.load_state_dict(_clone_state(payload["optimizer"]))
    if scheduler is not None:
        if payload["scheduler"]["kind"] != type(scheduler).__qualname__:
            raise ValueError("Scheduler implementation mismatch")
        scheduler.load_state_dict(payload["scheduler"]["state"])
    elif payload["scheduler"]["kind"] != "stateless-linear-cosine":
        raise ValueError("The saved stateful scheduler must be supplied on resume")
    restore_rng(payload["rng"], cuda=next(model.parameters()).is_cuda)
    return payload["metadata"]


def restore_resumable(path: Path, model, optimizer, expected=None, scheduler=None) -> dict:
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return restore_payload(payload, model, optimizer, expected, scheduler)


class CheckpointRepository:
    """One active job, two recovery slots, immutable scientific checkpoints on NAS."""

    def __init__(self, directory: Path, store: TieredStore, scientific_updates: tuple[int, ...]):
        self.directory, self.store = directory, store
        self.store.require_local(directory)
        self.scientific_updates = scientific_updates
        self.catalog_path = directory / "checkpoints.json"

    def catalog(self) -> dict:
        value = (
            read_json(self.catalog_path)
            if self.catalog_path.exists()
            else {"resumable": [], "scientific": {}, "completed": False}
        )
        required = value.setdefault("required_scientific_updates", list(self.scientific_updates))
        if required != list(self.scientific_updates):
            raise ValueError("Required scientific checkpoint schedule changed")
        return value

    def _drain_superseded(self, catalog: dict) -> None:
        pending = catalog.get("superseded_rolling_slots", [])
        if not any("path" in item and Path(item["path"]).exists() for item in pending):
            return
        if len(catalog["resumable"]) < 2:
            raise ValueError("Two verified successors are required before rolling cleanup")
        for item in catalog["resumable"][-2:]:
            verify_record(item)
        for item in pending:
            if "path" in item and Path(item["path"]).exists():
                verify_record(item).unlink()

    def _publish_scientific(self, catalog: dict) -> None:
        for update, item in list(catalog["scientific"].items()):
            if "archive" in item:
                self.store.verify_remote(ArchiveRecord.model_validate(item["archive"]))
                continue
            local = item["local"]
            registered = self.store.records().get(local["path"])
            if registered is not None and not Path(local["path"]).exists():
                if registered.sha256 != local["sha256"]:
                    raise ValueError(
                        "Interrupted publication points to different scientific weights"
                    )
                self.store.verify_remote(registered)
                archive = registered
            else:
                path = verify_record(local)
                archive = self.store.archive(path, expected_sha256=local["sha256"], evict=True)
            catalog["scientific"][update] = {"archive": archive.model_dump()}
            atomic_json(self.catalog_path, catalog)

    def save(self, model, optimizer, metadata: CheckpointMetadata, scheduler=None) -> dict:
        catalog = self.catalog()
        if catalog["completed"]:
            raise ValueError("A completed immutable job cannot accept further updates")
        self._drain_superseded(catalog)
        if catalog["resumable"]:
            latest = verify_record(catalog["resumable"][-1])
            prior = torch.load(latest, weights_only=True, map_location="cpu", mmap=True)
            if metadata.update <= prior["metadata"]["update"]:
                if (
                    metadata.model_dump() != prior["metadata"]
                    or parameter_digest(trainable_parameters(model)) != prior["parameter_sha256"]
                ):
                    raise ValueError("Refuse nonmonotonic or conflicting checkpoint progress")
                self.store.guard.verify()
                self._publish_scientific(catalog)
                return catalog
        # Worst-case next write includes a full resume and scheduled scientific weights.
        weights = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
        additional = 3 * weights + (weights if metadata.update in self.scientific_updates else 0)
        self.store.capacity(additional + 8 * 1024**2, local=True)
        self.directory.mkdir(parents=True, exist_ok=True)
        resume = save_resumable(
            self.directory / f"resume-u{metadata.update:06d}.pt",
            model,
            optimizer,
            metadata,
            scheduler,
        )
        if metadata.update in self.scientific_updates:
            scientific = save_scientific(
                self.directory / f"weights-u{metadata.update:06d}.pt", model, metadata
            )
            catalog["scientific"][str(metadata.update)] = {"local": scientific}
        catalog["resumable"] = [r for r in catalog["resumable"] if r["path"] != resume["path"]] + [
            resume
        ]
        # Register the new, fully verified recovery point before superseding an older slot.
        atomic_json(self.catalog_path, catalog)
        while len(catalog["resumable"]) > 2:
            verify_record(catalog["resumable"][-1])
            verify_record(catalog["resumable"][-2])
            obsolete = catalog["resumable"].pop(0)
            catalog.setdefault("superseded_rolling_slots", []).append(
                obsolete | {"superseded_by": resume["sha256"]}
            )
            atomic_json(self.catalog_path, catalog)
            verify_record(obsolete).unlink()
        # A disappearing NAS pauses publication after retaining the newest local recovery state.
        self.store.guard.verify()
        self._publish_scientific(catalog)
        return catalog

    def archive_completed(self) -> dict:
        catalog = self.catalog()
        self._drain_superseded(catalog)
        if catalog["completed"]:
            self.store.verify_remote(ArchiveRecord.model_validate(catalog["final_resume"]))
            self.store.verify_remote(ArchiveRecord.model_validate(catalog["final_weights"]))
            for item in catalog["resumable"]:
                if Path(item["path"]).exists():
                    verify_record(item).unlink()
            catalog["resumable"] = []
            atomic_json(self.catalog_path, catalog)
            return catalog
        self._publish_scientific(catalog)
        if not catalog["resumable"]:
            raise ValueError("No verified final recovery point")
        latest = verify_record(catalog["resumable"][-1])
        payload = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        update = payload["metadata"]["update"]
        if update != payload["metadata"]["total_updates"]:
            raise ValueError("Completion requires the actual final scheduled update")
        required = {str(u) for u in self.scientific_updates}
        if not required <= set(catalog["scientific"]):
            raise ValueError("A required scientific checkpoint is missing")
        scientific = ArchiveRecord.model_validate(catalog["scientific"][str(update)]["archive"])
        with self.store.local(scientific) as path:
            weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if weights["parameter_sha256"] != payload["parameter_sha256"]:
                raise ValueError("Final recovery and scientific weights differ")
        # Final resume is a lossless two-object bundle. Reuse the scientific weights;
        # archive optimizer/scheduler/RNG once instead of duplicating the weight bytes.
        payload.pop("trainable")
        payload["format"] = "stage2-resume-reference-v1"
        payload["weights_reference"] = scientific.model_dump()
        state_file = self.directory / "final-training-state.pt"
        archived = self.store.records().get(str(state_file.absolute()))
        if archived is not None:
            with self.store.local(archived) as path:
                saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                if (
                    saved["metadata"] != payload["metadata"]
                    or saved["parameter_sha256"] != payload["parameter_sha256"]
                    or saved["weights_reference"] != payload["weights_reference"]
                ):
                    raise ValueError("Archived final state disagrees with the pending job")
        else:
            state_record = atomic_torch(state_file, payload)
            archived = self.store.archive(
                state_file, expected_sha256=state_record["sha256"], evict=True
            )
        self.store.verify_remote(archived)
        self.store.verify_remote(scientific)
        catalog.update(
            completed=True,
            final_resume=archived.model_dump(),
            final_weights=scientific.model_dump(),
        )
        atomic_json(self.catalog_path, catalog)
        # Both components of the exact final resume are now verified persistent copies.
        for item in catalog["resumable"]:
            path = Path(item["path"])
            if path.exists():
                verify_record(item).unlink()
        catalog["resumable"] = []
        atomic_json(self.catalog_path, catalog)
        return catalog

    @contextmanager
    def final_payload(self):
        catalog = self.catalog()
        if not catalog["completed"]:
            raise ValueError("The job has not archived its final training state")
        record = ArchiveRecord.model_validate(catalog["final_resume"])
        with self.store.local(record) as state_path:
            payload = torch.load(state_path, map_location="cpu", weights_only=True, mmap=True)
            weights_record = ArchiveRecord.model_validate(payload["weights_reference"])
            if weights_record.model_dump() != catalog["final_weights"]:
                raise ValueError("Training state references a different scientific checkpoint")
            with self.store.local(weights_record) as weights_path:
                weights = torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
                payload["trainable"] = weights["trainable"]
                if parameter_digest(payload["trainable"]) != payload["parameter_sha256"]:
                    raise ValueError("Archived resume reconstruction failed")
                yield payload
