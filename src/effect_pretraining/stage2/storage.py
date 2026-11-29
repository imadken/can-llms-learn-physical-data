"""Atomic, checksummed records and verified checkpoint recovery."""

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text())


def file_record(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": digest(path), "bytes": path.stat().st_size}


def verify_record(record: dict) -> Path:
    path = Path(record["path"])
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Missing or truncated artifact: {path}")
    if digest(path) != record["sha256"]:
        raise ValueError(f"Corrupted artifact: {path}")
    return path


@contextmanager
def exclusive(path: Path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another controller owns this campaign") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class StopRequested(RuntimeError):
    """A resource limit or interrupt requests a resumable boundary."""


class ResourceMonitor:
    def __init__(
        self,
        root: Path,
        wall_hours: float,
        accelerator_hours: float,
        min_free_bytes: int = 2 * 1024**3,
    ):
        if min(wall_hours, accelerator_hours) <= 0:
            raise ValueError("Explicit positive resource ceilings are required")
        self.root, self.path = root, root / "resources.json"
        self.wall_limit, self.accelerator_limit = wall_hours * 3600, accelerator_hours * 3600
        self.minimum = min_free_bytes
        self.started = time.monotonic()
        self.used = (
            read_json(self.path)
            if self.path.exists()
            else {"wall_seconds": 0.0, "accelerator_seconds": 0.0}
        )
        self.active = None

    def check(self, reserve_seconds: float = 0) -> None:
        import shutil

        elapsed = time.monotonic() - self.started
        gpu = 0 if self.active is None else time.monotonic() - self.active
        if (
            self.used["wall_seconds"] + elapsed + reserve_seconds >= self.wall_limit
            or self.used["accelerator_seconds"] + gpu + reserve_seconds >= self.accelerator_limit
        ):
            raise StopRequested("Stage 2 resource ceiling reached")
        if shutil.disk_usage(self.root).free < self.minimum:
            raise StopRequested("Free-space reserve reached")

    @contextmanager
    def accelerator(self):
        if self.active is not None:
            raise RuntimeError("Nested accelerator accounting is not permitted")
        self.check()
        self.active = time.monotonic()
        try:
            yield
        finally:
            self.used["accelerator_seconds"] += time.monotonic() - self.active
            self.active = None
            self.flush()

    def flush(self) -> None:
        now = time.monotonic()
        self.used["wall_seconds"] += now - self.started
        self.started = now
        atomic_json(self.path, self.used)
