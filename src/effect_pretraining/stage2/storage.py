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
        self.stop_requested = False
        if self.used.get("open_reservation"):
            # A killed process cannot close its journal. Conservatively charge the gap.
            gap = max(0.0, time.time() - self.used["heartbeat_unix"])
            self.used["wall_seconds"] += gap
            if self.used.get("accelerator_active"):
                self.used["accelerator_seconds"] += gap
            self.used["conservative_crash_gap_seconds"] = (
                self.used.get("conservative_crash_gap_seconds", 0) + gap
            )

    def check(self, reserve_seconds: float = 0) -> None:
        import shutil

        if self.stop_requested:
            raise StopRequested("Stop requested at a safe boundary")
        elapsed = time.monotonic() - self.started
        gpu = 0 if self.active is None else time.monotonic() - self.active
        if (
            self.used["wall_seconds"] + elapsed + reserve_seconds >= self.wall_limit
            or self.used["accelerator_seconds"] + gpu + reserve_seconds >= self.accelerator_limit
        ):
            raise StopRequested("Stage 2 resource ceiling reached")
        if shutil.disk_usage(self.root).free < self.minimum:
            raise StopRequested("Free-space reserve reached")
        available = next(
            int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        if available < 2 * 1024**3:
            raise StopRequested("Host available-memory reserve reached")

    @contextmanager
    def accelerator(self):
        if self.active is not None:
            raise RuntimeError("Nested accelerator accounting is not permitted")
        self.check()
        self.active = time.monotonic()
        self.flush()
        try:
            yield
        finally:
            self.used["accelerator_seconds"] += time.monotonic() - self.active
            self.active = None
            self.flush()

    def flush(self) -> None:
        now = time.monotonic()
        self.used["wall_seconds"] += now - self.started
        if self.active is not None:
            self.used["accelerator_seconds"] += now - self.active
            self.active = now
        self.started = now
        self.used.update(
            open_reservation=True,
            heartbeat_unix=time.time(),
            accelerator_active=self.active is not None,
        )
        atomic_json(self.path, self.used)

    def close(self) -> None:
        self.flush()
        self.used["open_reservation"] = False
        atomic_json(self.path, self.used)
