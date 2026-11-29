"""Verified local/NAS archival with mount-bound I/O and on-demand SSD staging."""

import gzip
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from effect_pretraining.stage2.storage import atomic_json, digest, exclusive, read_json

NETWORK_FILESYSTEMS = {"cifs", "nfs", "nfs4", "fuse.sshfs"}
BUFFER = 8 * 1024**2


class NasUnavailable(RuntimeError):
    """The configured network filesystem is unavailable or has changed identity."""


class MountBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    mount_point: str
    source: str
    filesystem: str


class ArchiveRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    original_path: str
    archive_path: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    stored_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bytes: int = Field(ge=0)
    stored_bytes: int = Field(ge=0)
    codec: str = "none"
    mount: MountBinding


def mounted_filesystems() -> list[dict]:
    def unescape(value):
        for escaped, literal in ((r"\040", " "), (r"\011", "\t"), (r"\012", "\n"), (r"\134", "\\")):
            value = value.replace(escaped, literal)
        return value

    result = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields, extra = left.split(), right.split()
        major, minor = map(int, fields[2].split(":"))
        result.append(
            {
                "mount_id": int(fields[0]),
                "device": os.makedev(major, minor),
                "mount_point": unescape(fields[4]),
                "filesystem": extra[0],
                "source": unescape(extra[1]),
            }
        )
    return result


class MountGuard:
    def __init__(self, binding: MountBinding, reader=mounted_filesystems):
        self.binding, self.reader = binding, reader

    @classmethod
    def discover(cls, mount_point: Path):
        target = str(mount_point.absolute())
        matches = [
            m
            for m in mounted_filesystems()
            if m["mount_point"] == target and m["filesystem"] in NETWORK_FILESYSTEMS
        ]
        if len(matches) != 1:
            raise NasUnavailable(f"No actual mounted NAS filesystem at {target}")
        observed = matches[0]
        return cls(
            MountBinding(**{k: observed[k] for k in ("mount_point", "source", "filesystem")})
        )

    def verify(self) -> dict:
        matches = [
            m
            for m in self.reader()
            if m["mount_point"] == self.binding.mount_point
            and m["source"] == self.binding.source
            and m["filesystem"] == self.binding.filesystem
            and m["filesystem"] in NETWORK_FILESYSTEMS
        ]
        if len(matches) != 1:
            raise NasUnavailable(
                "NAS missing, unmounted, or replaced; refusing mountpoint fallback"
            )
        observed = matches[0]
        if Path(self.binding.mount_point).stat().st_dev != observed["device"]:
            raise NasUnavailable("Mount table and filesystem device disagree")
        return observed

    @contextmanager
    def directory(self, relative: Path, create: bool = False):
        if relative.is_absolute() or any(p in {"..", "."} for p in relative.parts):
            raise ValueError("NAS paths must be relative and cannot escape the project namespace")
        identity = self.verify()
        fd = os.open(self.binding.mount_point, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if os.fstat(fd).st_dev != identity["device"]:
                raise NasUnavailable("NAS changed while opening its directory")
            for part in relative.parts:
                self.verify()
                if create:
                    try:
                        os.mkdir(part, dir_fd=fd)
                    except FileExistsError:
                        pass
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = next_fd
                if os.fstat(fd).st_dev != identity["device"]:
                    raise NasUnavailable("A NAS subdirectory crosses the bound filesystem")
            if self.verify()["mount_id"] != identity["mount_id"]:
                raise NasUnavailable("NAS remounted during this operation; retry safely")
            yield fd
        finally:
            os.close(fd)


class TieredStore:
    def __init__(
        self,
        guard: MountGuard,
        archive_root: Path,
        registry: Path,
        staging: Path,
        local_reserve: int = 10 * 1024**3,
        nas_reserve: int = 10 * 1024**3,
    ):
        self.guard = guard
        self.archive_root = archive_root.absolute()
        self.namespace = self.archive_root.relative_to(Path(guard.binding.mount_point))
        if not self.namespace.parts:
            raise ValueError("Use a dedicated project namespace, not the NAS mount root")
        self.registry, self.staging = registry, staging
        self.local_reserve, self.nas_reserve = local_reserve, nas_reserve
        self.require_local(registry)
        self.require_local(staging)

    def require_local(self, path: Path) -> None:
        resolved = path.resolve()
        network_roots = [Path(self.guard.binding.mount_point)]
        network_roots.extend(
            Path(m["mount_point"])
            for m in self.guard.reader()
            if m["filesystem"] in NETWORK_FILESYSTEMS
        )
        if any(resolved.is_relative_to(root) for root in network_roots):
            raise ValueError("Active checkpoints, registry, datasets and staging must stay local")

    def records(self) -> dict[str, ArchiveRecord]:
        raw = read_json(self.registry) if self.registry.exists() else {}
        return {key: ArchiveRecord.model_validate(value) for key, value in raw.items()}

    def capacity(self, additional_bytes: int, *, local: bool) -> None:
        if local:
            self.staging.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(self.staging).free
            reserve = self.local_reserve
        else:
            self.guard.verify()
            free = shutil.disk_usage(self.guard.binding.mount_point).free
            reserve = self.nas_reserve
        if free < additional_bytes + reserve:
            raise OSError("Storage admission failed: temporary writes plus free-space reserve")

    def _relative(self, archive_path: Path) -> Path:
        return self.namespace / archive_path.absolute().relative_to(self.archive_root)

    @contextmanager
    def _remote_stream(self, relative: Path):
        with self.guard.directory(relative.parent) as fd:
            handle = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
            with os.fdopen(handle, "rb") as stream:
                yield stream

    def verify_remote(self, record: ArchiveRecord) -> None:
        if record.mount != self.guard.binding or record.codec not in {"none", "gzip"}:
            raise ValueError("Archive record does not belong to this storage binding")
        relative = self._relative(Path(record.archive_path))
        with self._remote_stream(relative) as stream:
            if os.fstat(stream.fileno()).st_size != record.stored_bytes:
                raise ValueError("Truncated NAS object")
            stored = hashlib.file_digest(stream, "sha256").hexdigest()
        if stored != record.stored_sha256:
            raise ValueError("NAS object checksum mismatch")
        if record.codec == "gzip":
            h, count = hashlib.sha256(), 0
            with self._remote_stream(relative) as stream, gzip.GzipFile(fileobj=stream) as raw:
                while block := raw.read(BUFFER):
                    h.update(block)
                    count += len(block)
            if h.hexdigest() != record.sha256 or count != record.bytes:
                raise ValueError("Lossless archive reconstruction mismatch")
        elif record.sha256 != stored or record.bytes != record.stored_bytes:
            raise ValueError("Archive content does not match its source")
        self.guard.verify()

    def _register(self, record: ArchiveRecord) -> None:
        # Persist an independent NAS registry before removing any original SSD file.
        key = hashlib.sha256(record.original_path.encode()).hexdigest()
        relative = self.namespace / "registry" / f"{key}.json"
        content = (record.model_dump_json(indent=2) + "\n").encode()
        with self.guard.directory(relative.parent, create=True) as fd:
            temp = f".{relative.name}.partial"
            handle = os.open(
                temp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd
            )
            with os.fdopen(handle, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            self.guard.verify()
            os.replace(temp, relative.name, src_dir_fd=fd, dst_dir_fd=fd)
        with exclusive(self.registry.with_suffix(".lock")):
            records = self.records()
            records[record.original_path] = record
            atomic_json(self.registry, {k: v.model_dump() for k, v in records.items()})

    def archive(
        self,
        source: Path,
        *,
        expected_sha256: str | None = None,
        compress: bool = False,
        evict: bool = False,
        legacy_link: bool = False,
    ) -> ArchiveRecord:
        source = source.absolute()
        registered = self.records().get(str(source))
        if registered is not None:
            if expected_sha256 is not None and expected_sha256 != registered.sha256:
                raise ValueError("Requested checksum disagrees with registered immutable artifact")
            self.verify_remote(registered)
            if source.is_file() and not source.is_symlink() and digest(source) != registered.sha256:
                raise ValueError("Registered immutable source changed")
            if evict:
                self.evict(registered, legacy_link=legacy_link)
            return registered
        if source.is_symlink() or not source.is_file():
            raise ValueError("Archive only immutable regular files; refuse unknown symlinks")
        if compress and legacy_link:
            raise ValueError("Compressed archives require restoration, not a raw legacy symlink")
        initial = source.stat()
        sha = expected_sha256 or digest(source)
        codec = "gzip" if compress else "none"
        relative = self.namespace / "objects" / sha[:2] / (sha + (".gz" if compress else ""))
        journal = self.registry.parent / "pending" / f"{sha}-{codec}.json"
        pending = {
            "source": str(source),
            "sha256": sha,
            "bytes": initial.st_size,
            "archive_path": str(Path(self.guard.binding.mount_point) / relative),
            "codec": codec,
            "phase": "copying",
        }
        atomic_json(journal, pending)
        self.capacity(initial.st_size + initial.st_size // 100 + 4096, local=False)
        with self.guard.directory(relative.parent, create=True) as fd:
            temp = f".{relative.name}.partial"
            handle = os.open(
                temp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd
            )
            h, count = hashlib.sha256(), 0
            with source.open("rb") as original, os.fdopen(handle, "wb") as destination:
                writer = (
                    gzip.GzipFile(fileobj=destination, mode="wb", filename="", mtime=0)
                    if compress
                    else destination
                )
                try:
                    while block := original.read(BUFFER):
                        self.guard.verify()
                        h.update(block)
                        count += len(block)
                        writer.write(block)
                finally:
                    if compress:
                        writer.close()
                destination.flush()
                os.fsync(destination.fileno())
            if h.hexdigest() != sha or count != initial.st_size:
                raise ValueError("Source checksum changed during archival")
            handle = os.open(temp, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
            with os.fdopen(handle, "rb") as check:
                stored_size = os.fstat(check.fileno()).st_size
                stored_sha = hashlib.file_digest(check, "sha256").hexdigest()
            if not compress and stored_sha != sha:
                raise ValueError("Copied NAS object checksum mismatch; source retained")
            record = ArchiveRecord(
                original_path=str(source),
                archive_path=str(Path(self.guard.binding.mount_point) / relative),
                sha256=sha,
                stored_sha256=stored_sha,
                bytes=count,
                stored_bytes=stored_size,
                codec=codec,
                mount=self.guard.binding,
            )
            self.guard.verify()
            # Existing content-addressed objects must never be replaced by unchecked data.
            try:
                existing = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                os.replace(temp, relative.name, src_dir_fd=fd, dst_dir_fd=fd)
            else:
                with os.fdopen(existing, "rb") as check:
                    if hashlib.file_digest(check, "sha256").hexdigest() != stored_sha:
                        raise ValueError("Existing NAS object is corrupted; refusing overwrite")
                os.unlink(temp, dir_fd=fd)
        self.verify_remote(record)
        pending["phase"] = "verified"
        atomic_json(journal, pending)
        self._register(record)
        pending["phase"] = "registered"
        atomic_json(journal, pending)
        if evict:
            final = source.stat()
            if (initial.st_ino, initial.st_size, initial.st_mtime_ns) != (
                final.st_ino,
                final.st_size,
                final.st_mtime_ns,
            ):
                raise ValueError("Source changed after copy; refusing local eviction")
            self.evict(record, legacy_link=legacy_link)
        journal.unlink(missing_ok=True)
        return record

    def evict(self, record: ArchiveRecord, *, legacy_link: bool = False) -> None:
        self.verify_remote(record)
        if self.records().get(record.original_path) != record:
            raise ValueError("Artifact must be registered before local eviction")
        source = Path(record.original_path)
        if source.is_symlink():
            if os.readlink(source) != record.archive_path:
                raise ValueError("Refuse an unrelated symlink")
            return
        if not source.exists():
            return
        if source.stat().st_size != record.bytes or digest(source) != record.sha256:
            raise ValueError("Source changed; refusing local eviction")
        self.guard.verify()
        if legacy_link:
            if record.codec != "none":
                raise ValueError("Legacy symlinks require an uncompressed exact-byte archive")
            temporary = source.with_name(f".{source.name}.archive-link")
            temporary.unlink(missing_ok=True)
            temporary.symlink_to(record.archive_path)
            self.guard.verify()
            temporary.replace(source)
        else:
            source.unlink()

    @contextmanager
    def local(self, artifact: ArchiveRecord | Path):
        record = (
            artifact
            if isinstance(artifact, ArchiveRecord)
            else self.records().get(str(artifact.absolute()))
        )
        if record is None:
            path = Path(artifact).absolute()
            if path.is_symlink() or not path.is_file():
                raise ValueError("Unregistered or unresolved shared artifact")
            self.require_local(path)
            yield path
            return
        self.staging.mkdir(parents=True, exist_ok=True)
        target = self.staging / record.sha256
        lock = self.staging / f".{record.sha256}.lease"
        # Exclusive leases serialize identical artifact consumers and protect staging cleanup.
        with exclusive(lock):
            self.verify_remote(record)
            if (
                not target.exists()
                or target.stat().st_size != record.bytes
                or digest(target) != record.sha256
            ):
                self.capacity(record.bytes, local=True)
                temporary = target.with_name(f".{target.name}.partial")
                relative = self._relative(Path(record.archive_path))
                with self._remote_stream(relative) as stored, temporary.open("wb") as output:
                    if record.codec == "gzip":
                        with gzip.GzipFile(fileobj=stored) as raw:
                            shutil.copyfileobj(raw, output, BUFFER)
                    else:
                        shutil.copyfileobj(stored, output, BUFFER)
                    output.flush()
                    os.fsync(output.fileno())
                if temporary.stat().st_size != record.bytes or digest(temporary) != record.sha256:
                    raise ValueError("Staged artifact checksum mismatch")
                self.guard.verify()
                temporary.replace(target)
            try:
                yield target
            finally:
                # NAS loss leaves the local copy intact for recovery, never writes a fallback.
                try:
                    self.verify_remote(record)
                except (NasUnavailable, OSError, ValueError):
                    pass
                else:
                    target.unlink(missing_ok=True)

    def recover_registry(self) -> int:
        directory = self.namespace / "registry"
        recovered = {}
        with self.guard.directory(directory) as fd:
            for name in os.listdir(fd):
                if not name.endswith(".json"):
                    continue
                with os.fdopen(
                    os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "r"
                ) as stream:
                    record = ArchiveRecord.model_validate(json.load(stream))
                self.verify_remote(record)
                recovered[record.original_path] = record.model_dump()
        atomic_json(self.registry, recovered)
        return len(recovered)


def bind_store(mount_point: Path, project_root: Path, local_root: Path) -> TieredStore:
    guard = MountGuard.discover(mount_point)
    store = TieredStore(
        guard, project_root, local_root / "archive_registry.json", local_root / "staging"
    )
    with guard.directory(store.namespace, create=True) as fd:
        name = f".write-probe-{os.getpid()}"
        handle = os.open(
            name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd
        )
        with os.fdopen(handle, "wb") as stream:
            stream.write(b"stage2 verified mount write probe\n")
            stream.flush()
            os.fsync(stream.fileno())
        guard.verify()
        os.unlink(name, dir_fd=fd)
    atomic_json(
        local_root / "binding.json",
        {
            "mount": guard.binding.model_dump(),
            "archive_root": str(project_root.absolute()),
            "local_root": str(local_root.absolute()),
        },
    )
    return store


def load_store(binding_path: Path) -> TieredStore:
    value = read_json(binding_path)
    guard = MountGuard(MountBinding.model_validate(value["mount"]))
    root = Path(value["local_root"])
    return TieredStore(
        guard, Path(value["archive_root"]), root / "archive_registry.json", root / "staging"
    )
