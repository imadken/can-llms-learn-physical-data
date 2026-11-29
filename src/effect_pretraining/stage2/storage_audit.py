"""Measured storage inventory and an explicit project-only historical migration allowlist."""

import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

from effect_pretraining.stage2.archival import TieredStore, mounted_filesystems
from effect_pretraining.stage2.storage import atomic_json, read_json


def tree_usage(root: Path) -> dict:
    logical = allocated = files = links = 0
    errors = []
    if not root.exists():
        return {"path": str(root), "exists": False}
    for directory, _, names in os.walk(
        root, followlinks=False, onerror=lambda e: errors.append(str(e))
    ):
        for name in names:
            path = Path(directory) / name
            try:
                if path.is_symlink():
                    links += 1
                    continue
                value = path.stat()
                logical += value.st_size
                allocated += value.st_blocks * 512
                files += 1
            except OSError as error:
                errors.append(str(error))
    return {
        "path": str(root.absolute()),
        "exists": True,
        "files": files,
        "symlinks": links,
        "logical_bytes": logical,
        "allocated_bytes": allocated,
        "access_errors": errors,
    }


def in_use(paths: list[Path]) -> list[dict]:
    requested = {str(p.absolute()) for p in paths}
    matches = []
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            for fd in (process / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                    if target in requested:
                        matches.append({"pid": int(process.name), "path": target, "kind": "fd"})
                except (OSError, PermissionError):
                    pass
            for line in (process / "maps").read_text().splitlines():
                fields = line.split(None, 5)
                if len(fields) == 6 and fields[5] in requested:
                    matches.append({"pid": int(process.name), "path": fields[5], "kind": "mmap"})
        except (OSError, PermissionError):
            continue
    return matches


def migration_candidates(root: Path) -> list[dict]:
    source = root / "artifacts/stage1-v2-20261121"
    if (source / "active_accelerator_job.json").exists():
        raise RuntimeError("Stage 1 is reserved by an active process; refuse migration")
    if read_json(root / "audit/campaign_status.json")["status"] != "complete_bounded_program":
        raise RuntimeError("Stage 1 has not completed")
    expected = {row["path"]: row for row in read_json(root / "bundles/retained_artifacts.json")}
    candidates = []
    for path in sorted((source / "checkpoints").glob("*.pt")):
        key = str(path.absolute())
        if key not in expected:
            raise ValueError("Unrecognized historical checkpoint; do not infer permission")
        if not path.is_symlink() and path.stat().st_uid != os.getuid():
            raise ValueError("Historical file ownership is unclear")
        candidates.append(
            {
                "path": key,
                "bytes": expected[key]["size_bytes"],
                "sha256": expected[key]["sha256"],
                "category": "completed-stage1-checkpoint",
            }
        )
    archive = root / "bundles/rss_stage1_review_20261121.tar.gz"
    if archive.exists():
        checksum = archive.with_suffix(archive.suffix + ".sha256").read_text().split()[0]
        candidates.append(
            {
                "path": str(archive.absolute()),
                "bytes": archive.stat().st_size,
                "sha256": checksum,
                "category": "completed-review-bundle",
            }
        )
    busy = in_use([Path(item["path"]) for item in candidates])
    if busy:
        raise RuntimeError(f"Historical artifacts are in use; preserve them: {busy}")
    return candidates


def migrate_history(root: Path, store: TieredStore, output: Path) -> dict:
    candidates = migration_candidates(root)
    result = (
        read_json(output)
        if output.exists()
        else {
            "status": "in_progress",
            "files": [],
            "recovered_allocated_bytes": 0,
            "scope": "only this project's completed Stage 1 checkpoints and review bundle",
            "external_project_files_migrated": 0,
        }
    )
    completed = {item["original_path"] for item in result["files"]}
    for index, item in enumerate(candidates):
        source = Path(item["path"])
        if in_use([source]):
            raise RuntimeError(f"Artifact became active: {source}")
        allocated = source.lstat().st_blocks * 512 if not source.is_symlink() else 0
        before = time.monotonic()
        record = store.archive(source, expected_sha256=item["sha256"], evict=True, legacy_link=True)
        if item["path"] not in completed:
            result["files"].append(
                record.model_dump()
                | {
                    "seconds": time.monotonic() - before,
                    "recovered_allocated_bytes": allocated,
                    "original_path_compatibility": (
                        "exact-byte NAS symlink; registry-backed SSD restoration"
                    ),
                }
            )
            result["recovered_allocated_bytes"] += allocated
            completed.add(item["path"])
        atomic_json(output, result)
        print(
            f"Verified archive {index + 1}/{len(candidates)}: {source.name}; "
            f"recovered={allocated} bytes",
            flush=True,
        )
    result["status"] = "complete"
    result["files_migrated"] = len(result["files"])
    atomic_json(output, result)
    return result


def audit_storage(root: Path, output: Path) -> dict:
    source = root / "artifacts/stage1-v2-20261121"
    paths = read_json(root / "resolved_environment.json")["runtime_paths"]
    local = shutil.disk_usage(root)
    networks = []
    for mount in mounted_filesystems():
        if mount["filesystem"] not in {"cifs", "nfs", "nfs4", "fuse.sshfs"}:
            continue
        usage = shutil.disk_usage(mount["mount_point"])
        networks.append(
            mount
            | {
                "total_bytes": usage.total,
                "free_bytes": usage.free,
                "process_write_access": os.access(mount["mount_point"], os.W_OK),
            }
        )
    categories = [tree_usage(path) for path in sorted(source.iterdir()) if path.is_dir()]
    assets = {
        name: {"path": str(Path(paths[name]).absolute()), "usage": tree_usage(Path(paths[name]))}
        for name in ("checkpoint", "vlm_assets", "lerobot_source", "osmesa_library_dir")
    }
    coarse = {}
    for name in (
        "stage2-repo-usage.tsv",
        "stage2-prior-usage.tsv",
        "stage2-cache-usage.tsv",
        "stage2-hf-usage.tsv",
    ):
        path = root / ".runtime" / name
        if path.exists():
            values = []
            for line in path.read_text().splitlines():
                size, entry = line.split("\t", 1)
                values.append({"allocated_bytes": int(size), "path": entry})
            coarse[name] = sorted(values, key=lambda r: r["allocated_bytes"], reverse=True)
    result = {
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "process_identity": {"uid": os.getuid(), "gid": os.getgid(), "groups": os.getgroups()},
        "local": {"total_bytes": local.total, "used_bytes": local.used, "free_bytes": local.free},
        "nas_mounts": networks,
        "stage1_categories": categories,
        "active_shared_assets": assets,
        "coarse_existing_usage": coarse,
        "scope_note": "Category sizes are not additive with parent-directory totals. "
        "Symlinks are counted separately; no NAS tree is scanned recursively.",
        "model_cache_environment": {
            key: os.environ.get(key)
            for key in ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME")
        },
        "production_launched": False,
    }
    atomic_json(output, result)
    return result
