"""Separate Stage 2 inputs, pinned-source verification and immutable protocol lock."""

import importlib.metadata
import shutil
import subprocess
from pathlib import Path

from effect_pretraining.integrity import verify_release
from effect_pretraining.stage2.contracts import REFERENCE, Stage2Config
from effect_pretraining.stage2.data import demonstration_manifest, episode_schedule, reset_manifest
from effect_pretraining.stage2.diagnostics import diagnostic_plan
from effect_pretraining.stage2.planning import campaign_jobs, workload
from effect_pretraining.stage2.storage import (
    atomic_json,
    digest,
    file_record,
    read_json,
    verify_record,
)


def validate_environment(root):
    verified = verify_release(root)
    resolved = read_json(root / "resolved_environment.json")
    paths = resolved["runtime_paths"]
    for item in resolved["source_hashes"]:
        if digest(Path(item["path"])) != item["sha256"]:
            raise ValueError("Pinned native source file changed")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=paths["libero_source"], text=True
    ).strip()
    if revision != resolved["libero"]["revision"]:
        raise ValueError("Pinned official LIBERO revision changed")
    if subprocess.check_output(
        ["git", "diff", "HEAD", "--"], cwd=paths["libero_source"], text=True
    ):
        raise ValueError("Official simulator source was modified")
    if (
        digest(Path(paths["checkpoint"]) / "model.safetensors")
        != resolved["model"]["weight_sha256"]
    ):
        raise ValueError("Common pretrained checkpoint changed")
    versions = {}
    for package, expected in resolved["dependencies"].items():
        if package in ("python", "lerobot"):
            continue
        observed = importlib.metadata.version(package)
        if observed != expected:
            raise ValueError(f"Pinned dependency changed: {package}: {observed} != {expected}")
        versions[package] = observed
    return {
        "protected_science": verified,
        "dependencies": versions,
        "libero_revision": revision,
        "reference_commit": REFERENCE,
        "stage1_cutoff_applies": False,
    }


def prepare_inputs(root, artifacts, config):
    artifacts.mkdir(parents=True, exist_ok=True)
    manifest = artifacts / "inputs/manifest.json"
    if manifest.exists():
        result = read_json(manifest)
        for item in result["files"]:
            verify_record(item)
            mirror = root / "audit/stage2/frozen_inputs" / Path(item["path"]).name
            mirror.parent.mkdir(parents=True, exist_ok=True)
            if mirror.exists() and digest(mirror) != item["sha256"]:
                raise ValueError("Committed frozen input mirror differs")
            if not mirror.exists():
                shutil.copyfile(item["path"], mirror)
        return result
    demos = demonstration_manifest(root, config)
    values = {
        "episodes": episode_schedule(config),
        "demonstrations": demos,
        "resets": reset_manifest(config, demos),
        "jobs": [job.model_dump() for job in campaign_jobs(config)],
        "diagnostics": diagnostic_plan(config),
    }
    for name, value in values.items():
        atomic_json(artifacts / "inputs" / f"{name}.json", value)
    result = {
        "files": [file_record(artifacts / "inputs" / f"{name}.json") for name in values],
        "workload": workload(config),
    }
    atomic_json(manifest, result)
    prepare_inputs(root, artifacts, config)
    return result


def lock_paths(root, artifacts):
    paths = [
        root / name
        for name in (
            "configs/stage2_locked.json",
            "configs/stage2_storage.json",
            "configs/stage2_run_manifest.json",
            "research/STAGE2_PROTOCOL.md",
            "research/STAGE2_ANALYSIS_PLAN.md",
            "resolved_environment.json",
            "paper/rss2027_stage1/main.tex",
            "audit/stage2/contact_preflight_attempt1.json",
            "audit/stage2/hardware_profile.json",
            "audit/stage2/camera_equivalence.json",
            "audit/stage2/optimized_rollout_validation.json",
            "audit/stage2/rollout_io_profile.json",
        )
    ]
    paths += list((root / "src/effect_pretraining").rglob("*.py"))
    paths += [root / "scripts/stage2.py"]
    paths += list((artifacts / "inputs").glob("*.json"))
    paths += list((root / "audit/stage2/frozen_inputs").glob("*.json"))
    return sorted(set(paths))


def freeze_protocol(root, artifacts):
    config = Stage2Config.model_validate(read_json(root / "configs/stage2_locked.json"))
    prepare_inputs(root, artifacts, config)
    profile = read_json(root / "audit/stage2/hardware_profile.json")
    if profile["status"] != "passed":
        raise ValueError("Bounded native hardware validation must pass before protocol freeze")
    for name in (
        "rollout_io_profile.json",
        "camera_equivalence.json",
        "optimized_rollout_validation.json",
    ):
        if read_json(root / "audit/stage2" / name)["status"] != "passed":
            raise ValueError("Native rollout/camera validation must pass before protocol freeze")
    import robosuite.utils.observables

    external = read_json(root / "resolved_environment.json")["source_hashes"]
    external = external + [file_record(Path(robosuite.utils.observables.__file__))]
    lock = {
        "version": "stage2-v1",
        "reference_commit": REFERENCE,
        "files": [file_record(path) for path in lock_paths(root, artifacts)],
        "shared_assets": read_json(root / "audit/stage2/shared_assets.json"),
        "external_sources": external,
        "compute_allocation": (
            "First P seed actual 5000-update seconds / locked measured "
            "task-update seconds per budget; freeze before task evaluation"
        ),
        "production_authorized": False,
    }
    atomic_json(root / "STAGE2_RESEARCH_LOCK.json", lock)
    return lock


def verify_protocol(root, artifacts, *, assets=True):
    lock = read_json(root / "STAGE2_RESEARCH_LOCK.json")
    if lock["reference_commit"] != REFERENCE:
        raise ValueError("Stage 2 reference changed")
    expected = {str(path.resolve()) for path in lock_paths(root, artifacts)}
    if {item["path"] for item in lock["files"]} != expected:
        raise ValueError("Protocol/source/input coverage changed; review and refreeze required")
    for item in lock["files"]:
        verify_record(item)
    for item in lock.get("external_sources", []):
        if digest(Path(item["path"])) != item["sha256"]:
            raise ValueError("Pinned native source changed after freeze")
    if assets:
        for item in lock["shared_assets"].values():
            verify_record(item)
    verify_release(root)
    return digest(root / "STAGE2_RESEARCH_LOCK.json")
