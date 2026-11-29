import copy
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from effect_pretraining.stage2.archival import MountBinding, MountGuard, NasUnavailable, TieredStore
from effect_pretraining.stage2.checkpoints import (
    CheckpointMetadata,
    CheckpointRepository,
    parameter_digest,
    restore_payload,
    restore_resumable,
    restore_scientific,
    save_resumable,
    save_scientific,
)
from effect_pretraining.stage2.contracts import Stage2Config
from effect_pretraining.stage2.shared_assets import SharedAssets
from effect_pretraining.stage2.storage import digest, read_json
from effect_pretraining.stage2.storage_budget import (
    StorageAwareManager,
    StoragePolicy,
    projection,
    storage_dry_run,
)


@pytest.fixture
def tier(tmp_path):
    nas = tmp_path / "simulated-network"
    nas.mkdir()
    state = {"mounted": True}
    binding = MountBinding(mount_point=str(nas), source="//fixture/share", filesystem="cifs")

    def reader():
        return (
            [
                {
                    "mount_point": str(nas),
                    "source": binding.source,
                    "filesystem": "cifs",
                    "device": nas.stat().st_dev,
                    "mount_id": 50,
                }
            ]
            if state["mounted"]
            else []
        )

    store = TieredStore(
        MountGuard(binding, reader),
        nas / "project",
        tmp_path / "registry.json",
        tmp_path / "staging",
        local_reserve=0,
        nas_reserve=0,
    )
    return store, state


def model():
    with torch.random.fork_rng():
        torch.manual_seed(42)
        value = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    value[0].requires_grad_(False)
    return value


def optimizer(value):
    return torch.optim.AdamW(
        [p for p in value.parameters() if p.requires_grad],
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
    )


def metadata(update, total=3):
    return CheckpointMetadata(
        job_id="test-job",
        architecture="two-linear-layers",
        base_checkpoint={"revision": "fixture", "sha256": "fixture"},
        configuration={"warmup_fraction": 0.1},
        provenance={"test": "synthetic"},
        update=update,
        total_updates=total,
    )


def update(value, opt, scheduler=None):
    opt.zero_grad(set_to_none=True)
    inputs = torch.randn(4, 3) + np.random.random() + random.random()
    value(inputs).square().mean().backward()
    opt.step()
    if scheduler is not None:
        scheduler.step()


def test_exact_cpu_resume_restores_optimizer_scheduler_and_all_rng(tmp_path):
    value = model()
    opt = optimizer(value)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
    update(value, opt, schedule)
    record = save_resumable(tmp_path / "resume.pt", value, opt, metadata(1), schedule)
    update(value, opt, schedule)
    expected = parameter_digest(dict(value.named_parameters()))
    expected_opt = copy.deepcopy(opt.state_dict())
    expected_random = (torch.rand(2), np.random.rand(2), random.random())
    recovered = model()
    other = optimizer(recovered)
    other_schedule = torch.optim.lr_scheduler.StepLR(other, step_size=1, gamma=0.9)
    restore_resumable(Path(record["path"]), recovered, other, metadata(1), other_schedule)
    update(recovered, other, other_schedule)
    assert parameter_digest(dict(recovered.named_parameters())) == expected
    assert torch.equal(torch.rand(2), expected_random[0])
    assert np.array_equal(np.random.rand(2), expected_random[1])
    assert random.random() == expected_random[2]
    for key, state in expected_opt["state"].items():
        for name, value in state.items():
            assert torch.equal(other.state_dict()["state"][key][name], value)
    assert other_schedule.state_dict() == schedule.state_dict()


def test_weights_only_exact_precision_coverage_and_inference(tmp_path):
    value = model().double()
    opt = optimizer(value)
    inputs = torch.randn(3, 3, dtype=torch.float64)
    value(inputs).square().mean().backward()
    opt.step()
    record = save_scientific(tmp_path / "weights.pt", value, metadata(2))
    recovered = model().double()
    restore_scientific(Path(record["path"]), recovered, metadata(2))
    assert parameter_digest(dict(value.named_parameters())) == parameter_digest(
        dict(recovered.named_parameters())
    )
    assert torch.equal(value(inputs), recovered(inputs))
    wrong = model()
    with pytest.raises(ValueError, match="precision|Frozen"):
        restore_scientific(Path(record["path"]), wrong)


def test_archive_verify_register_evict_and_stage(tier, tmp_path):
    store, _ = tier
    original = tmp_path / "evidence.bin"
    original.write_bytes(b"unaltered bytes" * 100)
    sha = digest(original)
    record = store.archive(original, expected_sha256=sha, evict=True, legacy_link=True)
    assert original.is_symlink() and digest(original) == sha
    assert read_json(store.registry)[str(original)]["sha256"] == sha
    assert store.archive(original, expected_sha256=sha) == record
    with store.local(record) as local:
        assert not local.is_symlink() and digest(local) == sha
    assert not local.exists()
    with pytest.raises(ValueError, match="disagrees"):
        store.archive(original, expected_sha256="0" * 64)


def test_interrupted_registration_keeps_source_and_recovers(tier, tmp_path, monkeypatch):
    store, _ = tier
    source = tmp_path / "checkpoint.pt"
    source.write_bytes(os.urandom(4096))
    register = store._register

    def interrupt(_):
        raise OSError("simulated interrupted registry write")

    monkeypatch.setattr(store, "_register", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        store.archive(source, evict=True)
    assert source.is_file() and not source.is_symlink()
    assert list((store.registry.parent / "pending").glob("*.json"))
    monkeypatch.setattr(store, "_register", register)
    record = store.archive(source, evict=True)
    assert not source.exists()
    store.verify_remote(record)
    assert not list((store.registry.parent / "pending").glob("*.json"))


def test_unmounted_nas_never_writes_mountpoint_fallback(tier, tmp_path):
    store, state = tier
    source = tmp_path / "important.pt"
    source.write_bytes(b"keep me")
    state["mounted"] = False
    with pytest.raises(NasUnavailable, match="unmounted"):
        store.archive(source, evict=True)
    assert source.read_bytes() == b"keep me"
    assert not store.archive_root.exists()


def test_corrupt_nas_object_prevents_eviction_and_staging(tier, tmp_path):
    store, _ = tier
    source = tmp_path / "important.pt"
    source.write_bytes(b"original scientific bytes")
    record = store.archive(source)
    Path(record.archive_path).write_bytes(b"corruption")
    with pytest.raises(ValueError, match="Truncated|checksum"):
        store.evict(record)
    assert source.read_bytes() == b"original scientific bytes"
    with pytest.raises(ValueError):
        with store.local(record):
            raise AssertionError("must not expose a corrupt checkpoint")


def test_lossless_logs_and_nas_registry_recovery(tier, tmp_path):
    store, _ = tier
    source = tmp_path / "loss.jsonl"
    content = b'{"loss":0.0123456789}\n' * 500
    source.write_bytes(content)
    record = store.archive(source, compress=True, evict=True)
    assert record.stored_bytes < record.bytes
    with store.local(record) as local:
        assert local.read_bytes() == content
    store.registry.unlink()
    assert store.recover_registry() == 1
    assert store.records()[str(source)] == record


def test_scientific_retention_and_deduplicated_final_resume(tier, tmp_path):
    store, _ = tier
    repository = CheckpointRepository(tmp_path / "job", store, (1, 2, 3))
    value = model()
    opt = optimizer(value)
    for step in range(1, 4):
        update(value, opt)
        catalog = repository.save(value, opt, metadata(step))
        assert len(catalog["resumable"]) <= 2
    assert len(list(repository.directory.glob("resume-*.pt"))) == 2
    assert set(catalog["scientific"]) == {"1", "2", "3"}
    expected = parameter_digest(dict(value.named_parameters()))
    final = repository.archive_completed()
    assert final["completed"] and not list(repository.directory.glob("resume-*.pt"))
    with repository.final_payload() as payload:
        assert "weights_reference" in payload
        other = model()
        other_opt = optimizer(other)
        restore_payload(payload, other, other_opt, metadata(3))
        assert parameter_digest(dict(other.named_parameters())) == expected
    assert repository.archive_completed() == final


def test_nas_outage_retains_latest_local_recovery(tier, tmp_path):
    store, state = tier
    repo = CheckpointRepository(tmp_path / "job", store, (1, 2, 3))
    value = model()
    opt = optimizer(value)
    update(value, opt)
    state["mounted"] = False
    with pytest.raises(NasUnavailable):
        repo.save(value, opt, metadata(1))
    assert len(repo.catalog()["resumable"]) == 1
    assert Path(repo.catalog()["resumable"][0]["path"]).exists()
    state["mounted"] = True
    assert repo.save(value, opt, metadata(1))["scientific"]["1"]["archive"]


def test_peak_accounting_and_storage_admission(tier, tmp_path):
    policy = StoragePolicy(
        minimum_free_local_bytes=0,
        minimum_free_nas_bytes=0,
        additional_working_limit_bytes=128 * 1024**2,
    )
    store, _ = tier
    manager = StorageAwareManager(tmp_path / "campaign", store, policy)
    with manager.admit("num-P-s11001", additional_local_bytes=1024, additional_nas_bytes=1024):
        pass
    with pytest.raises(OSError, match="envelope"):
        with manager.admit(
            "too-large", additional_local_bytes=256 * 1024**2, additional_nas_bytes=1024
        ):
            raise AssertionError("inadmissible job was launched")
    estimate = projection(
        400_000_000, 400_100_000, Stage2Config(), StoragePolicy(), rollout_state_width=500
    )
    parts = estimate["peak_additional_local_components"]
    assert estimate["peak_additional_local_bytes"] == sum(parts.values())
    assert parts["next_atomic_recovery_write"] == 3 * 400_100_000
    assert estimate["scientific_checkpoint_count"] == 174
    assert estimate["completed_resumable_bundle_count"] == 78
    assert (
        estimate["after_cumulative_checkpoint_bytes"]
        < estimate["before_full_state_checkpoint_bytes"]
    )
    plan = storage_dry_run(Stage2Config())
    assert (plan["numerical_fits"], plan["downstream_fits"], plan["evaluation_jobs"]) == (
        18,
        60,
        120,
    )
    assert not plan["production_launched"]


def test_shared_assets_use_single_immutable_local_copy(tier, tmp_path):
    store, _ = tier
    source = tmp_path / "base.safetensors"
    source.write_bytes(b"frozen shared base")
    assets = SharedAssets(tmp_path / "shared.json", store)
    assets.register({"base-model": source, "same-reference": source})
    with assets.resolve("base-model") as first, assets.resolve("same-reference") as second:
        assert first == second == source
        assert not store.registry.exists()
    source.write_bytes(b"modified")
    with pytest.raises(ValueError, match="truncated|Corrupted"):
        with assets.resolve("base-model"):
            raise AssertionError("must reject modified shared assets")


def test_nas_loss_during_copy_retains_source(tier, tmp_path, monkeypatch):
    store, state = tier
    source = tmp_path / "source"
    source.write_bytes(b"original")
    verify = store.guard.verify
    calls = 0

    def unavailable_mid_copy():
        nonlocal calls
        calls += 1
        if calls > 4:
            state["mounted"] = False
        return verify()

    monkeypatch.setattr(store.guard, "verify", unavailable_mid_copy)
    with pytest.raises(NasUnavailable):
        store.archive(source, evict=True)
    assert source.read_bytes() == b"original"


def test_archive_milestone_keeps_analysis_rows_and_restores_raw_evidence(tier, tmp_path):
    store, _ = tier
    policy = StoragePolicy(minimum_free_local_bytes=0, minimum_free_nas_bytes=0)
    manager = StorageAwareManager(tmp_path / "campaign", store, policy)
    directory = manager.root / "evaluation-1"
    directory.mkdir(parents=True)
    (directory / "outcome.json").write_text('{"status":"valid","success":false}\n')
    (directory / "trace.npz").write_bytes(b"prescribed simulation trace")
    with pytest.raises(ValueError, match="consumers"):
        manager.archive_milestone(directory, completed=True)
    records = manager.archive_milestone(directory, completed=True, consumers_complete=True)
    assert (directory / "outcome.json").is_file()
    assert not (directory / "trace.npz").exists()
    assert manager.archive_milestone(directory, completed=True, consumers_complete=True) == records
    with manager.staged_milestone(directory / "archived-milestone.json") as restored:
        assert (restored / "trace.npz").read_bytes() == b"prescribed simulation trace"
    assert not restored.exists()


def test_complete_campaign_storage_dag_preserves_all_scientific_points(tier, tmp_path):
    from effect_pretraining.stage2.planning import campaign_jobs

    store, _ = tier
    policy = StoragePolicy(minimum_free_local_bytes=0, minimum_free_nas_bytes=0)
    manager = StorageAwareManager(tmp_path / "campaign", store, policy)
    seen = set()
    scientific_count = 0
    completed_jobs = 0
    for job in campaign_jobs(Stage2Config()):
        assert set(job.dependencies) <= seen
        seen.add(job.job_id)
        if job.kind not in {"numerical", "task"}:
            continue
        points = (1000, 2500, 5000) if job.kind == "numerical" else (5000, 10000)
        value = model()
        opt = optimizer(value)
        with manager.admit(
            job.job_id, additional_local_bytes=1024**2, additional_nas_bytes=1024**2
        ) as directory:
            repository = CheckpointRepository(directory, store, points)
            for point in points:
                meta = metadata(point, points[-1]).model_copy(update={"job_id": job.job_id})
                repository.save(value, opt, meta)
            result = manager.complete(repository)
            assert result["completed"]
            scientific_count += len(result["scientific"])
            assert not list(directory.glob("*.pt"))
        completed_jobs += 1
    assert (completed_jobs, scientific_count) == (78, 174)


def test_publication_interruption_after_eviction_recovers_from_registry(
    tier, tmp_path, monkeypatch
):
    import effect_pretraining.stage2.checkpoints as checkpoints

    store, _ = tier
    repo = CheckpointRepository(tmp_path / "job", store, (1, 2, 3))
    value = model()
    opt = optimizer(value)
    update(value, opt)
    atomic = checkpoints.atomic_json

    def interrupted_catalog(path, content):
        if path == repo.catalog_path and "archive" in content["scientific"].get("1", {}):
            raise OSError("interrupted after verified source eviction")
        atomic(path, content)

    monkeypatch.setattr(checkpoints, "atomic_json", interrupted_catalog)
    with pytest.raises(OSError, match="eviction"):
        repo.save(value, opt, metadata(1))
    assert not (repo.directory / "weights-u000001.pt").exists()
    monkeypatch.setattr(checkpoints, "atomic_json", atomic)
    assert repo.save(value, opt, metadata(1))["scientific"]["1"]["archive"]


def test_completed_cleanup_interruption_is_drained_before_next_job(tier, tmp_path, monkeypatch):
    store, _ = tier
    manager = StorageAwareManager(
        tmp_path / "campaign",
        store,
        StoragePolicy(minimum_free_local_bytes=0, minimum_free_nas_bytes=0),
    )
    repo = CheckpointRepository(manager.root / "jobs" / "test-job", store, (1,))
    value = model()
    opt = optimizer(value)
    repo.save(value, opt, metadata(1, 1))
    unlink = Path.unlink

    def interrupted_cleanup(path, *args, **kwargs):
        if path.name.startswith("resume-u"):
            raise OSError("interrupted rolling cleanup")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", interrupted_cleanup)
    with pytest.raises(OSError, match="rolling cleanup"):
        manager.complete(repo)
    assert repo.catalog()["completed"] and repo.catalog()["resumable"]
    monkeypatch.setattr(Path, "unlink", unlink)
    manager.flush_pending()
    assert not repo.catalog()["resumable"]


def test_free_space_reserve_accounts_for_temporary_writes(tier, monkeypatch):
    import shutil

    store, _ = tier
    usage = shutil.disk_usage(store.registry.parent)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: type(usage)(1000, 999, 1))
    with pytest.raises(OSError, match="temporary writes"):
        store.capacity(2, local=True)
    with pytest.raises(OSError, match="temporary writes"):
        store.capacity(2, local=False)


def test_active_work_and_shared_assets_cannot_be_placed_on_nas(tier, tmp_path):
    store, _ = tier
    with pytest.raises(ValueError, match="stay local"):
        StorageAwareManager(store.archive_root / "active", store, StoragePolicy())
    with pytest.raises(ValueError, match="stay local"):
        CheckpointRepository(store.archive_root / "checkpoints", store, (1,))
    asset = Path(store.guard.binding.mount_point) / "base.bin"
    asset.write_bytes(b"base model")
    with pytest.raises(ValueError, match="stay local"):
        SharedAssets(tmp_path / "assets.json", store).register({"base": asset})


def test_archived_inactive_shared_asset_stages_locally_without_duplicate_dataset(tier, tmp_path):
    store, _ = tier
    source = tmp_path / "inactive-dataset.bin"
    source.write_bytes(b"same immutable data")
    assets = SharedAssets(tmp_path / "assets.json", store)
    assets.register({"dataset": source})
    store.archive(source, evict=True)
    with assets.resolve("dataset") as local:
        assert local.is_relative_to(store.staging)
        assert local.read_bytes() == b"same immutable data"
    assert not local.exists() and not source.exists()


def test_interrupted_superseded_slot_cleanup_retries_without_accumulation(
    tier, tmp_path, monkeypatch
):
    store, _ = tier
    repo = CheckpointRepository(tmp_path / "job", store, (1, 2, 3))
    value = model()
    opt = optimizer(value)
    for step in (1, 2):
        repo.save(value, opt, metadata(step))
    unlink = Path.unlink

    def interrupted_cleanup(path, *args, **kwargs):
        if path.name == "resume-u000001.pt":
            raise OSError("interrupted superseded slot eviction")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", interrupted_cleanup)
    with pytest.raises(OSError, match="superseded slot"):
        repo.save(value, opt, metadata(3))
    assert len(list(repo.directory.glob("resume-*.pt"))) == 3
    monkeypatch.setattr(Path, "unlink", unlink)
    repo.save(value, opt, metadata(3))
    assert len(list(repo.directory.glob("resume-*.pt"))) == 2
    assert set(repo.catalog()["scientific"]) == {"1", "2", "3"}
