import contextlib
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from scipy.stats import ttest_1samp
from test_stage2_storage import metadata, model, optimizer
from test_stage2_storage import tier as tier

from effect_pretraining.stage2.acquisition import acquisition_rule
from effect_pretraining.stage2.analysis import analyze, paired_interval, write_results
from effect_pretraining.stage2.checkpoints import CheckpointRepository
from effect_pretraining.stage2.collection import store_interface
from effect_pretraining.stage2.contracts import REFERENCE, Job, Stage2Config
from effect_pretraining.stage2.controller import Controller, launch
from effect_pretraining.stage2.data import episode_schedule
from effect_pretraining.stage2.diagnostics import (
    calibrated_effect,
    diagnostic_plan,
    fit_calibration,
)
from effect_pretraining.stage2.evaluation import episode_noise, run_episode
from effect_pretraining.stage2.planning import campaign_jobs, compute_allocation, learning_rate
from effect_pretraining.stage2.protocol import lock_paths, verify_protocol
from effect_pretraining.stage2.storage import (
    ResourceMonitor,
    StopRequested,
    atomic_json,
    file_record,
    read_json,
)
from effect_pretraining.stage2.storage_budget import StorageAwareManager, StoragePolicy
from effect_pretraining.stage2.trainers import run_updates


class Monitor:
    def check(self):
        pass

    def flush(self):
        pass

    def accelerator(self):
        return contextlib.nullcontext()


def test_fixed_design_and_complete_stratified_schedule():
    config = Stage2Config()
    schedule = episode_schedule(config)
    assert len(schedule) == 500 and sum(row["retained_steps"] for row in schedule) == 100000
    for split, count in (("train", 400), ("development", 50), ("evaluation", 50)):
        selected = [row for row in schedule if row["split"] == split]
        assert len(selected) == count
        assert sum(row["intended_reset"] == "contact_attempt" for row in selected) == count // 2
    with pytest.raises(ValueError):
        Stage2Config(seeds=(1, 2, 3, 4, 5, 6))
    assert not diagnostic_plan(config)["production_training_authorized"]


def test_compute_allocation_and_same_trajectory_schedule():
    value = compute_allocation(100.5, 1)
    assert value["extra_updates"] == 101 and value["total_updates"] == 10101
    assert abs(value["predicted_matching_discrepancy_seconds"]) <= 0.5
    assert learning_rate(5000, 10000) != learning_rate(5000, 5000)
    assert learning_rate(10000, 10000) == pytest.approx(2.5e-6)
    for bad in (0, float("inf"), -1):
        with pytest.raises(ValueError):
            compute_allocation(bad, 1)


def test_interface_survives_json_roundtrip_and_rejects_changed_physics(tmp_path):
    from effect_pretraining.coordinates import ControllerMap, NumericalCoordinates

    value = {
        "controller_map": ControllerMap(
            input_min=(-1,) * 6,
            input_max=(1,) * 6,
            output_min=(-0.05,) * 6,
            output_max=(0.05,) * 6,
            position_limits=None,
        ).model_dump(),
        "coordinates": NumericalCoordinates(
            gripper_absolute_limits=(0.04, 0.04), action_min=(-1,) * 7, action_max=(1,) * 7
        ).model_dump(),
        "control_frequency_hz": 20.0,
        "physics_timestep_seconds": 0.002,
    }
    path = tmp_path / "interface.json"
    store_interface(path, value)
    store_interface(path, value)
    store_interface(path, read_json(path))
    changed = copy.deepcopy(value)
    changed["control_frequency_hz"] = 10
    with pytest.raises(ValueError, match="changed"):
        store_interface(path, changed)


def synthetic_rows():
    rows = []
    for regime in ("P", "K", "D", "S", "E"):
        for seed_index, seed in enumerate(Stage2Config().seeds):
            for budget in (10, 40):
                for checkpoint in ("early", "final"):
                    for task in range(10):
                        for entry in range(20, 50):
                            threshold = {"P": 8, "K": 12, "D": 15, "S": 10, "E": 14}[
                                regime
                            ] + seed_index % 3
                            rows.append(
                                {
                                    "regime": regime,
                                    "seed": seed,
                                    "budget": budget,
                                    "checkpoint": checkpoint,
                                    "task_id": task,
                                    "reset_index": entry,
                                    "status": "valid",
                                    "success": entry - 20 < threshold,
                                    "actions": 5,
                                    "policy_sha256": f"{regime}-{seed}-{budget}-{checkpoint}",
                                    "evaluation_bank_sha256": "one-frozen-bank",
                                }
                            )
    return rows


def test_six_seed_intervals_match_independent_scipy_calculation():
    differences = np.array([0.02, -0.01, 0.05, 0.03, 0.01, 0.07])
    observed = paired_interval(differences)
    independent = ttest_1samp(differences, 0).confidence_interval(confidence_level=0.975)
    assert observed["lower"] == pytest.approx(independent.low)
    assert observed["upper"] == pytest.approx(independent.high)
    assert observed["interpretation"] == "unresolved"
    assert paired_interval(np.ones(6) * 0.1)["interpretation"] == "positive"
    assert paired_interval(np.ones(6) * -0.1)["interpretation"] == "negative"
    assert paired_interval(np.zeros(6))["interpretation"] == "nonpositive"


def test_full_analysis_rejects_incomplete_duplicate_fault_and_mismatched_matrix(tmp_path):
    rows = synthetic_rows()
    result = write_results(rows, Stage2Config(), tmp_path)
    assert result["records"] == 36000
    assert result["primary"]["C1"]["mean"] == pytest.approx(4 / 30)
    assert result["primary"]["C2"]["mean"] == pytest.approx(3 / 30)
    assert result["uncertainty_unit"] == "paired training seed; n=6"
    assert (tmp_path / "primary.pdf").is_file()
    for corrupt in (
        rows[:-1],
        rows + [rows[0]],
        [rows[0] | {"status": "technical_fault", "success": None}] + rows[1:],
        [rows[0] | {"evaluation_bank_sha256": "different-bank"}] + rows[1:],
    ):
        with pytest.raises(ValueError):
            analyze(corrupt, Stage2Config())


def test_acquisition_requires_both_continuous_error_channels_over_P_and_masking():
    rows = []
    for regime, domain in (("K", "nominal"), ("D", "measured")):
        for seed in Stage2Config().seeds:
            for mode in ("matched", "masked", "P", "mismatched"):
                for target in range(20):
                    rows.append(
                        {
                            "regime": regime,
                            "domain": domain,
                            "seed": seed,
                            "mode": mode,
                            "snapshot": target // 2,
                            "target": target % 2,
                            "joint_attained": mode == "matched",
                            "translation_error_mm": 1 if mode == "matched" else 20,
                            "rotation_error_degrees": 1 if mode == "matched" else 10,
                        }
                    )
    assert acquisition_rule(rows, Stage2Config().seeds, expected_targets=20)["K"][
        "established_all_six"
    ]
    for row in rows:
        if row["regime"] == "K" and row["mode"] == "masked":
            row["rotation_error_degrees"] = 0.5
    assert not acquisition_rule(rows, Stage2Config().seeds, expected_targets=20)["K"][
        "established_all_six"
    ]


def test_so3_calibration_composes_rotation_and_uses_only_training_episodes():
    rng = np.random.default_rng(44)
    states, actions = rng.normal(size=(200, 8)), rng.normal(size=(200, 16, 7))
    nominal = np.tile([0.01, 0.02, 0.03, np.pi / 2, 0, 0], (200, 1))
    measured = nominal.copy()
    measured[:, :3] += [0.001, -0.002, 0.003]
    measured[:, 3:] = (
        Rotation.from_rotvec(nominal[:, 3:])
        * Rotation.from_rotvec(np.tile([0, 0.2, 0.1], (200, 1)))
    ).as_rotvec()
    fitted = fit_calibration(states, actions, nominal, measured, np.repeat(np.arange(20), 10))
    predicted = calibrated_effect(fitted, states, actions, nominal)
    assert np.allclose(predicted, measured, atol=1e-10)
    assert not np.allclose(nominal[:, 3:] + [0, 0.2, 0.1], measured[:, 3:])
    with pytest.raises(ValueError, match="TRAIN"):
        fit_calibration(states, actions, nominal, measured, np.ones(200) * 400)


def test_evaluation_noise_is_paired_and_independent_of_job_order():
    config = Stage2Config()
    noise = episode_noise(config, config.seeds[0], 0, 20, 0)
    assert torch.equal(noise, episode_noise(config, config.seeds[0], 0, 20, 0))
    assert not torch.equal(noise, episode_noise(config, config.seeds[0], 0, 20, 1))
    assert not torch.equal(noise, episode_noise(config, config.seeds[1], 0, 20, 0))


def test_deployed_rollout_replans_clips_and_engineering_does_not_query_success(monkeypatch):
    from effect_pretraining.coordinates import NumericalCoordinates

    class Environment:
        def __init__(self):
            self.env = self
            self.actions = []
            self.queries = 0

        def reset(self):
            self.actions = []

        def set_init_state(self, _):
            return {}

        def step(self, action):
            self.actions.append(np.asarray(action))
            return {}, 0, False, {}

        def _check_success(self):
            self.queries += 1
            return self.queries >= 3

    coordinates = NumericalCoordinates(
        gripper_absolute_limits=(0.04, 0.04), action_min=(-1,) * 7, action_max=(1,) * 7
    )
    monkeypatch.setattr(
        "effect_pretraining.stage2.evaluation.integration_state", lambda _: np.zeros(2)
    )
    monkeypatch.setattr("effect_pretraining.stage2.evaluation.observation_batch", lambda *args: {})
    monkeypatch.setattr(
        "effect_pretraining.stage2.evaluation.generate_ordinary",
        lambda *args: torch.ones(1, 16, 7) * 2,
    )
    policy = torch.nn.Linear(1, 1)
    env = Environment()
    result = run_episode(
        policy,
        env,
        np.zeros(2),
        coordinates,
        "fixture",
        Stage2Config(),
        99001,
        0,
        0,
        score_success=False,
        max_actions=8,
    )
    assert result["actions"] == 8 and result["replans"] == 2
    assert env.queries == 0 and result["success"] is None
    assert all(np.max(np.abs(action)) <= 1 for action in env.actions)
    env = Environment()
    result = run_episode(
        policy,
        env,
        np.zeros(2),
        coordinates,
        "fixture",
        Stage2Config(),
        99001,
        0,
        20,
        score_success=True,
    )
    assert result["actions"] == 3 and result["success"] and result["replans"] == 1


def test_both_nested_demo_budgets_and_separate_validation(tmp_path):
    import h5py

    from effect_pretraining.coordinates import NumericalCoordinates
    from effect_pretraining.training_data import DemonstrationSampler

    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as data:
        for name in ("train0", "train1", "validation0"):
            group = data.create_group(f"data/{name}")
            group["actions"] = np.repeat(np.arange(17)[:, None] / 100, 7, axis=1)
            for field, width in (("ee_pos", 3), ("ee_ori", 3), ("gripper_states", 2)):
                group[f"obs/{field}"] = np.zeros((17, width))
            for camera in ("agentview_rgb", "eye_in_hand_rgb"):
                group.create_dataset(
                    f"obs/{camera}", shape=(17, 128, 128, 3), dtype="uint8", compression="gzip"
                )
    records = [
        {
            "demonstration_path": str(path),
            "language": "fixture",
            "selected_trajectories": [
                {
                    "trajectory_id": "train0",
                    "split": "train",
                    "budgets": [10, 40],
                    "complete_window_count": 1,
                },
                {
                    "trajectory_id": "train1",
                    "split": "train",
                    "budgets": [40],
                    "complete_window_count": 1,
                },
                {
                    "trajectory_id": "validation0",
                    "split": "validation",
                    "budgets": [],
                    "complete_window_count": 1,
                },
            ],
        }
        for _ in range(10)
    ]
    manifest = tmp_path / "manifest.json"
    atomic_json(manifest, records)
    coordinates = NumericalCoordinates(
        gripper_absolute_limits=(0.04, 0.04), action_min=(-1,) * 7, action_max=(1,) * 7
    )
    for split, budget, names in (
        ("train", 10, {"train0"}),
        ("train", 40, {"train0", "train1"}),
        ("validation", 10, {"validation0"}),
    ):
        sampler = DemonstrationSampler(manifest, coordinates, split=split, budget=budget)
        try:
            batch = sampler.sample(99001, 1, 100)
            assert {name for _, name, _ in batch["window_ids"]} == names
            assert torch.allclose(batch["action"][:, 0], torch.ones(100, 7) * 0.01)
            assert batch["action"].shape == (100, 16, 7)
        finally:
            sampler.close()


def test_controller_entire_dag_resume_and_all_checkpoint_archives(tier, tmp_path):
    store, _ = tier
    directory = tmp_path / "campaign"
    directory.mkdir()
    manager = StorageAwareManager(
        directory, store, StoragePolicy(minimum_free_local_bytes=0, minimum_free_nas_bytes=0)
    )
    context = SimpleNamespace(
        artifacts=directory,
        store=store,
        manager=manager,
        monitor=Monitor(),
        config=Stage2Config(),
        lock_sha="fixture",
    )
    calls = {}
    interruption = {"pending": True}

    def worker(context, job):
        calls[job.job_id] = calls.get(job.job_id, 0) + 1
        if job.kind in ("numerical", "task"):
            points = (1, 2, 3) if job.kind == "numerical" else (1, 3)
            repo = CheckpointRepository(directory / "jobs" / job.job_id, store, points)
            value = model()
            opt = optimizer(value)

            def step(update):
                opt.zero_grad(set_to_none=True)
                loss = value(torch.ones(2, 3) * update).square().mean()
                loss.backward()
                opt.step()
                return float(loss.detach())

            meta = metadata(0).model_copy(update={"job_id": job.job_id})
            run_updates(value, opt, step, repo, meta, context.monitor, interval=2)
            manager.complete(repo)
            return {"scientific": len(repo.catalog()["scientific"])}
        if job.kind == "evaluation" and interruption["pending"]:
            interruption["pending"] = False
            raise OSError("simulated interrupted evaluation worker")
        return {"job": job.job_id}

    workers = {job.kind: worker for job in campaign_jobs(context.config)}
    controller = Controller(context, workers)
    with pytest.raises(OSError, match="interrupted"):
        controller.run()
    state = controller.run()
    assert len(state["jobs"]) == 225
    assert all(row["status"] == "complete" for row in state["jobs"].values())
    assert sum(read_json(p)["scientific"] for p in directory.glob("jobs/num-*/result.json")) == 54
    assert sum(read_json(p)["scientific"] for p in directory.glob("jobs/task-*/result.json")) == 120
    assert all(
        calls[job.job_id] == 1 for job in controller.jobs if job.kind in ("numerical", "task")
    )
    assert not list(directory.glob("jobs/*/resume-*.pt"))
    snapshot = copy.deepcopy(calls)
    controller.run()
    assert calls == snapshot
    result_path = directory / "jobs/environment/result.json"
    result_path.write_text("corrupted")
    with pytest.raises(ValueError):
        controller.state()


def test_controller_dependency_and_launch_gates(tmp_path, monkeypatch):
    context = SimpleNamespace(artifacts=tmp_path, config=Stage2Config(), lock_sha="fixture")
    with pytest.raises(ValueError, match="dependencies"):
        Controller(
            context,
            {"fake": lambda c, j: {}},
            [Job(job_id="bad", kind="fake", dependencies=("missing",))],
        )
    atomic_json(
        tmp_path / "audit/stage2/readiness_gate.json",
        {"status": "ready_for_author_review", "lock_sha256": "f" * 64},
    )
    monkeypatch.setattr("effect_pretraining.stage2.controller.verify_protocol", lambda *_: "f" * 64)
    with pytest.raises(ValueError, match="confirm-production-review"):
        launch(tmp_path, tmp_path, wall_hours=1, accelerator_hours=1)
    with pytest.raises(ValueError, match="prior explicit"):
        launch(tmp_path, tmp_path, wall_hours=1, accelerator_hours=1, resume=True)


def test_protocol_rejects_source_mutation_and_added_unlocked_module(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts/stage2-v1"
    for path in lock_paths(tmp_path, artifacts):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    paths = lock_paths(tmp_path, artifacts)
    atomic_json(
        tmp_path / "STAGE2_RESEARCH_LOCK.json",
        {
            "reference_commit": REFERENCE,
            "files": [file_record(path) for path in paths],
            "shared_assets": {},
        },
    )
    monkeypatch.setattr("effect_pretraining.stage2.protocol.verify_release", lambda _: {})
    verify_protocol(tmp_path, artifacts, assets=False)
    paths[0].write_text("changed")
    with pytest.raises(ValueError, match="Corrupted|truncated"):
        verify_protocol(tmp_path, artifacts, assets=False)


def test_resource_limits_stop_requests_and_continuous_accounting(tmp_path, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr("effect_pretraining.stage2.storage.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr("effect_pretraining.stage2.storage.time.time", lambda: clock["now"] + 1000)
    monitor = ResourceMonitor(tmp_path, 1, 1, 0)
    with monitor.accelerator():
        clock["now"] = 5
        monitor.flush()
        clock["now"] = 10
    monitor.close()
    result = read_json(tmp_path / "resources.json")
    assert result["wall_seconds"] == 10 and result["accelerator_seconds"] == 10
    monitor.stop_requested = True
    with pytest.raises(StopRequested, match="Stop requested"):
        monitor.check()
    monitor.stop_requested = False
    monitor.wall_limit = 9
    with pytest.raises(StopRequested, match="ceiling"):
        monitor.check()


def test_shared_training_loop_exact_resume_after_safe_stop(tier, tmp_path):
    from effect_pretraining.stage2.checkpoints import parameter_digest, trainable_parameters

    store, _ = tier

    class StopAfterFirst(Monitor):
        calls = 0

        def check(self):
            self.calls += 1
            if self.calls == 2:
                raise StopRequested("fixture safe stop")

    def run(directory, monitor):
        directory.mkdir(exist_ok=True)
        value = model()
        opt = optimizer(value)
        repo = CheckpointRepository(directory, store, (1, 3))

        def step(update):
            opt.zero_grad(set_to_none=True)
            loss = value(torch.ones(3, 3) * update).square().mean()
            loss.backward()
            opt.step()
            return float(loss.detach())

        run_updates(value, opt, step, repo, metadata(0), monitor, interval=2)
        return parameter_digest(trainable_parameters(value))

    expected = run(tmp_path / "uninterrupted", Monitor())
    with pytest.raises(StopRequested):
        run(tmp_path / "interrupted", StopAfterFirst())
    assert run(tmp_path / "interrupted", Monitor()) == expected


def test_real_packaging_worker_archives_exact_code_and_evidence(tier, tmp_path):
    import hashlib
    import tarfile

    from effect_pretraining.stage2.archival import ArchiveRecord
    from effect_pretraining.stage2.workers import package_evidence

    store, _ = tier
    root = tmp_path / "repo"
    artifacts = root / "artifacts/campaign"
    artifacts.mkdir(parents=True)
    source = root / "source.py"
    source.write_text("meaningful_source = True\n")
    atomic_json(root / "STAGE2_RESEARCH_LOCK.json", {"files": [file_record(source)]})
    atomic_json(root / "resolved_environment.json", {"source_hashes": []})
    atomic_json(artifacts / "analysis.json", {"synthetic_fixture": True})
    context = SimpleNamespace(root=root, artifacts=artifacts, store=store, lock_sha="fixture")
    result = package_evidence(context, None)
    assert package_evidence(context, None) == result
    manifest = read_json(artifacts / "evidence/manifest.json")
    with store.local(ArchiveRecord.model_validate(result["bundle"])) as path:
        with tarfile.open(path, "r:gz") as archive:
            for item in manifest["files"]:
                name = str(Path(item["path"]).relative_to(root))
                assert (
                    hashlib.file_digest(archive.extractfile(name), "sha256").hexdigest()
                    == item["sha256"]
                )
    assert not (artifacts / "evidence/reproducibility.tar.gz").exists()


def test_actual_evaluation_worker_preserves_fault_then_retries_same_case(
    tier, tmp_path, monkeypatch
):
    from libero.libero import benchmark

    from effect_pretraining.coordinates import NumericalCoordinates
    from effect_pretraining.stage2.evaluation import evaluate_job
    from effect_pretraining.stage2.storage import digest

    store, _ = tier
    artifacts = tmp_path / "campaign"
    artifacts.mkdir()
    config = Stage2Config()
    fit = f"task-P-s{config.seeds[0]}-b10"
    source = tmp_path / "weights-fixture.pt"
    source.write_bytes(b"fixture scientific weights")
    record = store.archive(source)
    atomic_json(
        artifacts / "jobs" / fit / "checkpoints.json",
        {
            "scientific": {"5000": {"archive": record.model_dump()}},
            "resumable": [],
            "completed": True,
            "required_scientific_updates": [5000, 10000],
        },
    )
    input_file = tmp_path / "official-input-fixture"
    input_file.write_bytes(b"pinned fixture")
    tasks = [SimpleNamespace(name=f"task-{i}", language=f"instruction-{i}") for i in range(10)]
    rows = [
        {
            "task_name": task.name,
            "language": task.language,
            "selected_entries": list(range(20, 50)),
            "initial_states_path": str(input_file),
            "initial_states_sha256": digest(input_file),
            "bddl_path": str(input_file),
            "bddl_sha256": digest(input_file),
        }
        for task in tasks
    ]
    atomic_json(artifacts / "inputs/resets.json", {"tasks": rows})
    coordinates = NumericalCoordinates(
        gripper_absolute_limits=(0.04, 0.04), action_min=(-1,) * 7, action_max=(1,) * 7
    )
    atomic_json(artifacts / "numerical_interface.json", {"coordinates": coordinates.model_dump()})

    class Policy(torch.nn.Linear):
        def cuda(self):
            return self

    monkeypatch.setattr(
        benchmark,
        "get_benchmark_dict",
        lambda: {"libero_goal": lambda: SimpleNamespace(tasks=tasks)},
    )
    monkeypatch.setattr(
        "effect_pretraining.stage2.evaluation.native_policy", lambda _: Policy(1, 1)
    )
    monkeypatch.setattr(
        "effect_pretraining.stage2.evaluation.prepare_baseline", lambda policy: policy
    )
    monkeypatch.setattr(
        "effect_pretraining.stage2.evaluation.restore_scientific",
        lambda *args: {"job_id": fit, "update": 5000},
    )
    monkeypatch.setattr(
        "effect_pretraining.stage2.evaluation.official_initial_states",
        lambda *args: np.zeros((50, 79)),
    )
    monkeypatch.setattr(
        "effect_pretraining.stage2.evaluation.make_environment",
        lambda **kwargs: SimpleNamespace(
            sim=SimpleNamespace(model=SimpleNamespace(get_xml=lambda: "<fixture/>")),
            close=lambda: None,
        ),
    )
    calls = []

    def episode(*args, **kwargs):
        calls.append(args[-1])
        if len(calls) == 1:
            raise OSError("fixture technical interruption")
        kwargs["actions"].extend([np.zeros(7)] * 3)
        kwargs["trace"].extend([np.zeros(2)] * 4)
        return {"success": False}

    monkeypatch.setattr("effect_pretraining.stage2.evaluation.run_episode", episode)
    context = SimpleNamespace(
        config=config,
        artifacts=artifacts,
        store=store,
        paths={},
        monitor=Monitor(),
        manager=StorageAwareManager(
            artifacts, store, StoragePolicy(minimum_free_local_bytes=0, minimum_free_nas_bytes=0)
        ),
    )
    job = Job(
        job_id=f"eval-{fit}-early",
        kind="evaluation",
        regime="P",
        seed=config.seeds[0],
        budget=10,
        checkpoint="early",
    )
    with pytest.raises(OSError, match="interruption"):
        evaluate_job(context, job)
    fault = read_json(artifacts / "jobs" / job.job_id / "episodes/task00-reset20.json")
    assert fault["status"] == "technical_fault" and fault["success"] is None
    assert evaluate_job(context, job)["episodes"] == 300
    assert calls[:2] == [20, 20] and len(calls) == 301
    saved = [
        read_json(path) for path in (artifacts / "jobs" / job.job_id / "episodes").glob("*.json")
    ]
    assert all(row["status"] == "valid" and not row["success"] for row in saved)


def test_active_shared_backup_prefers_ssd_even_when_nas_unavailable(tier, tmp_path):
    from effect_pretraining.stage2.shared_assets import SharedAssets

    store, state = tier
    source = tmp_path / "shared-weights.bin"
    source.write_bytes(b"immutable shared source")
    assets = SharedAssets(tmp_path / "shared.json", store)
    assets.register({"base": source})
    store.archive(source, evict=False)
    state["mounted"] = False
    with assets.resolve("base") as path:
        assert path == source and not path.is_relative_to(store.staging)


def test_optional_diagnostics_require_separate_authorization_and_preserve_primary_dag(tmp_path):
    from effect_pretraining.stage2.diagnostics import make_diagnostic, run_diagnostic

    config = Stage2Config()
    before = campaign_jobs(config)
    plan = make_diagnostic(
        config, kind="dose", seed=config.seeds[0], budget=10, regime="K", dose=2500, downstream=True
    )
    assert plan["dose"] == 2500 and not plan["primary_campaign_changed"]
    with pytest.raises(ValueError, match="separate reviewed"):
        run_diagnostic(SimpleNamespace(artifacts=tmp_path), plan, approval="unreviewed")
    with pytest.raises(ValueError):
        make_diagnostic(
            config, kind="calibrated-nominal", seed=config.seeds[0], budget=10, dose=1000
        )
    assert campaign_jobs(config) == before
