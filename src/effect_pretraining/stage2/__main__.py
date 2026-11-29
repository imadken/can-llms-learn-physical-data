"""Stage 2 preparation, validation and explicitly review-gated production CLI."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    contact = sub.add_parser("contact-preflight")
    contact.add_argument("--output", type=Path, required=True)
    bind = sub.add_parser("storage-bind")
    bind.add_argument("--mount", type=Path, required=True)
    bind.add_argument("--archive-root", type=Path, required=True)
    bind.add_argument("--local-root", type=Path, default=Path("artifacts/stage2-storage"))
    audit = sub.add_parser("storage-audit")
    audit.add_argument("--output", type=Path, default=Path("audit/stage2/storage_audit.json"))
    migration = sub.add_parser("storage-migrate")
    migration.add_argument(
        "--binding", type=Path, default=Path("artifacts/stage2-storage/binding.json")
    )
    migration.add_argument("--apply", action="store_true")
    migration.add_argument(
        "--output", type=Path, default=Path("audit/stage2/migration_manifest.json")
    )
    native = sub.add_parser("storage-validate-native")
    native.add_argument(
        "--output", type=Path, default=Path("audit/stage2/storage_native_validation.json")
    )
    native.add_argument("--multimodal", action="store_true")
    sub.add_parser("storage-dry-run")
    tests = sub.add_parser("storage-test")
    tests.add_argument("--all", action="store_true")
    for name in (
        "prepare",
        "freeze",
        "dry-run",
        "status",
        "validate",
        "engineering-collect",
        "profile-hardware",
        "profile-rollout-io",
        "validate-cameras",
        "validate-optimized-rollout",
    ):
        command = sub.add_parser(name)
        command.add_argument("--artifacts", type=Path, default=Path("artifacts/stage2-v1"))
        if name == "profile-hardware":
            command.add_argument("--recover-pre-update-fault", action="store_true")
    for name in ("launch", "resume", "milestone"):
        command = sub.add_parser(name)
        command.add_argument("--artifacts", type=Path, default=Path("artifacts/stage2-v1"))
        command.add_argument("--max-wall-hours", type=float, required=True)
        command.add_argument("--max-accelerator-hours", type=float, required=True)
        command.add_argument("--confirm-production-review")
        if name == "milestone":
            command.add_argument("job_id")
    args = parser.parse_args()
    if args.command in {
        "prepare",
        "freeze",
        "dry-run",
        "status",
        "validate",
        "engineering-collect",
        "profile-hardware",
        "profile-rollout-io",
        "validate-cameras",
        "validate-optimized-rollout",
        "launch",
        "resume",
        "milestone",
    }:
        advanced_command(args)
        return
    if args.command == "contact-preflight":
        from effect_pretraining.stage2.contact import contact_preflight

        contact_preflight(args.output)
    elif args.command == "storage-bind":
        from effect_pretraining.stage2.archival import bind_store

        store = bind_store(args.mount, args.archive_root, args.local_root)
        print(f"Bound verified NAS: {store.archive_root}")
    elif args.command == "storage-audit":
        from effect_pretraining.stage2.storage_audit import audit_storage

        result = audit_storage(Path.cwd(), args.output)
        print(f"Measured local free bytes: {result['local']['free_bytes']}")
    elif args.command == "storage-migrate":
        import json

        from effect_pretraining.stage2.archival import load_store
        from effect_pretraining.stage2.storage_audit import migrate_history, migration_candidates

        if args.apply:
            migrate_history(Path.cwd(), load_store(args.binding), args.output)
        else:
            print(json.dumps(migration_candidates(Path.cwd()), indent=2))
    elif args.command == "storage-validate-native":
        import json

        from effect_pretraining.stage2.storage_validation import validate_native_formats

        if args.multimodal and args.output == Path("audit/stage2/storage_native_validation.json"):
            args.output = Path("audit/stage2/storage_native_multimodal_validation.json")
        print(
            json.dumps(
                validate_native_formats(Path.cwd(), args.output, multimodal=args.multimodal),
                indent=2,
            )
        )
    elif args.command == "storage-dry-run":
        import json

        from effect_pretraining.stage2.contracts import Stage2Config
        from effect_pretraining.stage2.storage_budget import storage_dry_run

        print(json.dumps(storage_dry_run(Stage2Config()), indent=2))
    elif args.command == "storage-test":
        import pytest

        raise SystemExit(
            pytest.main(["-q"] + ([] if args.all else ["tests/test_stage2_storage.py"]))
        )


def advanced_command(args):
    import json

    from effect_pretraining.stage2.contracts import Stage2Config
    from effect_pretraining.stage2.protocol import (
        freeze_protocol,
        prepare_inputs,
        validate_environment,
        verify_protocol,
    )
    from effect_pretraining.stage2.storage import atomic_json, read_json

    root = Path.cwd()
    artifacts = args.artifacts.resolve()
    if not artifacts.is_relative_to(root):
        raise ValueError("Use a local campaign directory within this checkout")
    if args.command == "prepare":
        validate_environment(root)
        config = Stage2Config()
        path = root / "configs/stage2_locked.json"
        if path.exists() and Stage2Config.model_validate(read_json(path)) != config:
            raise ValueError("An existing protocol configuration cannot be silently replaced")
        atomic_json(path, config.model_dump())
        result = prepare_inputs(root, artifacts, config)
        atomic_json(
            root / "configs/stage2_run_manifest.json",
            {
                "config": config.model_dump(),
                **result,
                "jobs": read_json(artifacts / "inputs/jobs.json"),
            },
        )
    elif args.command == "freeze":
        result = freeze_protocol(root, artifacts)
    elif args.command == "dry-run":
        from effect_pretraining.stage2.planning import campaign_jobs, workload
        from effect_pretraining.stage2.workers import worker_map

        jobs = campaign_jobs(Stage2Config())
        seen = set()
        for job in jobs:
            if job.kind not in worker_map() or not set(job.dependencies) <= seen:
                raise ValueError("DAG worker/dependency coverage is incomplete")
            seen.add(job.job_id)
        result = {
            "jobs": [job.model_dump() for job in jobs],
            "workload": workload(Stage2Config()),
            "production_launched": False,
        }
    elif args.command == "status":
        state = (
            read_json(artifacts / "campaign.json")
            if (artifacts / "campaign.json").exists()
            else {"jobs": {}}
        )
        result = {
            "jobs": {name: row["status"] for name, row in state["jobs"].items()},
            "production_authorized": (artifacts / "production_authorization.json").exists(),
        }
    elif args.command == "validate":
        import pytest

        if pytest.main(["-q"]) != 0:
            raise SystemExit(1)
        result = {
            "environment": validate_environment(root),
            "lock_sha256": verify_protocol(root, artifacts),
            "production_launched": False,
        }
    elif args.command == "engineering-collect":
        from effect_pretraining.stage2.engineering import engineering_corpus

        result = engineering_corpus(root)
    elif args.command == "profile-hardware":
        from effect_pretraining.stage2.engineering import hardware_profile

        result = hardware_profile(root, recover_pre_update_fault=args.recover_pre_update_fault)
    elif args.command == "profile-rollout-io":
        from effect_pretraining.stage2.rollout_profile import profile_rollout_io

        result = profile_rollout_io(root)
    elif args.command == "validate-cameras":
        from effect_pretraining.stage2.camera_validation import validate_cameras

        result = validate_cameras(root)
    elif args.command == "validate-optimized-rollout":
        from effect_pretraining.stage2.camera_validation import validate_optimized_rollout

        result = validate_optimized_rollout(root)
    else:
        from effect_pretraining.stage2.controller import launch

        result = launch(
            root,
            artifacts,
            wall_hours=args.max_wall_hours,
            accelerator_hours=args.max_accelerator_hours,
            approval=args.confirm_production_review,
            resume=args.command != "launch" and args.confirm_production_review is None,
            only=args.job_id if args.command == "milestone" else None,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
