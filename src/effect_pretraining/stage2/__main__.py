"""Stage 2 preparation and storage validation CLI; no production launcher."""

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
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
