"""One immutable local copy of each model/data asset; no per-regime duplication."""

from contextlib import contextmanager
from pathlib import Path

from effect_pretraining.stage2.archival import TieredStore
from effect_pretraining.stage2.storage import atomic_json, file_record, verify_record


class SharedAssets:
    def __init__(self, manifest: Path, store: TieredStore):
        self.manifest, self.store = manifest, store

    def register(self, assets: dict[str, Path]) -> dict:
        # Explicitly registered shared assets remain on SSD. Registration never evicts them.
        records = {}
        for name, path in assets.items():
            self.store.require_local(path)
            records[name] = file_record(path)
        atomic_json(self.manifest, records)
        return records

    @contextmanager
    def resolve(self, name: str):
        import json

        record = json.loads(self.manifest.read_text())[name]
        source = Path(record["path"])
        if source.is_file() and not source.is_symlink():
            self.store.require_local(source)
            yield verify_record(record)
            return
        archived = self.store.records().get(str(Path(record["path"]).absolute()))
        if archived is not None:
            if archived.sha256 != record["sha256"] or archived.bytes != record["bytes"]:
                raise ValueError("Archived shared asset differs from its immutable manifest")
            with self.store.local(archived) as local:
                yield local
            return
        path = verify_record(record)
        if path.resolve().is_relative_to(Path(self.store.guard.binding.mount_point)):
            with self.store.local(path) as local:
                yield local
        else:
            yield path
