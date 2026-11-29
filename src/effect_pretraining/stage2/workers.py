"""Milestone adapters for the dependency controller and verified tiered store."""

import json
import tarfile
from pathlib import Path

from effect_pretraining.stage2.acquisition import (
    acquisition_rule,
    evaluate_acquisition,
    prepare_bank,
)
from effect_pretraining.stage2.analysis import load_outcomes, write_results
from effect_pretraining.stage2.collection import collect_corpus
from effect_pretraining.stage2.data import prepare_corpus_arrays
from effect_pretraining.stage2.diagnostics import calibrated_effect, residual_report
from effect_pretraining.stage2.planning import compute_allocation, numerical_id
from effect_pretraining.stage2.protocol import validate_environment, verify_protocol
from effect_pretraining.stage2.storage import atomic_json, digest, file_record, read_json
from effect_pretraining.stage2.trainers import arrays_at, calibrate_projectors, fit_job


def preflight(context, _job):
    result = read_json(context.root / "audit/stage2/contact_preflight_attempt1.json")
    if result["status"] != "passed":
        raise ValueError("The deterministic collector contact preflight did not pass")
    return {
        "reused_validated_evidence": file_record(
            context.root / "audit/stage2/contact_preflight_attempt1.json"
        ),
        "additional_episodes": 0,
    }


def prepare_numerical(context, _job):
    result = prepare_corpus_arrays(context.artifacts, context.config)
    result["projectors"] = calibrate_projectors(
        context.artifacts, context.paths, context.config.seeds
    )
    result["acquisition_bank"] = prepare_bank(context.artifacts, context.config, context.monitor)
    training = arrays_at(context.artifacts / "numerical_arrays.npz")
    residuals = residual_report(
        training,
        arrays_at(context.artifacts / "heldout_arrays.npz"),
        context.artifacts / "residuals.json",
    )
    from effect_pretraining.effect_scaling import EffectTransform
    from effect_pretraining.stage2.collection import atomic_npz

    transform = EffectTransform.model_validate(
        read_json(context.artifacts / "effect_transform.json")
    )
    calibrated = calibrated_effect(
        residuals["calibration"], training["states"], training["actions"], training["nominal"]
    )
    atomic_npz(
        context.artifacts / "calibrated_nominal_labels.npz",
        calibrated_z=transform.apply(calibrated).astype("float32"),
    )
    result["calibrated_labels_sha256"] = digest(context.artifacts / "calibrated_nominal_labels.npz")
    # All later consumers use shared arrays and the materialized small bank, not raw episodes.
    result["raw_corpus_archive"] = context.manager.archive_milestone(
        context.artifacts / "corpus", completed=True, consumers_complete=True
    )
    return result


def allocate_compute(context, _job):
    first = numerical_id("P", context.config.seeds[0])
    fit = read_json(context.artifacts / "jobs" / first / "fit.json")
    if fit["completed_updates"] != 5000:
        raise ValueError("E requires the actual complete 5000-update fit duration")
    profile = read_json(context.root / "audit/stage2/hardware_profile.json")
    result = {
        str(budget): compute_allocation(
            fit["training_seconds"], profile["paths"][f"task-{budget}"]["mean_update_seconds"]
        )
        for budget in context.config.demonstration_budgets
    }
    result["definition"] = (
        "First P seed: synchronized optimizer-update seconds including data reads. "
        "Excludes construction, checkpoints and acquisition; same for fixed task profiles."
    )
    result["numerical_source_sha256"] = digest(context.artifacts / "jobs" / first / "fit.json")
    result["profile_sha256"] = digest(context.root / "audit/stage2/hardware_profile.json")
    path = context.artifacts / "compute_allocation.json"
    if path.exists() and read_json(path) != result:
        raise ValueError("Compute allocation is already frozen; refuse outcome-dependent revision")
    atomic_json(path, result)
    return result


def analyze_campaign(context, _job):
    result = write_results(
        load_outcomes(context.artifacts / "jobs"), context.config, context.artifacts / "analysis"
    )
    scores, raw_scores = [], []
    for path in sorted((context.artifacts / "acquisition").glob("*-u5000/scores.json")):
        for row in read_json(path):
            raw_scores.append(row)
            if row["regime"] == "P":
                if row["mode"] != "P":
                    continue
                rows = [
                    row | {"regime": regime}
                    for regime, domain in (("K", "nominal"), ("D", "measured"))
                    if row["domain"] == domain
                ]
                scores.extend(rows)
            else:
                scores.append(row)
    acquisition = acquisition_rule(scores, context.config.seeds)
    from effect_pretraining.acquisition import summarize_scores

    acquisition["common_measured_goal"] = {
        str(seed): {
            regime: summarize_scores(
                [
                    row
                    for row in raw_scores
                    if row["seed"] == seed
                    and row["regime"] == regime
                    and row["domain"] == "measured"
                    and row["mode"] == ("P" if regime == "P" else "matched")
                ]
            )
            for regime in ("P", "K", "D")
        }
        for seed in context.config.seeds
    }
    acquisition["zero_displacement_reference"] = summarize_scores(
        [
            row
            for row in raw_scores
            if row["regime"] == "P"
            and row["seed"] == context.config.seeds[0]
            and row["domain"] == "measured"
            and row["mode"] == "zero"
        ]
    )
    atomic_json(context.artifacts / "analysis/acquisition.json", acquisition)
    allocation = read_json(context.artifacts / "compute_allocation.json")
    realized = []
    for path in sorted((context.artifacts / "jobs").glob("task-E-*/fit.json")):
        fit = read_json(path)
        budget = fit["job_id"].rsplit("-b", 1)[1]
        realized.append(
            {
                "job_id": fit["job_id"],
                "extra_updates": allocation[budget]["extra_updates"],
                "extra_training_seconds": fit["extra_task_training_seconds"],
                "numerical_fit_seconds": allocation[budget]["numerical_fit_seconds"],
                "realized_matching_discrepancy_seconds": fit["extra_task_training_seconds"]
                - allocation[budget]["numerical_fit_seconds"],
            }
        )
    atomic_json(context.artifacts / "analysis/compute_matching.json", realized)
    return {
        "analysis": file_record(context.artifacts / "analysis/analysis.json"),
        "acquisition": file_record(context.artifacts / "analysis/acquisition.json"),
        "complete_evaluation_records": result["records"],
    }


def package_evidence(context, _job):
    import hashlib

    output = context.artifacts / "evidence"
    output.mkdir(exist_ok=True)
    bundle = output / "reproducibility.tar.gz"
    registered = context.store.records().get(str(bundle.absolute()))
    if registered is not None:
        # Recover a crash after NAS registration/eviction but before controller completion.
        context.store.verify_remote(registered)
        name = str((output / "manifest.json").relative_to(context.root))
        with context.store.local(registered) as path, tarfile.open(path, "r:gz") as archive:
            raw = archive.extractfile(name).read()
        manifest = json.loads(raw)
        if manifest["lock_sha256"] != context.lock_sha:
            raise ValueError("Archived package belongs to another protocol")
        atomic_json(output / "manifest.json", manifest)
        context.store.evict(registered)
        atomic_json(output / "archive.json", registered.model_dump())
        return {
            "manifest": file_record(output / "manifest.json"),
            "bundle": registered.model_dump(),
        }
    paths = [
        context.root / item["path"]
        for item in read_json(context.root / "STAGE2_RESEARCH_LOCK.json")["files"]
    ]
    paths += [context.root / "STAGE2_RESEARCH_LOCK.json"]
    paths += [
        p
        for p in context.artifacts.rglob("*.json")
        if "evidence" not in p.relative_to(context.artifacts).parts
    ]
    paths += list((context.artifacts / "analysis").glob("*.csv"))
    paths += list((context.artifacts / "analysis").glob("*.pdf"))
    paths = sorted(set(paths))
    members = [file_record(path) for path in paths]
    atomic_json(
        output / "manifest.json",
        {
            "files": members,
            "lock_sha256": context.lock_sha,
            "capture_phase": (
                "All scientific analysis complete; packaging status finalized after archival"
            ),
            "large_artifacts": {
                k: v.model_dump()
                for k, v in context.store.records().items()
                if k.startswith(str(context.artifacts))
            },
        },
    )
    with tarfile.open(bundle, "w:gz") as archive:
        for path in paths + [output / "manifest.json"]:
            archive.add(path, arcname=str(path.relative_to(context.root)), recursive=False)
        for item in read_json(context.root / "resolved_environment.json")["source_hashes"]:
            path = Path(item["path"])
            archive.add(
                path,
                arcname=f"pinned_external_sources/{item['sha256']}/{path.name}",
                recursive=False,
            )
    with tarfile.open(bundle, "r:gz") as archive:
        for item in members:
            name = str(Path(item["path"]).relative_to(context.root))
            with archive.extractfile(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError("Bundle member changed during evidence packaging")
    # The archived manifest and object registry describe all exact-byte large evidence.
    archive = context.store.archive(bundle, evict=True)
    atomic_json(output / "archive.json", archive.model_dump())
    return {"manifest": file_record(output / "manifest.json"), "bundle": archive.model_dump()}


def worker_map():
    from effect_pretraining.stage2.evaluation import evaluate_job

    return {
        "environment": lambda c, j: validate_environment(c.root),
        "preflight": preflight,
        "lock": lambda c, j: {"verified_lock_sha256": verify_protocol(c.root, c.artifacts)},
        "collection": lambda c, j: collect_corpus(c.artifacts, c.config, c.monitor),
        "preparation": prepare_numerical,
        "numerical": fit_job,
        "task": fit_job,
        "compute": allocate_compute,
        "acquisition": evaluate_acquisition,
        "barrier": lambda c, j: {"dependencies_complete": list(j.dependencies)},
        "evaluation": evaluate_job,
        "analysis": analyze_campaign,
        "package": package_evidence,
    }
