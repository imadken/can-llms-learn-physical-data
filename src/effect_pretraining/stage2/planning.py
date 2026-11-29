"""Deterministic fit identities and a DAG with no outcome-dependent selection."""

import math

from effect_pretraining.stage2.contracts import Job, Stage2Config


def task_id(regime: str, seed: int, budget: int) -> str:
    return f"task-{regime}-s{seed}-b{budget}"


def numerical_id(regime: str, seed: int) -> str:
    return f"num-{regime}-s{seed}"


def campaign_jobs(config: Stage2Config) -> list[Job]:
    jobs = [
        Job(job_id="environment", kind="environment"),
        Job(job_id="contact-preflight", kind="preflight", dependencies=("environment",)),
        Job(job_id="protocol-lock", kind="lock", dependencies=("contact-preflight",)),
        Job(job_id="corpus", kind="collection", dependencies=("protocol-lock",)),
        Job(job_id="numerical-data", kind="preparation", dependencies=("corpus",)),
    ]
    for seed in config.seeds:
        for regime in ("P", "K", "D"):
            jobs.append(
                Job(
                    job_id=numerical_id(regime, seed),
                    kind="numerical",
                    dependencies=("numerical-data",),
                    regime=regime,
                    seed=seed,
                )
            )
    jobs.append(
        Job(
            job_id="compute-allocation",
            kind="compute",
            dependencies=(numerical_id("P", config.seeds[0]),),
        )
    )
    for seed in config.seeds:
        for regime in ("K", "D", "P"):
            jobs.append(
                Job(
                    job_id=f"acquisition-{regime}-s{seed}",
                    kind="acquisition",
                    dependencies=(numerical_id(regime, seed),),
                    regime=regime,
                    seed=seed,
                )
            )
    fits = []
    for budget in config.demonstration_budgets:
        for seed in config.seeds:
            for regime in ("P", "K", "D", "S", "E"):
                key = task_id(regime, seed, budget)
                dependencies = (
                    (numerical_id(regime, seed),)
                    if regime in ("P", "K", "D")
                    else (("compute-allocation",) if regime == "E" else ("protocol-lock",))
                )
                jobs.append(
                    Job(
                        job_id=key,
                        kind="task",
                        dependencies=dependencies,
                        regime=regime,
                        seed=seed,
                        budget=budget,
                    )
                )
                fits.append(key)
    jobs.append(Job(job_id="training-complete", kind="barrier", dependencies=tuple(fits)))
    evaluations = []
    for fit in [job for job in jobs if job.kind == "task"]:
        for checkpoint in ("early", "final"):
            key = f"eval-{fit.job_id}-{checkpoint}"
            jobs.append(
                Job(
                    job_id=key,
                    kind="evaluation",
                    dependencies=("training-complete",),
                    regime=fit.regime,
                    seed=fit.seed,
                    budget=fit.budget,
                    checkpoint=checkpoint,
                )
            )
            evaluations.append(key)
    acquisitions = tuple(job.job_id for job in jobs if job.kind == "acquisition")
    jobs.append(
        Job(job_id="analysis", kind="analysis", dependencies=tuple(evaluations) + acquisitions)
    )
    jobs.append(Job(job_id="evidence", kind="package", dependencies=("analysis",)))
    return jobs


def learning_rate(update: int, total: int, warmup_fraction: float = 0.1) -> float:
    if not 1 <= update <= total:
        raise ValueError("Update lies outside the same scheduled trajectory")
    warmup = max(1, int(total * warmup_fraction))
    if update <= warmup:
        return 1e-4 * update / warmup
    phase = (update - warmup) / (total - warmup)
    return 2.5e-6 + 0.5 * (1e-4 - 2.5e-6) * (1 + math.cos(math.pi * phase))


def compute_allocation(numerical_fit_seconds: float, task_update_seconds: float) -> dict:
    if not all(math.isfinite(x) and x > 0 for x in (numerical_fit_seconds, task_update_seconds)):
        raise ValueError("Compute matching requires positive measured durations")
    ratio = numerical_fit_seconds / task_update_seconds
    extra = int(math.floor(ratio + 0.5))
    return {
        "numerical_fit_seconds": numerical_fit_seconds,
        "task_update_seconds": task_update_seconds,
        "rounding": "floor(ratio + 0.5)",
        "extra_updates": extra,
        "total_updates": 10000 + extra,
        "warmup_updates": int((10000 + extra) * 0.1),
        "predicted_matching_discrepancy_seconds": extra * task_update_seconds
        - numerical_fit_seconds,
    }


def workload(config: Stage2Config) -> dict:
    jobs = campaign_jobs(config)
    return {
        "numerical_fits": sum(j.kind == "numerical" for j in jobs),
        "downstream_fits": sum(j.kind == "task" for j in jobs),
        "evaluation_jobs": sum(j.kind == "evaluation" for j in jobs),
        "final_rollouts": 60 * 10 * 30,
        "early_rollouts": 60 * 10 * 30,
        "scheduled_numerical_transitions": config.episodes * config.retained_steps,
        "production_launched": False,
    }
