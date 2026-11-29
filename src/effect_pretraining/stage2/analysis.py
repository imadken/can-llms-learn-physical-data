"""Complete-matrix, paired-seed inference; no episode pseudoreplication."""

import itertools
from pathlib import Path

import numpy as np
from scipy.stats import t

from effect_pretraining.stage2.contracts import Outcome, Stage2Config
from effect_pretraining.stage2.storage import atomic_json, read_json


def paired_interval(values, confidence: float = 0.975) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (6,) or not np.isfinite(array).all():
        raise ValueError("Exactly six finite paired training-seed differences are required")
    mean = float(array.mean())
    margin = float(t.ppf((1 + confidence) / 2, 5) * array.std(ddof=1) / np.sqrt(6))
    lower, upper = mean - margin, mean + margin
    label = (
        "positive"
        if lower > 0
        else "negative"
        if upper < 0
        else "nonpositive"
        if upper <= 0
        else "unresolved"
    )
    return {
        "mean": mean,
        "lower": lower,
        "upper": upper,
        "confidence": confidence,
        "independent_seeds": 6,
        "degrees_of_freedom": 5,
        "paired_differences": array.tolist(),
        "interpretation": label,
    }


def validate_matrix(rows: list[dict], config: Stage2Config) -> dict:
    expected = set(
        itertools.product(
            ("P", "K", "D", "S", "E"),
            config.seeds,
            config.demonstration_budgets,
            ("early", "final"),
            range(10),
            range(20, 50),
        )
    )
    mapping, banks, policies = {}, set(), {}
    for raw in rows:
        row = Outcome.model_validate(raw)
        key = (row.regime, row.seed, row.budget, row.checkpoint, row.task_id, row.reset_index)
        if key in mapping:
            raise ValueError(f"Duplicate evaluation record: {key}")
        if row.status != "valid":
            raise ValueError("Technical faults block inference; never impute task failures")
        mapping[key] = row.success
        banks.add(row.evaluation_bank_sha256)
        policies.setdefault(key[:4], set()).add(row.policy_sha256)
    if set(mapping) != expected:
        raise ValueError(
            f"Incomplete/mismatched evaluation matrix: expected {len(expected)}, "
            f"received {len(mapping)}"
        )
    if len(banks) != 1 or any(len(values) != 1 for values in policies.values()):
        raise ValueError("Mismatched reset-bank or policy digests")
    return mapping


def analyze(rows: list[dict], config: Stage2Config) -> dict:
    matrix = validate_matrix(rows, config)

    def score(regime, seed, budget, checkpoint, exclude=None):
        task_rates = [
            np.mean(
                [matrix[regime, seed, budget, checkpoint, task, reset] for reset in range(20, 50)]
            )
            for task in range(10)
            if task != exclude
        ]
        return float(np.mean(task_rates))

    def contrast(a, b, budget, checkpoint, confidence=0.975, exclude=None):
        return paired_interval(
            [
                score(a, s, budget, checkpoint, exclude) - score(b, s, budget, checkpoint, exclude)
                for s in config.seeds
            ],
            confidence,
        )

    primary = {
        name: contrast(a, b, 10, "final") for name, a, b in (("C1", "K", "P"), ("C2", "D", "K"))
    }
    # Secondary results are descriptive paired differences, with no adjusted significance label.
    secondary = []
    for budget, checkpoint in itertools.product((10, 40), ("early", "final")):
        for a, b in (
            ("K", "P"),
            ("D", "K"),
            ("D", "P"),
            ("P", "S"),
            ("K", "S"),
            ("D", "S"),
            ("P", "E"),
            ("K", "E"),
            ("D", "E"),
            ("E", "S"),
        ):
            differences = [
                score(a, s, budget, checkpoint) - score(b, s, budget, checkpoint)
                for s in config.seeds
            ]
            secondary.append(
                {
                    "a": a,
                    "b": b,
                    "budget": budget,
                    "checkpoint": checkpoint,
                    "mean_difference": float(np.mean(differences)),
                    "seed_differences": differences,
                    "inference": "descriptive",
                }
            )
    persistence = [
        {
            "regime": r,
            "budget": b,
            "seed_differences": [
                score(r, s, b, "final") - score(r, s, b, "early") for s in config.seeds
            ],
        }
        for r, b in itertools.product(("P", "K", "D", "S", "E"), (10, 40))
    ]
    task_rates = [
        {
            "regime": r,
            "seed": s,
            "budget": b,
            "checkpoint": c,
            "task_id": task,
            "success_rate": float(
                np.mean([matrix[r, s, b, c, task, reset] for reset in range(20, 50)])
            ),
        }
        for r, s, b, c, task in itertools.product(
            ("P", "K", "D", "S", "E"), config.seeds, (10, 40), ("early", "final"), range(10)
        )
    ]
    sensitivity = {
        name: contrast(a, b, 10, "final", exclude=5)["paired_differences"]
        for name, a, b in (("C1", "K", "P"), ("C2", "D", "K"))
    }
    return {
        "status": "complete",
        "primary": primary,
        "secondary": secondary,
        "persistence": persistence,
        "task_rates": task_rates,
        "policy_rates": [
            {
                "regime": r,
                "seed": s,
                "budget": b,
                "checkpoint": c,
                "task_balanced_success": score(r, s, b, c),
            }
            for r, s, b, c in itertools.product(
                ("P", "K", "D", "S", "E"), config.seeds, (10, 40), ("early", "final")
            )
        ],
        "sensitivity_excluding_collection_task_5": sensitivity,
        "secondary_inference": "descriptive only; no secondary inferential claims",
        "records": len(rows),
        "uncertainty_unit": "paired training seed; n=6",
        "equivalence_claimed": False,
    }


def write_results(rows: list[dict], config: Stage2Config, output: Path, *, synthetic=False) -> dict:
    import csv

    import matplotlib.pyplot as plt

    result = analyze(rows, config)
    result["synthetic_data"] = synthetic
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "analysis.json", result)
    for filename, records in (
        ("task_rates.csv", result["task_rates"]),
        ("primary.csv", [{"contrast": k, **v} for k, v in result["primary"].items()]),
        ("policy_rates.csv", result["policy_rates"]),
        ("secondary.csv", result["secondary"]),
        ("persistence.csv", result["persistence"]),
        (
            "sensitivity.csv",
            [
                {"contrast": k, "paired_differences": v}
                for k, v in result["sensitivity_excluding_collection_task_5"].items()
            ],
        ),
    ):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    for index, (_name, value) in enumerate(result["primary"].items()):
        ax.errorbar(
            100 * value["mean"],
            index,
            xerr=[
                [100 * (value["mean"] - value["lower"])],
                [100 * (value["upper"] - value["mean"])],
            ],
            fmt="o",
        )
    ax.axvline(0, color="grey", linestyle="--")
    ax.set_yticks([0, 1], ["C1: K − P", "C2: D − K"])
    ax.set_xlabel("Task-balanced success difference (percentage points)")
    ax.set_title("Final, 10 demonstrations; 97.5% paired Student intervals; six seeds")
    if synthetic:
        fig.suptitle("SYNTHETIC VALIDATION — no experimental results")
    fig.savefig(output / "primary.png", dpi=180)
    fig.savefig(output / "primary.pdf")
    plt.close(fig)
    return result


def load_outcomes(directory: Path) -> list[dict]:
    return [read_json(path) for path in sorted(directory.glob("eval-*/episodes/*.json"))]
