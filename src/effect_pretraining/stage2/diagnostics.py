"""Optional training-only SO(3) calibration and prespecified dose plans."""

import numpy as np
from scipy.spatial.transform import Rotation

from effect_pretraining.coordinates import effect_discrepancy
from effect_pretraining.stage2.storage import atomic_json


def make_diagnostic(config, *, kind, seed, budget, regime="K", dose=5000, downstream=False):
    if seed not in config.seeds or budget not in config.demonstration_budgets:
        raise ValueError("Diagnostics preserve the paired seeds and demonstration budgets")
    if kind not in ("calibrated-nominal", "dose") or regime not in ("P", "K", "D"):
        raise ValueError("Unknown diagnostic")
    if dose not in config.numerical_checkpoints:
        raise ValueError("Use an existing required scientific dose checkpoint")
    if kind == "calibrated-nominal" and dose != 5000:
        raise ValueError("Calibrated nominal and earlier-dose diagnostics remain separate")
    return {
        "version": "stage2-optional-v1",
        "kind": kind,
        "seed": seed,
        "budget": budget,
        "regime": "C" if kind == "calibrated-nominal" else regime,
        "dose": dose,
        "downstream": downstream,
        "primary_campaign_changed": False,
    }


def run_diagnostic(context, plan, *, approval):
    import hashlib
    import json

    from effect_pretraining.stage2.acquisition import evaluate_acquisition
    from effect_pretraining.stage2.contracts import Job
    from effect_pretraining.stage2.storage import read_json
    from effect_pretraining.stage2.trainers import fit_job

    expected = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    authorization = context.artifacts / "production_authorization.json"
    if approval != expected or not authorization.exists():
        raise ValueError(
            "Optional diagnostics require a separate reviewed plan and production authorization"
        )
    if read_json(authorization)["lock_sha256"] != context.lock_sha:
        raise ValueError("Diagnostic authorization belongs to another protocol")
    validated = make_diagnostic(
        context.config,
        kind=plan["kind"],
        seed=plan["seed"],
        budget=plan["budget"],
        regime="K" if plan["kind"] == "calibrated-nominal" else plan["regime"],
        dose=plan["dose"],
        downstream=plan["downstream"],
    )
    if validated != plan:
        raise ValueError("Diagnostic manifest changed")
    regime, seed, budget, dose = plan["regime"], plan["seed"], plan["budget"], plan["dose"]
    key = f"optional-{regime}-s{seed}-b{budget}-u{dose}"
    result = {}
    with context.manager.admit(
        key, additional_local_bytes=10 * 1024**3, additional_nas_bytes=4 * 1024**3
    ):
        if regime == "C":
            result["numerical"] = fit_job(
                context, Job(job_id=f"num-C-s{seed}", kind="numerical", regime="C", seed=seed)
            )
        else:
            result["acquisition"] = evaluate_acquisition(
                context,
                Job(job_id=key, kind="acquisition", regime=regime, seed=seed),
                dose=dose,
                output_root=context.artifacts / "diagnostics" / key / "acquisition",
            )
        if plan["downstream"]:
            fit = f"task-{key}"
            result["task"] = fit_job(
                context,
                Job(job_id=fit, kind="task", regime=regime, seed=seed, budget=budget),
                transfer_update=5000 if regime == "C" else dose,
            )
            from effect_pretraining.stage2.evaluation import evaluate_job

            result["evaluation"] = {
                point: evaluate_job(
                    context,
                    Job(
                        job_id=f"optional-eval-{key}-{point}",
                        kind="evaluation",
                        regime=regime,
                        seed=seed,
                        budget=budget,
                        checkpoint=point,
                    ),
                    fit_override=fit,
                )
                for point in ("early", "final")
            }
    atomic_json(context.artifacts / "diagnostics" / key / "result.json", result)
    return result


def features(states, actions):
    return np.c_[np.asarray(states), np.asarray(actions).reshape(len(states), -1)]


def fit_calibration(states, actions, nominal, measured, episode_ids):
    if np.any(np.asarray(episode_ids) >= 400):
        raise ValueError("Calibration may use only numerical TRAIN episodes")
    x = features(states, actions)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    design = np.c_[np.ones(len(x)), (x - mean) / scale]
    # Residual rotation lives in the tangent of R_K^-1 R_D; compose it on prediction.
    target = effect_discrepancy(np.asarray(nominal), np.asarray(measured))
    ridge = np.eye(design.shape[1]) * 1.0
    ridge[0, 0] = 0
    coefficients = np.linalg.solve(design.T @ design + ridge, design.T @ target)
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coefficients": coefficients.tolist(),
        "ridge": 1.0,
        "training_episodes": sorted(set(map(int, episode_ids))),
        "rotation_rule": "R_cal = R_nominal Exp(predicted Log(R_nominal^-1 R_measured))",
    }


def calibrated_effect(model, states, actions, nominal):
    x = features(states, actions)
    residual = np.c_[np.ones(len(x)), (x - model["mean"]) / model["scale"]] @ np.asarray(
        model["coefficients"]
    )
    result = np.asarray(nominal).copy()
    result[:, :3] += residual[:, :3]
    result[:, 3:] = (
        Rotation.from_rotvec(result[:, 3:]) * Rotation.from_rotvec(residual[:, 3:])
    ).as_rotvec()
    return result


def diagnostic_plan(config):
    return {
        "primary_campaign_changed": False,
        "production_training_authorized": False,
        "calibrated_nominal": {
            "regime": "C",
            "fit_source": "TRAIN numerical episodes only; fixed ridge 1.0",
            "heldout": "development and evaluation reported separately, no tuning",
            "same_action_targets": True,
        },
        "dose": {
            "updates": list(config.numerical_checkpoints),
            "acquisition": "same immutable bank at each dose",
            "optional_transfer": (
                "fit_job(..., transfer_update=dose); same ordinary trainer and schedule"
            ),
        },
        "execution": (
            "Separate explicit diagnostic manifest/authorization required; absent from primary DAG"
        ),
    }


def residual_report(training, heldout, output):
    model = fit_calibration(
        training["states"],
        training["actions"],
        training["nominal"],
        training["measured"],
        training["ids"][:, 0],
    )
    result = {"calibration": model, "strata": []}
    for development in (True, False):
        for contact in (False, True):
            mask = (heldout["development"] == development) & (heldout["contact"] == contact)
            if not mask.any():
                result["strata"].append(
                    {
                        "split": "development" if development else "evaluation",
                        "observed_contact": contact,
                        "windows": 0,
                    }
                )
                continue
            nominal, actual = heldout["nominal"][mask], heldout["measured"][mask]
            predicted = calibrated_effect(
                model, heldout["states"][mask], heldout["actions"][mask], nominal
            )
            errors = {
                name: effect_discrepancy(values, actual)
                for name, values in (("nominal", nominal), ("calibrated", predicted))
            }
            result["strata"].append(
                {
                    "split": "development" if development else "evaluation",
                    "observed_contact": contact,
                    "windows": int(mask.sum()),
                    "mse": {
                        name: {
                            "translation": float(np.mean(e[:, :3] ** 2)),
                            "rotation": float(np.mean(e[:, 3:] ** 2)),
                        }
                        for name, e in errors.items()
                    },
                }
            )
    atomic_json(output, result)
    return result
