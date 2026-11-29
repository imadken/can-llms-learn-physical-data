"""Native checkpoint-format validation from existing weights; never train a new policy."""

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from effect_pretraining.native_flow import load_native_policy
from effect_pretraining.profiling import optimizer_for, prepare_baseline
from effect_pretraining.stage2.checkpoints import (
    CheckpointMetadata,
    parameter_digest,
    restore_resumable,
    restore_scientific,
    save_resumable,
    save_scientific,
)
from effect_pretraining.stage2.storage import atomic_json, digest
from effect_pretraining.training import numerical_model


def optimizer_digest(value) -> str:
    h = hashlib.sha256()
    for index, state in sorted(value["state"].items()):
        h.update(str(index).encode())
        tensors = {name: item for name, item in state.items() if isinstance(item, torch.Tensor)}
        h.update(parameter_digest(tensors).encode())
    h.update(json.dumps(value["param_groups"], sort_keys=True).encode())
    return h.hexdigest()


def validate_native_formats(root: Path, output: Path, *, multimodal: bool = False) -> dict:
    if output.exists():
        raise FileExistsError("Do not overwrite native correctness evidence")
    paths = json.loads((root / "resolved_environment.json").read_text())["runtime_paths"]
    artifacts = root / "artifacts/stage1-v2-20261121"
    source = artifacts / (
        "checkpoints/S_303_u5000.pt" if multimodal else "checkpoints/P_101_u1000.pt"
    )
    scratch = (
        root
        / "artifacts/stage2-storage"
        / ("native-validation-multimodal" if multimodal else "native-validation")
    )
    scratch.mkdir(parents=True, exist_ok=True)
    if any(scratch.iterdir()):
        raise FileExistsError("Existing engineering checkpoint files require recovery")
    source_sha = digest(source)
    with np.load(artifacts / "training_arrays.npz", allow_pickle=False) as data:
        state = torch.tensor(data["states"][:1])
        effect = torch.tensor(data["nominal_z"][:1])
    noise = torch.randn(1, 16, 32, generator=torch.Generator().manual_seed(2982026))
    masked = torch.tensor([False])
    if multimodal:
        from effect_pretraining.coordinates import NumericalCoordinates
        from effect_pretraining.deployment import generate_ordinary
        from effect_pretraining.training_data import DemonstrationSampler

        coordinates = NumericalCoordinates.model_validate(
            json.loads((artifacts / "numerical_interface.json").read_text())["coordinates"]
        )
        sampler = DemonstrationSampler(
            root / "audit/demonstration_split_manifest.json", coordinates
        )
        batch = sampler.sample(303, 1, 1)
        sampler.close()
        batch.pop("action")
        batch.pop("window_ids")

    def factory():
        if multimodal:
            return (
                prepare_baseline(
                    load_native_policy(Path(paths["checkpoint"]), Path(paths["vlm_assets"]))
                )
                .cpu()
                .eval()
            )
        return numerical_model(paths, artifacts, 101).cpu().eval()

    def infer(policy):
        return (
            generate_ordinary(policy, batch, noise)
            if multimodal
            else policy.generate(state, effect, masked, noise)
        )

    model = factory()
    legacy = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    expected_keys = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(legacy["trainable"]) != expected_keys:
        raise ValueError("Legacy native checkpoint key coverage mismatch")
    model.load_state_dict(legacy["trainable"], strict=False)
    optimizer = optimizer_for(model)
    optimizer.load_state_dict(legacy["optimizer"])
    before_parameters = parameter_digest(dict(model.named_parameters()))
    before_optimizer = optimizer_digest(optimizer.state_dict())
    with torch.no_grad():
        before_output = infer(model)
    metadata = CheckpointMetadata(
        job_id="engineering-native-storage",
        architecture="Ordinary-SmolVLA" if multimodal else "NumericalFlow-SmolVLA",
        base_checkpoint={
            "path": paths["checkpoint"],
            "sha256": json.loads((root / "resolved_environment.json").read_text())["model"][
                "weight_sha256"
            ],
        },
        configuration={"horizon": 16, "state_dim": 8, "action_dim": 7, "warmup_fraction": 0.1},
        provenance={
            "source": str(source),
            "source_sha256": source_sha,
            "scope": "existing Stage 1 weights; storage-format test only",
        },
        update=5000 if multimodal else 1000,
        total_updates=5000 if multimodal else 1000,
    )
    scientific = save_scientific(scratch / "scientific.pt", model, metadata)
    resumable = save_resumable(scratch / "resumable.pt", model, optimizer, metadata)
    del model, optimizer, legacy
    gc.collect()
    reconstructed = factory()
    restore_scientific(Path(scientific["path"]), reconstructed, metadata)
    if parameter_digest(dict(reconstructed.named_parameters())) != before_parameters:
        raise ValueError("Native scientific reconstruction changed parameters")
    with torch.no_grad():
        scientific_output = infer(reconstructed)
    restored_optimizer = optimizer_for(reconstructed)
    restore_resumable(Path(resumable["path"]), reconstructed, restored_optimizer, metadata)
    with torch.no_grad():
        resume_output = infer(reconstructed)
    if not torch.equal(before_output, scientific_output) or not torch.equal(
        before_output, resume_output
    ):
        raise ValueError("Native fixed-input/noise inference is not bit-identical")
    if optimizer_digest(restored_optimizer.state_dict()) != before_optimizer:
        raise ValueError("Native optimizer restoration changed state")
    result = {
        "status": "passed",
        "architecture": metadata.architecture,
        "native_trainable_parameter_keys": len(expected_keys),
        "parameter_digest": before_parameters,
        "optimizer_digest": before_optimizer,
        "original_parameter_precision_preserved": True,
        "scientific_checkpoint_bytes": scientific["bytes"],
        "resumable_checkpoint_bytes": resumable["bytes"],
        "scientific_checkpoint_sha256": scientific["sha256"],
        "resumable_checkpoint_sha256": resumable["sha256"],
        "fixed_input_noise_output_bit_identical": True,
        "inference_shape": list(before_output.shape),
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": source_sha,
        "native_optimizer_updates": 0,
        "production_experiments_launched": 0,
        "device": "cpu",
        "disposable_format_copies_removed_after_verification": True,
    }
    del reconstructed, restored_optimizer
    gc.collect()
    atomic_json(output, result)
    # Existing verified Stage 1 source retains every parameter/moment. These are only
    # disposable format copies, containing no new training result or unique evidence.
    Path(scientific["path"]).unlink()
    Path(resumable["path"]).unlink()
    return result
