"""Manuscript-v5.6 contracts, independent of the expired preliminary campaign."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

REFERENCE = "a3d3ebad05a3a6a05793c6863634cf5b6c15fa01"
SEEDS = (11001, 12002, 13003, 14004, 15005, 16006)


class Stage2Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal["stage2-v1"] = "stage2-v1"
    reference_commit: Literal[REFERENCE] = REFERENCE
    seeds: tuple[int, ...] = SEEDS
    tasks: Literal[10] = 10
    demonstration_budgets: tuple[int, int] = (10, 40)
    validation_demonstrations: Literal[5] = 5
    episodes: Literal[500] = 500
    retained_steps: Literal[200] = 200
    collection_seed: int = 1942026
    demonstration_seed: int = 1972026
    acquisition_seed: int = 1962026
    evaluation_seed: int = 1982026
    numerical_updates: Literal[5000] = 5000
    task_updates: Literal[10000] = 10000
    early_task_updates: Literal[5000] = 5000
    numerical_checkpoints: tuple[int, ...] = (1000, 2500, 5000)
    numerical_batch: Literal[128] = 128
    task_batch: Literal[32] = 32
    numerical_microbatch: int = 16
    task_microbatch: int = 8
    horizon: Literal[16] = 16
    state_dim: Literal[8] = 8
    action_dim: Literal[7] = 7
    effect_dim: Literal[6] = 6
    mask_probability: Literal[0.2] = 0.2
    translation_tolerance_m: Literal[0.01] = 0.01
    rotation_tolerance_degrees: Literal[5] = 5
    reset_start: Literal[20] = 20
    reset_count: Literal[30] = 30
    rollout_actions: Literal[300] = 300
    warmup_actions: Literal[10] = 10
    actions_per_replan: Literal[4] = 4
    flow_steps: Literal[10] = 10
    acquisition_snapshots_per_category: int = 16
    snapshot_offsets: tuple[int, ...] = (0, 32, 64, 96, 128, 160)
    checkpoint_interval: int = 250
    setup_cap: int = 240
    setup_arrival_tolerance_m: float = 0.01
    warmup_fraction: float = 0.1

    @model_validator(mode="after")
    def validate_fixed_design(self):
        if self.seeds != SEEDS or self.demonstration_budgets != (10, 40):
            raise ValueError("The six fresh seeds and nested demonstration budgets are frozen")
        if self.numerical_checkpoints != (1000, 2500, 5000):
            raise ValueError("Required numerical dose checkpoints are fixed")
        if (
            self.numerical_batch % self.numerical_microbatch
            or self.task_batch % self.task_microbatch
        ):
            raise ValueError("Microbatches must preserve the fixed effective batch")
        if self.warmup_fraction != 0.1:
            raise ValueError("The established ten-percent warmup proportion is fixed")
        return self


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    job_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    kind: str
    dependencies: tuple[str, ...] = ()
    regime: str | None = None
    seed: int | None = None
    budget: int | None = None
    checkpoint: str | None = None


class Outcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    regime: Literal["P", "K", "D", "S", "E"]
    seed: int
    budget: Literal[10, 40]
    checkpoint: Literal["early", "final"]
    task_id: int = Field(ge=0, lt=10)
    reset_index: int = Field(ge=20, le=49)
    status: Literal["valid", "technical_fault"]
    success: bool | None
    actions: int = Field(ge=0, le=300)
    policy_sha256: str
    evaluation_bank_sha256: str
    error: str | None = None

    @model_validator(mode="after")
    def validity(self):
        if (self.status == "valid") != (self.success is not None):
            raise ValueError("Technical faults must never become task failures")
        return self


class DiagnosticOutcome(Outcome):
    regime: Literal["C"]
