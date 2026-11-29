"""Run the separate Stage 2 CLI through the pinned existing uv environment."""

import json
import os
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = json.loads((root / "resolved_environment.json").read_text())["runtime_paths"]
    runtime = root / ".runtime/stage2"
    dependencies = runtime / "dependencies"
    dependencies.mkdir(parents=True, exist_ok=True)
    for name, target in {
        "lerobot": Path(paths["lerobot_source"]),
        "libero": Path(paths["libero_source"]) / "libero",
    }.items():
        link = dependencies / name
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    config = runtime / "libero_config"
    config.mkdir(exist_ok=True)
    libero = Path(paths["libero_source"]) / "libero/libero"
    (config / "config.yaml").write_text(
        "\n".join(
            f"{name}: {value}"
            for name, value in {
                "benchmark_root": libero,
                "bddl_files": libero / "bddl_files",
                "init_states": libero / "init_files",
                "datasets": libero.parent / "datasets",
                "assets": libero / "assets",
            }.items()
        )
        + "\n"
    )
    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=f"{root / 'src'}:{dependencies}",
        LIBERO_CONFIG_PATH=str(config),
        MUJOCO_GL="osmesa",
        LD_LIBRARY_PATH=paths["osmesa_library_dir"],
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        MPLBACKEND="Agg",
        STAGE2_PROJECT_ROOT=str(root),
    )
    import sys

    os.execvpe(
        "uv",
        [
            "uv",
            "run",
            "--no-project",
            "--no-config",
            paths["python"],
            "-m",
            "effect_pretraining.stage2",
            *sys.argv[1:],
        ],
        environment,
    )


if __name__ == "__main__":
    main()
