"""Hydra entrypoint: one training run, or a series with -m (B1.2).

Examples (from the repo root):
    uv run python scripts/train.py experiment=e0_baseline              # baseline on T4
    uv run python scripts/train.py -m experiment=e0_baseline_sweep     # LR x batch_size sweep
    uv run python scripts/train.py -m experiment=e0_baseline_seeds     # 3 control seeds
    uv run python scripts/train.py trainer=debug_cpu logger.mode=disabled   # CPU smoke test

Outputs (checkpoint, confusion matrix, results.json, W&B files) go to Hydra's output dir:
outputs/<date>/<time>/ (multirun: multirun/<date>/<time>/<job>/).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from training.pipeline import train


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> float:
    result = train(cfg, output_dir=HydraConfig.get().runtime.output_dir)
    summary = {k: v for k, v in result["metrics"].items() if k.startswith(("val/", "test/"))}
    print(json.dumps({**summary, **result["cost"], "best_ckpt": result["best_ckpt"]}, indent=1))
    return float(result["metrics"].get("val/f1", float("nan")))


if __name__ == "__main__":
    main()
