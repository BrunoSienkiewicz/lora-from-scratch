"""Hydra entrypoint: evaluate a checkpoint on the test split, confusion matrix in W&B (B1.5).

Use the same config overrides as the training run, plus the checkpoint it printed:
    uv run python scripts/eval.py experiment=e0_baseline ckpt_path=outputs/.../checkpoints/best-....ckpt

Writes confusion_matrix.{json,png} and test_predictions.pt (logits, labels) to Hydra's output dir.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from training.pipeline import evaluate


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    if not cfg.get("ckpt_path"):
        raise SystemExit("Pass the checkpoint to evaluate: ckpt_path=<path to .ckpt>")
    result = evaluate(cfg, ckpt_path=cfg.ckpt_path, output_dir=HydraConfig.get().runtime.output_dir)
    print(json.dumps(result["metrics"], indent=1))
    print(f"Confusion matrix: {result['output_dir']}/confusion_matrix.png")


if __name__ == "__main__":
    main()
