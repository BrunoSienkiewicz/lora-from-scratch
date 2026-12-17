"""Generate splits/splits.json and docs/split_report.md from the real data (B1.1, ticket 03).

Usage: uv run python scripts/make_splits.py [key=value ...]   (OmegaConf overrides, e.g. seed=7)
"""
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data.datamodule import YouTubeDataModule  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(argv):
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs/data/youtube.yaml"),
                          OmegaConf.from_dotlist(argv))
    dm = YouTubeDataModule(cfg)
    dm.prepare_data()
    dm.setup()
    s = json.loads(Path(cfg.splits_path).read_text())
    c, names = s["counts"], s["classes"]
    sup = sum(s["supplements"].values())
    rows = ["| Class | Unique after dedup | Train natural | Train supplemented | Train total | Val | Test |",
            "|---|---|---|---|---|---|---|"]
    for i, n in enumerate(names):
        rows.append(f"| {n} | {c['unique'][i]} | {c['train_natural'][i]} | "
                    f"{c['train'][i] - c['train_natural'][i]} | {c['train'][i]} | "
                    f"{c['val'][i]} | {c['test'][i]} |")
    total = sum(c["train"])
    out = (f"# Split report (seed {s['seed']}, {', '.join(cfg.countries)})\n\n" + "\n".join(rows) +
           f"\n\nSupplemented share of train: {sup}/{total} = {sup / total:.1%}. "
           "Val and test contain only natural unique videos.\n")
    (ROOT / "docs/split_report.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
