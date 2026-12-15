# Baseline hyperparameter tuning & 3-seed reference (J1.4)

Run exclusively on a **single T4 GPU** (Colab/Kaggle, `precision: 16-mixed`) once `scripts/train.py` (B1.2), `LitVideoClassifier` (B1.3), and the profiling callback (B1.4) are merged.

## Protocol

1. **Step 1 — Validation sweep (LR × `batch_size`, `seed=42`):**
   Select the best `(lr, batch_size)` strictly by **`val/f1`** (never inspect the test set during tuning).

   ```bash
   uv run python scripts/train.py -m experiment=e0_baseline_sweep
   ```

   Grid (6 runs):
   - `model.lr ∈ {1e-4, 3e-4, 1e-3}`
   - `data.batch_size ∈ {16, 32}` (must be kept fixed across all subsequent LoRA runs if changed from `32`)

2. **Step 2 — Lock winning hyperparameters:**
   Save the winning `lr` and `batch_size` into `configs/model/opt_head_only.yaml` and `configs/experiment/e0_baseline.yaml`.

3. **Step 3 — 3 control seeds (`seed ∈ {42, 43, 44}`):**
   Run 3 seeds on the **same shared split** (`data.seed=42` is pinned in `e0_baseline_seeds.yaml` so `splits/splits.json` is never overwritten and all runs evaluate on identical val/test sets).

   ```bash
   uv run python scripts/train.py -m experiment=e0_baseline_seeds
   ```

---

## Step 1: Validation sweep results (T4, `16-mixed`, `seed=42`)

| `lr` | `batch_size` | `val/loss` | `val/acc` | `val/f1` | Epoch time (s) | `peak_vram_mb` | W&B run |
|---:|---:|---:|---:|---:|---:|---:|---|
| `1e-4` | 16 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `3e-4` | 16 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `1e-3` | 16 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `1e-4` | 32 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `3e-4` | 32 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `1e-3` | 32 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

**Selected configuration:** `lr = _TBD_`, `batch_size = _TBD_` (highest `val/f1`).

---

## Step 2: 3-seed baseline reference (T4, `16-mixed`, shared `splits/splits.json`)

| Seed | `val/acc` | `val/f1` | `test/acc` | `test/f1` | Epoch time (s) | `samples/sec` | `peak_vram_mb` | W&B run |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| 43 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| 44 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Mean ± std** | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | — |
