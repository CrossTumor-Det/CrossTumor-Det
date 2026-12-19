# CrossTumor-Det

Official implementation of *CrossTumor-Det: Foreground-Consistent Domain Generalization for Cross-Dataset Brain Tumor Detection*.

CrossTumor-Det trains a single-class brain tumor detector from scratch on one MRI dataset and evaluates cross-dataset transfer to another without accessing any target-domain images during training. **B2F** trains on Br35H and tests on Figshare; **F2B** reverses the direction. Source validation selects `best.pt`, and optional second-half EMA weight averaging is available via `scripts/build_swa.py`.

## Repository layout and environment

- `crosstumor/`: training loop (`trainer.py`), imaging-style domain randomization helpers (`dr.py`), equivariant model wrapper (`model.py`), and foreground consistency regularization (`fgc.py`). All DR and FGC modules are used only during training and incur zero inference overhead.
- `ultralytics/`: bundled Ultralytics 8.3.223 with `SPDConv`, `CSPOmniKernel`, `OmniKernel`, and `SDFFResidual` defined in `ultralytics/nn/modules/crosstumor.py`.
- `configs/`: model definitions (`configs/crosstumor_det.yaml` using `SPDConv` + `CSPOmniKernel`, and the compact `configs/crosstumor_det_sdff.yaml` variant using `SDFFResidual`), dataset configs (`br35h.yaml`, `figshare.yaml`), default training protocol (`protocol_default.yaml`), and benchmark experiment suites in `experiments/` (`b2f_main.yaml`, `f2b_main.yaml`, `b2f_ablations.yaml`, `f2b_ablations.yaml`).
- `scripts/`: `train.py`, `run_queue.py`, `eval_suite.py`, `build_swa.py`, `plot_froc.py`, `merge_froc_and_plot.py`, `profile_efficiency.py`, `convert_seg_to_det.py`, `make_splits.py`, `leak_audit.py`, and `render_model_figures.py`.
- `splits/`: fixed slice lists (`br35h_{train,val,test}.txt`, `figshare_{train,val,test}.txt`).
- `tests/`: evaluation math (`test_eval_math.py`) and smoke (`test_smoke.py`) tests.

Run commands from the repository root with Python 3.10–3.12 and a CUDA-compatible PyTorch build:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Dataset preparation and splits

Set `DATA` to the directory holding both prepared datasets (class ID `0` = `tumor`, matching the image paths in `splits/*.txt`):

| Directory under `$DATA` | Source | Train | Val | Test |
| :--- | :--- | ---: | ---: | ---: |
| `br35h-simple` | Br35H (`Br35H-Mask-RCNN` subset, Hamada 2020) | 500 | 201 | 201 (same as val) |
| `BrainTumor_detection` | Figshare (Cheng 2017, polygon segmentation export) | 2,144 | 612 | 308 |

The original Figshare `.mat` release includes per-slice `cjdata.PID` across 233 patients, whereas the public segmentation export omits patient metadata and Br35H provides no patient IDs, so all splits are slice-level. Convert polygon annotations to tight bounding boxes (dropping boxes smaller than 4 px at 512 px reference) and run the 64-bit difference-hash (`dHash`, a perceptual-hash family method) near-duplicate check:

```bash
DATA="$PWD/datasets"
python scripts/convert_seg_to_det.py \
  --src "$DATA/BrainTumor_detection/labels_seg" \
  --dst "$DATA/BrainTumor_detection/labels" --min-px 4 --imgsz 512

python scripts/leak_audit.py \
  --a splits/br35h_train.txt --root-a "$DATA/br35h-simple" \
  --b splits/figshare_test.txt --root-b "$DATA/BrainTumor_detection" --thr 4

python scripts/leak_audit.py \
  --a splits/figshare_train.txt --root-a "$DATA/BrainTumor_detection" \
  --b splits/br35h_val.txt --root-b "$DATA/br35h-simple" --thr 4
```

## Training

Update `path` in `configs/br35h.yaml` and `configs/figshare.yaml` to your local dataset locations. All runs train from scratch (`pretrained=False`) with deterministic settings (`deterministic=True`). Pass `--model configs/crosstumor_det.yaml` for the `SPDConv` + `CSPOmniKernel` neck, or `--model configs/crosstumor_det_sdff.yaml` for the compact `SDFFResidual` variant. Append `--dry-run` to inspect resolved arguments before launching.

**Br35H -> Figshare:**

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/train.py \
  --model configs/crosstumor_det_sdff.yaml \
  --data configs/br35h.yaml --target-data configs/figshare.yaml --eval-target \
  --direction B2F --config-name crosstumor_det --seed 0 --device 0 \
  --epochs 150 --nbs 16 --close-mosaic 15 --save-period 10 --multi-scale --no-eval-rect \
  --dr-mode v2 --dr-d4-p 1.0 --dr-contrast-min 0.4 --dr-contrast-max 1.8 --dr-gin-p 0.3 \
  --fgc-variant v2 --fgc-weight 0.3 --fgc-strong-det-weight 0.5 \
  --fgc-d4-equiv --fgc-bg-topk 32 --fgc-bg-weight 1.0
```

**Figshare -> Br35H:**

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/train.py \
  --model configs/crosstumor_det_sdff.yaml \
  --data configs/figshare.yaml --target-data configs/br35h.yaml --eval-target \
  --direction F2B --config-name crosstumor_det --seed 0 --device 0 \
  --epochs 100 --nbs 64 --close-mosaic 10 --save-period 10 --multi-scale --no-eval-rect \
  --dr-mode v2 --dr-d4-p 1.0 --dr-contrast-min 0.4 --dr-contrast-max 1.8 --dr-gin-p 0.3 \
  --fgc-variant v2 --fgc-weight 0.3 --fgc-strong-det-weight 0.5 \
  --fgc-d4-equiv --fgc-bg-topk 32 --fgc-bg-weight 1.0
```

For the matched `YOLO11n` baseline, replace the model/DR/FGC flags with `--model yolo11n.yaml --no-dr --fgc-mode none`. Use `--batch 8` on 12 GB GPUs (gradient accumulation preserves `nbs`). Repeat across `--seed 0 1 2 3 4` for five-seed evaluation, or launch queued suites via `run_queue.py`:

```bash
python scripts/run_queue.py --suite configs/experiments/b2f_main.yaml \
  --data-root "$DATA" --runs-root runs --device 0 --eval-target
python scripts/run_queue.py --suite configs/experiments/f2b_main.yaml \
  --data-root "$DATA" --runs-root runs --device 0 --eval-target
```

## Evaluation and profiling

Evaluate saved `best.pt` checkpoints (or optionally add `--swa` after running `scripts/build_swa.py`) and profile inference efficiency:

```bash
python scripts/eval_suite.py --runs-root runs --data-root "$DATA" \
  --out-dir results_eval --baseline yolo11n --ours crosstumor_det
python scripts/profile_efficiency.py --device 0 --precision fp32 --out-dir results_profile
```

`eval_suite.py` exports `eval_results.json`, summary CSV tables (`table_main_core.csv`, `table_samedomain.csv`, `table_ablation.csv`, `table_clinical.csv`, `table_sizestrat.csv`, `froc_curves.csv`, `stats_tests.csv`), and LaTeX table fragments (`tables_generated.tex`).

## Tests

```bash
python tests/test_eval_math.py
python tests/test_smoke.py --device cpu
python tests/test_smoke.py --device 0 --full
```
