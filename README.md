# Logo Detection (Custom CNN, PyTorch)

Dual-head CNN (classification + bbox regression) trained from scratch on **LogoDet-3K**, evaluated on 10,000 **LAION-2B-EN** images.

## Structure
```
configs/      # config.yaml - hyperparams & paths
data/         # dataset streaming + transforms
model/        # backbone, heads, LogoDetector
training/     # loss, metrics, Trainer
inference/    # streaming download pipeline + CSV writer
scripts/      # train.py, infer.py, evaluate.py (entry points)
tests/        # pytest unit tests
notebooks/    # experiments.ipynb (Colab training)
outputs/      # checkpoints/ + results/ (gitignored, large files)
```

## Setup
```bash
pip install -r requirements.txt
```

## Train (Colab recommended)
```bash
python scripts/train.py --config configs/config.yaml
```
Or open `notebooks/experiments.ipynb` in Colab (clones repo, installs deps, trains, pushes checkpoint back).

## Run Inference
```bash
python scripts/infer.py --config configs/config.yaml --checkpoint outputs/checkpoints/logo_detector_epoch400.pt
```
Outputs `outputs/results/predictions.csv` with columns: `id, laion_url, logo_detected, confidence_score, bounding_box`.

## Evaluate Results
```bash
python scripts/evaluate.py --csv outputs/results/predictions.csv
```

## Results
| Metric | Value |
|---|---|
| Images processed | 10,000 |
| Logos detected | 5,400 (54%) |
| Avg confidence | 64.6% |

## Tests
```bash
pytest tests/ -v
```
