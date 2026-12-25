# How much data augmentation helps pet breed classification?

With 5% of the training data, horizontal flips raised ResNet18 accuracy from **58.10% to 60.78%**. With the full training set, the same transformation changed accuracy by just **−0.08 percentage points**.

[Full report (PDF)](report/report.pdf) · [Read on GitHub](report/report.md) · [Summary data](results/summary.csv) · [Training code](src/train.py)

![Change in accuracy across augmentation methods and training set sizes](report/figures/fig2_gain_heatmap.png)

## Experiment design

We ran 236 PyTorch experiments on [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) across 37 breeds. We compared pretrained ResNet18 and ResNet50 with a small CNN trained from scratch. ResNet18 and SmallCNN cover the main grid. ResNet50 serves as a smaller transfer learning check.

We varied training data availability, augmentation strength and training budget. Each model was evaluated on clean images and eight transformed test conditions. The report also covers BatchNorm recalibration, paired bootstrap intervals and Grad-CAM visualizations.

## What changed as more data became available?

Mean clean test accuracy for ResNet18. Each column averages the available seeds independently. The 5% comparison uses five seeds per setting.

| Training fraction | No augmentation | Horizontal flip | Difference (percentage points) |
|---:|---:|---:|---:|
| 5% | 58.10% | 60.78% | +2.68 |
| 10% | 67.97% | 69.95% | +1.98 |
| 25% | 80.50% | 81.77% | +1.26 |
| 100% | 88.45% | 88.37% | −0.08 |

Training time also mattered. On the full dataset, SmallCNN trained with flips, crops and brightness changes trailed the baseline after 30 epochs. At 60 epochs it reached 53.8% versus 52.9% for the baseline. See the [training budget comparison](report/figures/fig10_epoch_budget.png).

## Check the results locally

Run from the repository root with Python 3. The check uses only the standard library and the included [run records](results/runs.jsonl). It validates unique run IDs, sample counts, means and standard deviations, then prints the comparison above.

```bash
python scripts/check_results.py
```

## Reproduce the study

For analysis and tests, install the dependencies in a virtual environment with Python 3.10+.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.analyze
```

For full retraining, use **a fresh working copy**. The runner skips IDs already in results/runs.jsonl. The following Windows PowerShell commands preserve the published results under a separate name so training can produce new checkpoints. Setup targets CUDA 12.4. The final PDF export uses Microsoft Edge.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
Rename-Item results results_published
powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1
```

The main grid has a 330-minute time budget. Adjust it in [run_all.ps1](scripts/run_all.ps1) for slower hardware. If interrupted, resume with the last command alone. The dataset and checkpoints are excluded from Git. Grad-CAM, paired statistics and BatchNorm recalibration require trained checkpoints.

## Contributors

Ömer Zeyveli · Ebrar Naci Hocagil · Yusuf Bayrak · Mustafa Atıf

Team project for Introduction to Deep Learning, December 2026.
