# Evaluation report

Dataset: `data\benchmark` - 50 real, 50 fake files. Threshold 0.5. Videos: 8 frames, mean aggregation.

| Model | N | Accuracy | Precision | Recall | F1 | False-pos. rate | ROC-AUC |
|---|---|---|---|---|---|---|---|
| ViT Deepfake Detector v2 (prithivMLmods) | 100 | 47.0% | 28.6% | 4.0% | 0.070 | 10.0% | 0.552 |
| ViT Deepfake vs Real (dima806) | 100 | 45.0% | 47.3% | 86.0% | 0.610 | 96.0% | 0.405 |
| DFDC-tuned linear probe (trained in this repo) | 100 | 89.0% | 91.5% | 86.0% | 0.887 | 8.0% | 0.952 |

## ROC curves
![ROC](roc.png)

## ViT Deepfake Detector v2 (prithivMLmods)
![confusion](confusion_1.png)
![failures](failures_1.png)

## ViT Deepfake vs Real (dima806)
![confusion](confusion_2.png)
![failures](failures_2.png)

## DFDC-tuned linear probe (trained in this repo)
![confusion](confusion_3.png)
![failures](failures_3.png)

## Observations
_Write what you notice in the failure galleries: compression, lighting, profile faces, low resolution, generator type..._