# Helmet Detection System

Real-time helmet / no-helmet detection using YOLOv8, served with FastAPI and a Streamlit dashboard.

## Status
Model trained and evaluated. Building the API and dashboard.

## Progress
- [x] Train YOLOv8 on helmet dataset
- [ ] FastAPI inference endpoint
- [ ] Streamlit dashboard with violation logging
- [ ] Docker + deployment on Hugging Face Spaces

## Dataset
- Source: Roboflow Universe (juhee-lee/helmet-uayxo, v8, CC BY 4.0)
- Classes: helmet, non-helmet
- Split by source image, so augmented copies never leak across splits
- Train: 6,651 images | Valid: 855 images | Test: 837 images
## Results (test set, 837 images, 1,173 instances)
| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|-----------|--------|--------|-----------|
| all | 0.923 | 0.867 | 0.914 | 0.678 |
| helmet | 0.874 | 0.797 | 0.855 | 0.589 |
| non-helmet | 0.972 | 0.937 | 0.973 | 0.767 |

Model: YOLOv8n (3.1M params), 40 epochs, 416x416. Test set includes augmented
variants (rotations, cutouts), so figures are conservative.

![confusion matrix](results/confusion_matrix.png)