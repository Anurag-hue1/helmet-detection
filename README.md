# Helmet Detection System

Real-time helmet / no-helmet detection using YOLOv8, served with FastAPI and a Streamlit dashboard.

## Status
Work in progress (Day 1: setup)

## Planned
- [ ] Train YOLOv8 on helmet dataset
- [ ] FastAPI inference endpoint
- [ ] Streamlit dashboard with violation logging
- [ ] Docker + deployment on Hugging Face Spaces

## Dataset
Source: Roboflow Universe (juhee-lee/helmet-uayxo, v8, CC BY 4.0)
Classes: helmet, non-helmet
Split by source image (augmented copies never leak across splits)
Train: 6,651 images | Valid: 855 images | Test: 837 images