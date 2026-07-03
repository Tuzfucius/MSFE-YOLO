# 400 Image Reflective Vest Subset Report

## Summary

This directory contains a 400-image YOLOv8 single-class reflective vest detection subset sampled from `reflective_vest_yolov8_merged`. All retained objects use class `0 reflective_vest`.

## Usage

Run training from this dataset directory with the relative-path config:

```bash
yolo detect train data=data.yaml model=yolov8n.pt
```

## Sampling Settings

- Total images: 400
- Split ratio: train:val:test = 6:2:2
- Random seed: 20260702
- Documents and config files contain no machine-specific absolute paths.

## Split Statistics

| split | images | labels | boxes |
|---|---:|---:|---:|
| train | 240 | 240 | 512 |
| val | 80 | 80 | 156 |
| test | 80 | 80 | 197 |
