# Best models (seed-mean PCK@0.05)

- **Hand (strict cross-session)**: YOLO11-pose — PCK@0.05 0.4916 (seed 1, NME 0.1960); top-3: YOLO11-pose 0.4916, YOLOv8-pose 0.4674, Swin-T 0.3298
- **Face**: Faster R-CNN — PCK@0.05 0.8267 (seed 0, NME 0.0577); top-3: Faster R-CNN 0.8267, Hourglass 0.8003, Swin-T 0.7950
- **Ear**: ViTPose-S — PCK@0.05 0.9383 (seed 2, NME 0.0230); top-3: ViTPose-S 0.9383, Swin-T 0.9237, ConvNeXtV2-T 0.9048
- **Hand (frame-group, reference)**: Swin-T — PCK@0.05 0.9814 (seed 2, NME 0.0184); top-3: Swin-T 0.9814, ConvNeXtV2-T 0.9802, ViTPose-S 0.9705
