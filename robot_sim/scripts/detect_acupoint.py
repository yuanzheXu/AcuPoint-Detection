"""Run the synthetic-trained acupoint keypoint model on an image.
Usage: python detect_acupoint.py <image> <out.json>
"""
import sys
import json
from ultralytics import YOLO

NAMES = ["Yintang", "TaiyangL", "TaiyangR", "JingmingL", "JingmingR"]
img, out = sys.argv[1], sys.argv[2]
m = YOLO(r"Y:/acupoint_rl/runs/acupoint_yolo/v1/weights/best.pt")
r = m.predict(img, imgsz=320, conf=0.1, verbose=False)[0]
pts = []
if r.keypoints is not None and len(r.keypoints.xy):
    xy = r.keypoints.xy[0].cpu().numpy()
    kc = r.keypoints.conf[0].cpu().numpy() if r.keypoints.conf is not None else [1.0] * 5
    h, w = r.orig_shape
    for i, (x, y) in enumerate(xy):
        pts.append({"code": NAMES[i] if i < len(NAMES) else "K%d" % i,
                    "x": float(x) / w, "y": float(y) / h, "conf": float(kc[i])})
json.dump({"points": pts}, open(out, "w"), indent=1)
print("detected", len(pts))
