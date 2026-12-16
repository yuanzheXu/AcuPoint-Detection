"""Run the deployed detectors on a rendered image (uses D:/acupoint_web venv).
Usage: python detect_render.py <image> <face|hand|ear> <out.json>
"""
import sys
import json
sys.path.insert(0, r"D:/acupoint_web/server")
from PIL import Image
from inference import HandPredictor, FacePredictor, EarPredictor, MODELS

img_path, kind, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
img = Image.open(img_path)
if kind == "face":
    p = FacePredictor(MODELS / "face_keypointrcnn.pt")
elif kind == "hand":
    p = HandPredictor(MODELS / "hand_yolo11n.pt")
else:
    p = EarPredictor(MODELS / "ear_vitpose_s.pt")
r = p.predict(img)
json.dump({"points": r["points"], "score": r.get("score"), "latency_ms": r.get("latency_ms"), "bbox": r.get("bbox")},
          open(out_path, "w"), indent=1)
print("detected", len(r["points"]), "score", r.get("score"))
