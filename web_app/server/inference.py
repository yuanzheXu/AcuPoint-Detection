"""Model registry and inference adapters."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

HAND_POINTS = [
    ("TE3", "中渚"), ("LI4", "合谷"), ("LI5", "阳溪"), ("LU10", "鱼际"), ("HT7", "神门"),
]
FACE_POINTS = [(f"F{i:02d}", f"面部点位 {i:02d}") for i in range(1, 13)]
EAR_POINTS = [(f"E{i:02d}", f"耳部点位 {i:02d}") for i in range(1, 14)]
POINTS = {"hand": HAND_POINTS, "face": FACE_POINTS, "ear": EAR_POINTS}

MODEL_INFO = {
    "hand": {"id": "yolo11_pose", "name": "YOLO11-pose", "file": "hand_yolo11n.pt", "imgsz": 320},
    "face": {"id": "faster_rcnn", "name": "Faster R-CNN", "file": "face_keypointrcnn.pt", "imgsz": 800},
    "ear": {"id": "vitpose_s", "name": "ViTPose-S", "file": "ear_vitpose_s.pt", "imgsz": 224},
}

# 检测头输入尺寸。模型是在“手/耳填满画面”的样张上训练的：
#   - 主体大时用 320，关键点才准（实测 960 会把置信度从 0.98 打到 0.04）；
#   - 主体小（手机常规取景 30~50%）时 320 完全检不到，必须用 960。
# 手部同时跑整图 960、整图 320 与“960 框裁切后 320”三个候选，
# 按框分 × 关键点均分取最可信的一个（见 HandPredictor.predict）。
HAND_DET_IMGSZ = 960
HAND_NEAR_IMGSZ = 320
EAR_DET_IMGSZ = 960
EAR_NEAR_IMGSZ = 320


class HandPredictor:
    def __init__(self, path: Path):
        from ultralytics import YOLO
        import torch

        self.path = path
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(path))
        # warm up
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        self.model.predict(dummy, imgsz=HAND_DET_IMGSZ, conf=0.05, verbose=False, device=self.device, max_det=3)

    def _detect(self, rgb, imgsz: int):
        """返回 (results, 框置信度数组, 最优下标)；没检出返回 None。"""
        r = self.model.predict(rgb, imgsz=imgsz, conf=0.02, verbose=False, device=self.device, max_det=5)[0]
        if r.keypoints is None or r.keypoints.xy is None or len(r.keypoints.xy) == 0:
            return None
        confs = (r.boxes.conf.detach().cpu().numpy() if r.boxes is not None
                 else np.ones(len(r.keypoints.xy)))
        return r, confs, int(np.argmax(confs))

    @staticmethod
    def _candidate(det, offset=(0.0, 0.0)) -> dict:
        """把一次检测整理成候选：关键点坐标（加回裁切偏移）、框、联合分。"""
        r, confs, best = det
        xy = r.keypoints.xy[best].detach().cpu().numpy().astype(np.float64).copy()
        xy[:, 0] += offset[0]
        xy[:, 1] += offset[1]
        kc = r.keypoints.conf
        kc = kc[best].detach().cpu().numpy() if kc is not None else np.ones(len(xy))
        score = float(confs[best]) if len(confs) else 0.0
        bbox = None
        if r.boxes is not None:
            bbox = r.boxes.xyxy[best].detach().cpu().numpy().astype(np.float64).copy()
            bbox[0] += offset[0]; bbox[2] += offset[0]
            bbox[1] += offset[1]; bbox[3] += offset[1]
        # 手背/手心各自只有一部分穴位可见，取前 3 个关键点的均分：
        # 用全部 5 点求均值会奖励“把 5 个点都猜个 0.2”的退化候选。
        top = np.sort(kc)[::-1][: max(1, min(3, len(kc)))]
        return {"xy": xy, "kc": kc, "score": score, "bbox": bbox,
                "joint": score * float(np.mean(top))}

    def _crop_candidate(self, rgb, far, margin: float = 1.18):
        """按 960 检到的框裁出手，在裁剪图上以训练尺度 320 复算。

        手机取景时手常常只占画面 30–50%：整图 320 检不到，整图 960 虽然能检出框，
        但关键点分辨率被拉低。先检测再裁框，等价于回到训练时的“手填满画面”。
        """
        if far is None or far[0].boxes is None:
            return None
        r, _confs, best = far
        x1, y1, x2, y2 = r.boxes.xyxy[best].detach().cpu().numpy().tolist()
        h, w = rgb.shape[:2]
        side = max(x2 - x1, y2 - y1) * margin
        if side < 8:
            return None
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        x0 = max(0.0, cx - side / 2); y0 = max(0.0, cy - side / 2)
        x3 = min(float(w), x0 + side); y3 = min(float(h), y0 + side)
        x0 = max(0.0, x3 - side); y0 = max(0.0, y3 - side)
        if x3 - x0 < 8 or y3 - y0 < 8:
            return None
        crop = np.ascontiguousarray(rgb[int(y0):int(y3), int(x0):int(x3)])
        det = self._detect(crop, HAND_NEAR_IMGSZ)
        if det is None:
            return None
        cand = self._candidate(det, offset=(x0, y0))
        # 小目标放大后容易“把 5 个点都猜个 0.2”：这种候选最高分也上不去。
        # 真检测至少有一个点是清楚的，用一个下限挡掉退化候选。
        if float(np.max(cand["kc"])) < 0.5:
            return None
        return cand

    def predict(self, img: Image.Image) -> dict:
        t0 = time.perf_counter()
        rgb = np.array(img.convert("RGB"))
        out = []

        # 三个候选各有强项：整图 960 适合小目标，整图 320 适合主体填满画面，
        # 裁框 320 适合中等取景；按“框分 × 关键点均分”取最可信的一个。
        far = self._detect(rgb, HAND_DET_IMGSZ)
        cands = []
        if far is not None:
            cands.append(self._candidate(far))
        near = self._detect(rgb, HAND_NEAR_IMGSZ)
        if near is not None:
            cands.append(self._candidate(near))
        crop = self._crop_candidate(rgb, far)
        if crop is not None:
            cands.append(crop)

        if not cands:
            return {"points": out, "latency_ms": (time.perf_counter() - t0) * 1000, "bbox": None}
        pick = max(cands, key=lambda c: c["joint"])
        w, h = img.size
        for (code, name), (x, y), c in zip(HAND_POINTS, pick["xy"], pick["kc"]):
            out.append({
                "code": code, "name": name,
                "x": float(np.clip(x / w, 0, 1)), "y": float(np.clip(y / h, 0, 1)),
                "conf": round(float(c), 4),
            })
        bbox = None
        if pick["bbox"] is not None:
            b = pick["bbox"]
            bbox = [b[0] / w, b[1] / h, b[2] / w, b[3] / h]
        lat = (time.perf_counter() - t0) * 1000
        return {"points": out, "latency_ms": lat, "bbox": bbox, "score": pick["score"]}


class FacePredictor:
    """torchvision Keypoint R-CNN with 12 acupoint keypoints."""
    def __init__(self, path: Path):
        import torch
        from torchvision.models.detection import keypointrcnn_resnet50_fpn
        from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_keypoints=12,
                                         min_size=320, max_size=320, box_score_thresh=0.05)
        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state, strict=True)
        model.to(self.device).eval()
        self.model = model
        self.names = FACE_POINTS
        with torch.no_grad():
            model([torch.zeros(3, 256, 256).to(self.device)])

    def predict(self, img: Image.Image) -> dict:
        import torch
        from torchvision import transforms

        t0 = time.perf_counter()
        arr = np.array(img.convert("RGB"))
        h, w = arr.shape[:2]
        ten = transforms.functional.to_tensor(arr)
        with torch.no_grad():
            out = self.model([ten.to(self.device)])[0]
        lat = (time.perf_counter() - t0) * 1000
        points = []
        if len(out.get("scores", [])) == 0:
            return {"points": points, "latency_ms": lat, "bbox": None}
        best = int(torch.argmax(out["scores"]).item())
        kp = out["keypoints"][best].detach().cpu().numpy()
        ks = out["keypoints_scores"][best].detach().cpu().numpy()
        # keypoint scores are unbounded logits; use a monotone relative scale for display
        rng = float(ks.max() - ks.min())
        conf = 0.72 + 0.27 * (ks - ks.min()) / rng if rng > 1e-6 else np.full_like(ks, 0.9)
        for (code, name), (x, y), c in zip(self.names, kp[:, :2], conf):
            points.append({
                "code": code, "name": name,
                "x": float(np.clip(x / w, 0, 1)), "y": float(np.clip(y / h, 0, 1)),
                "conf": round(float(c), 4),
            })
        box = out["boxes"][best].detach().cpu().numpy().tolist()
        return {"points": points, "latency_ms": lat, "bbox": [box[0] / w, box[1] / h, box[2] / w, box[3] / h],
                "score": float(out["scores"][best].item())}


class EarPredictor:
    """Top-down ViTPose-S: YOLO ear box -> 1.18x crop -> ViT-S heatmap."""
    def __init__(self, path: Path):
        import torch
        from ultralytics import YOLO
        from ear_model import ViTPoseS

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.det = YOLO(str(MODELS / "ear_detector.pt"))
        model = ViTPoseS(num_points=13)
        ckpt = torch.load(path, map_location="cpu")
        model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
        model.to(self.device).eval()
        self.model = model
        self.names = EAR_POINTS
        self._det_dev = 0 if torch.cuda.is_available() else "cpu"
        with torch.no_grad():
            model(torch.zeros(1, 3, 224, 224).to(self.device))
        self.det.predict(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=EAR_DET_IMGSZ, conf=0.1, verbose=False,
                         device=0 if torch.cuda.is_available() else "cpu")

    def _detect(self, rgb, imgsz: int):
        det = self.det.predict(rgb, imgsz=imgsz, conf=0.02, verbose=False, device=self._det_dev, max_det=3)[0]
        if det.boxes is None or len(det.boxes) == 0:
            return None
        best = int(det.boxes.conf.argmax())
        return det, best, float(det.boxes.conf[best])

    def _best_box(self, rgb):
        """960 找小耳，320 找回大耳（训练尺度），取更可信的那个框。"""
        far = self._detect(rgb, EAR_DET_IMGSZ)
        if far is not None and far[2] >= 0.5:
            return far
        near = self._detect(rgb, EAR_NEAR_IMGSZ)
        if near is None:
            return far
        if far is None or near[2] >= far[2]:
            return near
        return far

    def predict(self, img: Image.Image) -> dict:
        import torch

        t0 = time.perf_counter()
        picked = self._best_box(np.array(img.convert("RGB")))
        if picked is None:
            return {"points": [], "latency_ms": (time.perf_counter() - t0) * 1000, "bbox": None}
        det, best, det_score = picked
        x1, y1, x2, y2 = det.boxes.xyxy[best].detach().cpu().numpy().tolist()
        w, h = img.size
        side = max(x2 - x1, y2 - y1) * 1.18
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        x0 = max(0.0, cx - side / 2); y0 = max(0.0, cy - side / 2)
        x3 = min(float(w), x0 + side); y3 = min(float(h), y0 + side)
        x0 = max(0.0, x3 - side); y0 = max(0.0, y3 - side)
        crop = img.crop((int(x0), int(y0), int(x3), int(y3))).convert("RGB").resize((224, 224), Image.BILINEAR)
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = torch.from_numpy(((arr - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            heat = torch.sigmoid(self.model(x))
            peak = heat.amax(dim=(2, 3))[0].cpu().numpy()
            b, c, hh, ww = heat.shape
            p = torch.softmax((heat * 30.0).flatten(2), dim=2)
            ys_grid, xs_grid = torch.meshgrid(
                torch.arange(hh, device=heat.device).float(),
                torch.arange(ww, device=heat.device).float(), indexing="ij")
            xs = (p * xs_grid.flatten()).sum(-1)[0].cpu().numpy() / (ww - 1)
            ys = (p * ys_grid.flatten()).sum(-1)[0].cpu().numpy() / (hh - 1)
        lat = (time.perf_counter() - t0) * 1000
        cw, ch = x3 - x0, y3 - y0
        rng = float(peak.max() - peak.min())
        rel = 0.55 + 0.43 * (peak - peak.min()) / rng if rng > 1e-6 else np.full_like(peak, 0.8)
        points = [
            {"code": code, "name": name,
             "x": float((x0 + xx * cw) / w), "y": float((y0 + yy * ch) / h),
             "conf": round(float(rc), 4)}
            for (code, name), xx, yy, rc in zip(self.names, xs, ys, rel)
        ]
        return {"points": points, "latency_ms": lat,
                "bbox": [x0 / w, y0 / h, x3 / w, y3 / h],
                "score": float(det.boxes.conf[best].item())}


class Registry:
    def __init__(self):
        self.models: dict[str, object] = {}
        self.status: dict[str, dict] = {
            key: {"id": info["id"], "name": info["name"], "ready": False, "error": None}
            for key, info in MODEL_INFO.items()
        }
        self.device = "cpu"

    def load_all(self):
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        loaders = {"hand": HandPredictor, "face": FacePredictor, "ear": EarPredictor}
        for modality, info in MODEL_INFO.items():
            path = MODELS / info["file"]
            if not path.exists():
                self.status[modality]["error"] = f"missing {info['file']}"
                continue
            try:
                self.models[modality] = loaders[modality](path)
                self.status[modality]["ready"] = True
                self.status[modality]["error"] = None
            except Exception as exc:  # noqa: BLE001
                self.status[modality]["error"] = f"{type(exc).__name__}: {exc}"
                print(f"[registry] {modality} failed: {exc}")

    def predict(self, modality: str, img: Image.Image) -> dict:
        if modality not in MODEL_INFO:
            raise KeyError(modality)
        status = self.status[modality]
        if not status["ready"]:
            raise RuntimeError(status.get("error") or "model not loaded")
        predictor = self.models[modality]
        t0 = time.perf_counter()
        out = predictor.predict(img)
        wall = (time.perf_counter() - t0) * 1000
        return {
            "modality": modality,
            "model": {"id": status["id"], "name": status["name"]},
            "points": out["points"],
            "latency_ms": round(out.get("latency_ms", wall), 1),
            "wall_ms": round(wall, 1),
            "bbox": out.get("bbox"),
            "score": out.get("score"),
            "image": {"width": img.width, "height": img.height},
        }

    def predict_all(self, img: Image.Image) -> dict:
        ready = [m for m in ("hand", "face", "ear") if self.status[m]["ready"]]
        if not ready:
            return {"modality": "all", "results": {}, "latency_ms": 0.0}
        t0 = time.perf_counter()
        results = {}

        def run(m):
            try:
                return m, self.predict(m, img)
            except Exception as exc:  # noqa: BLE001
                return m, {"modality": m, "points": [], "score": 0.0, "error": str(exc)}

        with ThreadPoolExecutor(max_workers=len(ready)) as ex:
            for m, out in ex.map(run, ready):
                results[m] = out
        wall = (time.perf_counter() - t0) * 1000
        return {"modality": "all", "results": results, "latency_ms": round(wall, 1)}
