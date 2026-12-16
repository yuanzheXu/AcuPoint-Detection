"""Split the synthetic dataset and train a 5-keypoint YOLO-pose model."""
import os
import shutil
import random
from pathlib import Path

ROOT = Path(r"Y:/acupoint_rl")
DATA = ROOT / "data" / "synth"
random.seed(0)

imgs = sorted((DATA / "images").glob("*.png"))
lbls = {p.stem for p in (DATA / "labels").glob("*.txt")}
imgs = [p for p in imgs if p.stem in lbls]
random.shuffle(imgs)
nval = max(1, int(len(imgs) * 0.2))
val = imgs[:nval]
train = imgs[nval:]

for split, items in [("train", train), ("val", val)]:
    for sub in ("images", "labels"):
        d = DATA / split / sub
        d.mkdir(parents=True, exist_ok=True)
    for p in items:
        shutil.copyfile(p, DATA / split / "images" / p.name)
        shutil.copyfile(DATA / "labels" / (p.stem + ".txt"), DATA / split / "labels" / (p.stem + ".txt"))

if __name__ == '__main__':
    yaml = DATA / "data.yaml"
    yaml.write_text(
        "path: %s\n" % DATA.as_posix() +
        "train: train/images\nval: val/images\n" +
        "kpt_shape: [5, 3]\n" +
        "names:\n  0: head\n")
    print("dataset:", len(train), "train /", len(val), "val")
    print(yaml.read_text())

    from ultralytics import YOLO
    model = YOLO("yolo11n-pose.pt")
    model.train(data=str(yaml), epochs=60, imgsz=320, batch=16, device=0, workers=0,
                project=str(ROOT / "runs" / "acupoint_yolo"), name="v1",
                exist_ok=True, verbose=True)
    model.save(str(ROOT / "runs" / "acupoint_yolo" / "best_acupoint.pt"))
    print("saved best_acupoint.pt")
