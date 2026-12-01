"""Check the mask scorer after the frozen cross-dataset run using a reference detector."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .localization import matched_counts
from .penn_fudan import mask_boxes
from .run_kitti import read, sha, write


def run(args):
    import torch
    from ultralytics import YOLO

    digest = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
    if sha(args.weights) != digest:
        raise ValueError("Unexpected reference weights")
    hashes = read(args.frozen / "image_hashes.json")
    masks = read(args.frozen / "mask_hashes.json")
    if set(hashes) != set(masks) or not (args.frozen / "summary.json").is_file():
        raise ValueError("Complete the frozen assessment first")
    model = YOLO(str(args.weights), task="detect")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = []
    added = {tuple(s.split()) for s in (args.data / "added-object-list.txt").read_text().splitlines()
             if s.strip() and not s.startswith("#")}
    seen = set()
    for name, image_hash in sorted(hashes.items()):
        im = args.data / "PNGImages" / (name + ".png")
        mask = args.data / "PedMasks" / (name + "_mask.png")
        if sha(im) != image_hash or sha(mask) != masks[name]:
            raise ValueError(f"Input changed: {name}")
        gt = mask_boxes(mask)
        with Image.open(im) as picture:
            w, h = picture.size
        annotation = (args.data / "Annotation" / (name + ".txt")).read_text()
        count = int(re.search(r"Objects with ground truth\s*:\s*(\d+)", annotation).group(1))
        if count != len(gt):
            raise ValueError(f"Text and mask counts differ: {name}")
        for index in range(1, count + 1):
            if (im.name, str(index)) in added:
                seen.add((im.name, str(index)))
        obs = model.predict(source=str(im), imgsz=640, conf=.25, iou=.7, classes=[0], max_det=300,
                            device="cpu", save=False, verbose=False)[0].boxes.xyxy.cpu().numpy()
        obs = obs / [w, h, w, h]
        tp, fn = matched_counts(obs, np.ones(len(obs), int), gt, np.ones(len(gt), int))
        rows.append({"image": name, "people": count, "tp": int(tp.sum()), "fn": int(fn.sum()),
                     "fp": len(obs) - int(tp.sum())})
    if seen != added:
        raise ValueError("Additional-object list references unknown mask IDs")
    totals = {k: sum(row[k] for row in rows) for k in ("people", "tp", "fn", "fp")}
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "per_image.json", rows)
    write(args.output / "summary.json", {"scope": "Post hoc scorer sensitivity check using COCO YOLOv8n",
          "weights_sha256": digest, "images": len(rows), "added_objects": len(seen), **totals,
          "recall": totals["tp"] / totals["people"], "precision": totals["tp"] / (totals["tp"] + totals["fp"]),
          "per_image_sha256": sha(args.output / "per_image.json")})
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "frozen", "weights", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(parser.parse_args())
