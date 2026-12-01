"""Evaluate the frozen per-class KITTI correction on Penn-Fudan pedestrian masks."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from .localization import Detections, matched_counts, predict
from .run_kitti import PROTOCOL, read, sha, write


def mask_boxes(path):
    with Image.open(path) as im:
        mask = np.asarray(im)
    if mask.ndim != 2:
        raise ValueError("Expected a single-channel instance-ID mask")
    boxes = []
    for value in np.unique(mask):
        if value != 0:
            yy, xx = np.where(mask == value)
            boxes.append([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1])
    h, w = mask.shape
    return np.asarray(boxes, float).reshape(-1, 4) / [w, h, w, h]


def run(args):
    proto = read(PROTOCOL)["vision"]
    model_path = args.kitti_result / "correction_model.json"
    seal = read(args.kitti_result / "prediction_seal.json")
    if (seal["decoder"] != "per_class" or seal["model_sha256"] != sha(model_path)
            or sha(args.detector_run / "models/VIT_detector.pt") != proto["detector_sha256"]):
        raise ValueError("Frozen detector or correction head mismatch")
    config = read(model_path)
    head = {k: np.asarray(config[k]) for k in ("mean", "std", "intercept", "coef", "training_pairs")}
    risk, gain = np.asarray(config["risk"]), np.asarray(config["gain"])
    sys.path.insert(0, str((args.detector_source / "src").resolve()))
    import torch
    from abc_localization import pipeline
    from abc_localization.data import image_rgb
    from abc_localization.detection import decode
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    state = pipeline.load_checkpoint(args.detector_run / "models/VIT_detector.pt")
    w, h = proto["input_pixels"]
    model = pipeline.make_detector("VIT", 3, w, h, None)
    model.load_state_dict(state["best"], strict=True)
    model.eval().requires_grad_(False)

    def detect(path):
        rgb, _ = image_rgb(path, w, h)
        with torch.inference_mode():
            x = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()[None] / 255
            output = model(x)
            boxes = decode(output).numpy().reshape(-1, 4).astype(float) / [w, h, w, h]
            probs = output[..., 4:].float().sigmoid().numpy().reshape(-1, 3)
        return Detections(boxes.clip(0, 1), probs)

    dataset = read(args.detector_run / "data/dataset.json")["samples"]
    historical = {r["image_sha256"] for r in dataset}
    by_id = {r["id"]: r for r in dataset}
    roster = read(args.kitti_result / "roster.json")
    parity = []
    for item in sorted(roster["head"], key=lambda r: r["id"])[:3]:
        row = by_id[item["id"]]
        image = (args.kitti_images / (row["id"] + ".png") if args.kitti_images else Path(row["image"]))
        cache = args.cache / (row["id"] + ".npz")
        if sha(image) != row["image_sha256"] or sha(cache) != item["proposal_sha256"]:
            raise ValueError("Parity input identity mismatch")
        got = detect(image)
        with np.load(cache, allow_pickle=False) as baseline:
            expected = (baseline["boxes"] / [w, h, w, h]).clip(0, 1)
            box_error = float(np.max(np.abs(got.boxes - expected)))
            probability_error = float(np.max(np.abs(got.probabilities - baseline["probabilities"])))
        if max(box_error, probability_error) > 0.001:
            raise ValueError(f"CPU detector parity failed for {row['id']}: {box_error}, {probability_error}")
        parity.append({"id": row["id"], "max_normalized_box_error": box_error, "max_score_error": probability_error})
    files = sorted((args.penn / "PNGImages").glob("*.png"))
    if len(files) != 170:
        raise ValueError("Incomplete Penn-Fudan image set")
    hashes = {p.stem: sha(p) for p in files}
    if historical.intersection(hashes.values()) or len(set(hashes.values())) != len(files):
        raise ValueError("Duplicate imagery in external cohort")
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "predictions.jsonl.gz"
    with gzip.open(output, "xt", encoding="utf-8") as out:
        for img in files:
            p = detect(img).labelled("per_class").shortlist(proto["score_floor"], proto["pre_nms_top_per_class"])
            arms, _ = predict(p, head, risk, gain, proto)
            detections = {}
            for name, (boxes, classes, conf, _) in arms.items():
                ped = classes == 1
                detections[name] = np.column_stack((boxes[ped], conf[ped])).tolist()
            out.write(json.dumps({"id": img.stem, "arms": detections}, separators=(",", ":")) + "\n")
    source_digests = {p.name: sha(p) for p in (args.detector_source / "src/abc_localization").glob("*.py")}
    write(args.output / "image_hashes.json", hashes)
    stamp = {"prediction_sha256": sha(output), "model_sha256": sha(model_path), "detector_sha256": proto["detector_sha256"],
             "protocol_sha256": sha(PROTOCOL.with_name("vision_amendment.json")), "parity": parity,
             "image_roster_sha256": sha(args.output / "image_hashes.json"), "detector_source_sha256": source_digests}
    write(args.output / "prediction_seal.json", stamp)
    results = {name: {"images": 0, "pedestrians": 0, "tp": 0, "fn": 0, "fp": 0} for name in proto["arms"]}
    mask_hashes = {}
    with gzip.open(output, "rt", encoding="utf-8") as rows:
        for img, line in zip(files, rows, strict=True):
            stored = json.loads(line)
            if img.stem != stored["id"]:
                raise ValueError("Prediction roster mismatch")
            path = args.penn / "PedMasks" / (img.stem + "_mask.png")
            mask_hashes[img.stem] = sha(path)
            gt = mask_boxes(path)
            for name, ds in stored["arms"].items():
                boxes = np.asarray(ds, float).reshape(-1, 5)[:, :4]
                tp, fn = matched_counts(boxes, np.ones(len(boxes), int), gt, np.ones(len(gt), int))
                out = results[name]
                out["images"] += 1
                out["pedestrians"] += len(gt)
                out["tp"] += int(tp.sum())
                out["fn"] += int(fn.sum())
                out["fp"] += len(boxes) - int(tp.sum())
    for values in results.values():
        values["recall"] = values["tp"] / values["pedestrians"]
        count = values["tp"] + values["fp"]
        values["precision"] = values["tp"] / count if count else None
    if sha(output) != stamp["prediction_sha256"]:
        raise ValueError("Predictions changed during scoring")
    write(args.output / "mask_hashes.json", mask_hashes)
    write(args.output / "summary.json", {"arms": results, "metric": "one-to-one pedestrian boxes at IoU >= 0.5",
                                        "comparison_kitti_images": len(historical), "identical_image_hashes": 0,
                                        "mask_roster_sha256": sha(args.output / "mask_hashes.json"), **stamp})
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("penn", "cache", "detector-source", "detector-run", "kitti-result", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--kitti-images", type=Path, help="Relocated KITTI images for the three hash-checked parity inputs")
    run(p.parse_args())
