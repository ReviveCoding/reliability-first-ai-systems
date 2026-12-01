"""Evaluate a frozen KITTI-trained detector, proposal correction and NMS on development drives."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .localization import Detections, fit_head, fit_risk, matched_counts, overlaps, predict

PROTOCOL = Path(__file__).with_name("protocol.json")
NATIVE_SHA = "2ff539411f26e67ccd575b31661d68cd4ddbce643c18681cff7fcc2815d5a8b7"
VALIDATOR_SHA = "775c88627a0f9e969e45ffee60fc8e9dcb1d05ae03a5947436c492ff3286da53"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def split_rows(rows):
    abc = [r for r in rows if r["split"] == "ABC_FIT"]
    evaluation = [r for r in rows if r["split"] == "EDGE_FIT"]
    drives = sorted({r["group"] for r in abc}, key=lambda g: hashlib.sha256(
        ("rfas-kitti-20261201:" + g).encode()).digest())
    test_groups = {r["group"] for r in evaluation}
    detector_groups = {r["group"] for r in rows if r["split"] in {"DET_FIT", "DET_TUNE"}}
    if len(drives) != 20 or len(test_groups) != 20 or set(drives) & test_groups or detector_groups & test_groups:
        raise ValueError("Unexpected drive overlap or incomplete population")
    roles = {"head": [r for r in abc if r["group"] in drives[:12]],
             "risk": [r for r in abc if r["group"] in drives[12:]], "evaluation": evaluation}
    ids = [r["id"] for roster in roles.values() for r in roster]
    if len(set(ids)) != len(ids) or not all(i.isdigit() and len(i) == 6 for i in ids):
        raise ValueError("Invalid or duplicate KITTI IDs")
    return roles


def raw_proposals(path, expected, protocol):
    if sha(path) != expected:
        raise ValueError(f"Proposal identity mismatch for {path.name}")
    with np.load(path, allow_pickle=False) as data:
        w, h = protocol["input_pixels"]
        boxes = data["boxes"].astype(float) / [w, h, w, h]
        probabilities = data["probabilities"].astype(float)
    if (boxes.shape != (1920, 4) or probabilities.shape != (1920, 3)
            or not np.isfinite(boxes).all() or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
            or np.any(boxes[:, :2] > boxes[:, 2:])):
        raise ValueError(f"Invalid cached detections for {path.name}")
    return Detections(boxes.clip(0, 1), probabilities)


def training_truth(data_root, row, expected):
    path = data_root / row["labels"]
    if sha(path) != expected[row["id"]]:
        raise ValueError(f"Development annotation identity mismatch: {row['id']}")
    objects = read(path)["objects"]
    size = [row["width"], row["height"]] * 2
    boxes = np.asarray([o["box"] for o in objects], dtype=float).reshape(-1, 4) / size
    classes = np.asarray([o["class_id"] for o in objects], dtype=int)
    return boxes, classes


def native_truth(raw, row, names):
    boxes, cls = [], []
    for line in raw.decode("utf-8").splitlines():
        fields = line.split()
        if fields and fields[0] in names:
            boxes.append([float(v) for v in fields[4:8]])
            cls.append(names.index(fields[0]))
    size = [row["width"], row["height"]] * 2
    return np.asarray(boxes, float).reshape(-1, 4) / size, np.asarray(cls, dtype=int)


def native_lines(rows, sample, names):
    scale = np.asarray([sample["width"], sample["height"]] * 2)
    lines = []
    for det in rows:
        box = " ".join(f"{v:.8f}" for v in np.asarray(det[:4]) * scale)
        lines.append(f"{names[int(det[4])]} -1 -1 -10 {box} -1 -1 -1 -1000 -1000 -1000 -10 {det[5]:.10f}\n")
    return "".join(lines)


def run(args):
    proto = read(PROTOCOL)["vision"]
    data_file = args.detector_run / "data/dataset.json"
    training_receipt = args.detector_run / "models/run.json"
    detector = args.detector_run / "models/VIT_detector.pt"
    inventory = read(args.cache_receipt)
    expected_model = proto["detector_sha256"]
    if {sha(detector), inventory["checkpoint_sha256"], read(training_receipt)["stages"]["VIT_detector"]["checkpoint_sha256"]} != {expected_model}:
        raise ValueError("Detector identity mismatch")
    if sha(data_file) != proto["dataset_sha256"] or sha(args.native_evaluator) != NATIVE_SHA or sha(args.validator_receipt) != VALIDATOR_SHA:
        raise ValueError("Unexpected dataset or native evaluator identity")
    source_data = read(data_file)
    names = proto["class_order"]
    if source_data["classes"] != names:
        raise ValueError("Class mapping mismatch")
    roles = split_rows(source_data["samples"])
    cache = {Path(k.replace("\\", "/")).stem: v for k, v in inventory["files"].items()}
    labels = read(training_receipt)["identity"]["data"]["non_test_labels"]
    args.output.mkdir(parents=True, exist_ok=False)

    def raw(row):
        return raw_proposals(args.cache / (row["id"] + ".npz"), cache[row["id"]], proto).labelled(args.decoder)

    def shortlist(r):
        return r.shortlist(proto["score_floor"], proto["pre_nms_top_per_class"])

    def train_rows(role):
        for row in roles[role]:
            yield shortlist(raw(row)), *training_truth(data_file.parent, row, labels)

    roster = {role: [{"id": r["id"], "drive": r["group"], "proposal_sha256": cache[r["id"]]}
                     for r in rows] for role, rows in roles.items()}
    write(args.output / "roster.json", roster)
    head = fit_head(train_rows("head"), proto["ridge"], proto["fit_match_iou"], proto["edge_clip_fraction"])
    risk, gain, counts = fit_risk(train_rows("risk"), head, proto)
    model_file = args.output / "correction_model.json"
    write(model_file, {**{k: v.tolist() for k, v in head.items()}, "risk": risk.tolist(),
                       "gain": gain.tolist(), "risk_cell_counts": counts.tolist()})
    print("Frozen correction heads and risk estimates", flush=True)
    file = args.output / "predictions.jsonl.gz"
    arm_names = proto["arms"]
    action_counts = Counter()
    with gzip.open(file, "xt", encoding="utf-8") as predictions:
        for row in roles["evaluation"]:
            p = shortlist(raw(row))
            detections, actions = predict(p, head, risk, gain, proto)
            action_counts.update(map(int, actions))
            result = {}
            for name, (boxes, classes, scores, ids) in detections.items():
                result[name] = np.column_stack([boxes, classes, scores, ids]).tolist()
            predictions.write(json.dumps({"id": row["id"], "arms": result}, separators=(",", ":")) + "\n")
    vote = {"prediction_sha256": sha(file), "model_sha256": sha(model_file), "roster_sha256": sha(args.output / "roster.json"),
            "protocol_sha256": sha(PROTOCOL), "amendment_sha256": sha(PROTOCOL.with_name("vision_amendment.json")),
            "decoder": args.decoder, "cache_receipt_sha256": sha(args.cache_receipt),
            "detector_sha256": expected_model, "dataset_sha256": sha(data_file),
            "native_evaluator_sha256": NATIVE_SHA, "native_validator_receipt_sha256": VALIDATOR_SHA}
    write(args.output / "prediction_seal.json", vote)
    print("Sealed predictions before reading evaluation annotations", flush=True)
    metrics = {name: np.zeros((2, 3), dtype=int) for name in arm_names}
    coverage = {k: np.zeros((2, 3), dtype=int) for k in ("all_1920", "score_floor", "shortlist")}
    denom = np.zeros(3, dtype=int)
    native, label_hashes, by_drive = {}, {}, {}
    changed_survivors = 0
    with tempfile.TemporaryDirectory(prefix="rf-kitti-") as temp, gzip.open(file, "rt", encoding="utf-8") as predictions:
        base = Path(temp)
        truth_dir = base / "gt"
        truth_dir.mkdir()
        for name in arm_names:
            (base / name).mkdir()
        id_file = base / "ids.txt"
        id_file.write_text("".join(r["id"] + "\n" for r in roles["evaluation"]), encoding="ascii")
        for row, line in zip(roles["evaluation"], predictions, strict=True):
            stored = json.loads(line)
            iid = row["id"]
            if stored["id"] != iid:
                raise ValueError("Candidate and evaluation IDs diverged")
            raw_text = (args.native_gt / (iid + ".txt")).read_bytes()
            label_hashes[iid] = hashlib.sha256(raw_text).hexdigest()
            (truth_dir / (iid + ".txt")).write_bytes(raw_text)
            gt, gt_cls = native_truth(raw_text, row, names)
            converted, converted_cls = training_truth(data_file.parent, row, labels)
            # Original KITTI pixel endpoints may extend beyond the image; compare clipped projections.
            if not np.array_equal(gt_cls, converted_cls) or not np.allclose(gt.clip(0, 1), converted.clip(0, 1), atol=.006):
                raise ValueError(f"Native/converted target disagreement for {iid}")
            denom += np.bincount(gt_cls, minlength=3)
            raw_det = raw(row)
            selected = shortlist(raw_det)
            above = raw_det.confidence >= proto["score_floor"]
            for stage, boxes, classes in (("all_1920", raw_det.boxes, raw_det.classes),
                                         ("score_floor", raw_det.boxes[above], raw_det.classes[above]),
                                         ("shortlist", selected.boxes, selected.classes)):
                best = overlaps(boxes, classes, gt, gt_cls).max(axis=0, initial=0.0)
                for j, threshold in enumerate((.5, .7)):
                    coverage[stage][j] += np.bincount(gt_cls[best >= threshold], minlength=3)
            arm_ids = {}
            drive = by_drive.setdefault(row["group"], {k:[0, 0] for k in arm_names})
            for name in arm_names:
                det = np.asarray(stored["arms"][name], float).reshape(-1, 7)
                (base / name / (iid + ".txt")).write_text(native_lines(det, row, names), encoding="ascii")
                tp, fn = matched_counts(det[:, :4], det[:, 4].astype(int), gt, gt_cls)
                metrics[name] += np.array([tp, fn])
                drive[name][0] += int(tp.sum())
                drive[name][1] += int(fn.sum())
                arm_ids[name] = set(det[:, 6])
            changed_survivors += arm_ids["allocator_fixed_survivors"] != arm_ids["allocator_rerun_nms"]
        for name in arm_names:
            path = args.output / (name + "_native.json")
            subprocess.run([str(args.native_evaluator.resolve()), str(truth_dir), str(base / name),
                            str(id_file), str(path.resolve())], check=True, timeout=300, capture_output=True)
            result = read(path)["classes"]
            native[name] = {c: {diff: result[c][diff]["AP_R40"] for diff in ("Easy", "Moderate", "Hard")}
                            for c in names}
    if sha(file) != vote["prediction_sha256"] or any(np.any(v.sum(axis=0) != denom) for v in metrics.values()):
        raise ValueError("Prediction seal or denominator check failed")
    write(args.output / "native_gt_hashes.json", label_hashes)
    write(args.output / "per_drive_counts.json", by_drive)
    summary = {"roles": {role: {"images": len(rows), "drives": len({r["group"] for r in rows})}
                         for role, rows in roles.items()}, "class_order": names, "target_counts": denom.tolist(),
               "head_training_pairs": head["training_pairs"].tolist(), "action_counts": dict(action_counts),
               "images_with_changed_survivors": changed_survivors,
               "coverage_hits_at_iou_50_70": {k: v.tolist() for k, v in coverage.items()},
               "tp_fn_at_iou50": {k:v.tolist() for k,v in metrics.items()}, "official_ap_r40": native,
               "native_gt_hashes_sha256": sha(args.output / "native_gt_hashes.json"), **vote}
    write(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("detector-run", "cache", "cache-receipt", "native-gt", "native-evaluator", "validator-receipt", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--decoder", required=True, choices=("argmax", "per_class"))
    run(parser.parse_args())
