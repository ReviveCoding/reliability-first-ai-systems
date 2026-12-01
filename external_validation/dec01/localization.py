"""Observable box correction and the KITTI transfer study's matching measures."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.box_allocator_dp_v13 import allocate_dp

DIRECTIONS = np.array([-1, -1, 1, 1])


def iou(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(high - low, 0).prod(axis=2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b - inter, 1e-12)


@dataclass
class Detections:
    boxes: np.ndarray
    probabilities: np.ndarray
    label_override: np.ndarray | None = None

    @property
    def classes(self):
        return self.probabilities.argmax(axis=1) if self.label_override is None else self.label_override

    @property
    def confidence(self):
        return self.probabilities[np.arange(len(self.boxes)), self.classes]

    @property
    def scale(self):
        return np.tile(self.boxes[:, 2:] - self.boxes[:, :2], (1, 2))

    def features(self):
        wh = self.scale[:, :2]
        center = (self.boxes[:, :2] + self.boxes[:, 2:]) / 2
        return np.column_stack((self.probabilities, np.eye(3)[self.classes], wh, center,
                                wh.prod(axis=1), self.confidence ** 2))

    def labelled(self, decoder):
        if decoder == 'argmax':
            return self
        if decoder != 'per_class':
            raise ValueError(f'Unknown decoder: {decoder}')
        labels = np.tile(np.arange(3), len(self.boxes))
        return Detections(np.repeat(self.boxes, 3, axis=0), np.repeat(self.probabilities, 3, axis=0), labels)

    def shortlist(self, floor, per_class):
        selected = np.zeros(len(self.boxes), dtype=bool)
        order = np.argsort(-self.confidence, kind="stable")
        for cls in range(3):
            candidates = order[(self.confidence[order] >= floor) & (self.classes[order] == cls)]
            selected[candidates[:per_class]] = True
        index = order[selected[order]]
        return Detections(self.boxes[index], self.probabilities[index], self.classes[index])


def overlaps(boxes, cls, gt_boxes, gt_cls):
    return iou(boxes, gt_boxes) * (cls[:, None] == gt_cls[None, :])


def best_iou(boxes, cls, gt_boxes, gt_cls):
    return overlaps(boxes, cls, gt_boxes, gt_cls).max(axis=1, initial=0.0)


def nms(boxes, candidates, threshold, cap):
    # shortlist order is stable descending detector confidence.
    suppression = (iou(boxes, boxes) > threshold) & (candidates.classes[:, None] == candidates.classes)
    keep = []
    active = np.ones(len(boxes), dtype=bool)
    for idx in range(len(boxes)):
        if active[idx]:
            keep.append(idx)
            active &= ~suppression[idx]
            if len(keep) == cap:
                break
    return np.asarray(keep, dtype=int)


def fit_head(trials, regularization, min_iou, clip):
    features, targets, exposures = [], [], np.zeros(3, dtype=int)
    for proposals, gt_boxes, gt_cls in trials:
        if not len(gt_boxes):
            continue
        scores = overlaps(proposals.boxes, proposals.classes, gt_boxes, gt_cls)
        indices = scores.max(axis=1) >= min_iou
        if not indices.any():
            continue
        truth = gt_boxes[scores.argmax(axis=1)[indices]]
        residual = (truth - proposals.boxes[indices]) / np.maximum(proposals.scale[indices], 1e-9)
        features.append(proposals.features()[indices])
        targets.append(residual.clip(-clip, clip))
        exposures += np.bincount(proposals.classes[indices], minlength=3)
    if not features:
        raise ValueError(f"Insufficient matched training proposals by class: {exposures}")
    x, y = np.vstack(features), np.vstack(targets)
    target = np.column_stack(((y * DIRECTIONS).mean(axis=1), y))
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd < 1e-8] = 1.0
    z = (x - mu) / sd
    intercept = target.mean(axis=0)
    coef = np.linalg.solve(z.T @ z + regularization * np.eye(z.shape[1]), z.T @ (target - intercept))
    return dict(mean=mu, std=sd, intercept=intercept, coef=coef, training_pairs=exposures)


def corrected_boxes(p, head, clip):
    y = ((p.features() - head["mean"]) / head["std"]) @ head["coef"] + head["intercept"]
    y = y.clip(-clip, clip)
    scalar = (p.boxes + y[:, :1] * DIRECTIONS * p.scale).clip(0, 1)
    edge = (p.boxes + y[:, 1:] * p.scale).clip(0, 1)
    unsupported = np.asarray(head["training_pairs"])[p.classes] == 0
    scalar[unsupported] = p.boxes[unsupported]
    edge[unsupported] = p.boxes[unsupported]
    return scalar, edge


def cell_ids(p):
    return p.classes * 4 + np.searchsorted([0.2, 0.5, 0.8], p.confidence, side="right")


def fit_risk(trials, head, protocol):
    count = np.zeros(12, dtype=int)
    failures = np.zeros((12, len(protocol["actions"])))
    gain_sum = np.zeros_like(failures)
    for p, gt, classes in trials:
        scalar, edge = corrected_boxes(p, head, protocol["edge_clip_fraction"])
        ref = best_iou(scalar, p.classes, gt, classes)
        cells = cell_ids(p)
        np.add.at(count, cells, 1)
        for a, weight in enumerate(protocol["actions"][1:], 1):
            val = best_iou(scalar + weight * (edge - scalar), p.classes, gt, classes)
            np.add.at(failures[:, a], cells, (ref >= 0.5) & (val < 0.5))
            np.add.at(gain_sum[:, a], cells, val - ref)
    risk = (failures + 1.0) / (count[:, None] + 2.0)
    risk[:, 0] = 0
    gain = gain_sum / np.maximum(count[:, None], 1)
    return risk, gain, count


def predict(p, head, risk, gain, protocol):
    scalar, edge = corrected_boxes(p, head, protocol["edge_clip_fraction"])
    cells = cell_ids(p)
    actions = allocate_dp(risk[cells][None], gain[cells][None], protocol["image_budget"],
                          bins=protocol["dp_bins"])[0]
    weights = np.asarray(protocol["actions"])[actions, None]
    adaptive = scalar + weights * (edge - scalar)
    threshold, cap = protocol["nms_iou"], protocol["max_detections"]
    baseline = nms(p.boxes, p, threshold, cap)
    arms = {}
    for name, boxes, keep in (
        ("detector", p.boxes, baseline), ("scalar", scalar, nms(scalar, p, threshold, cap)),
        ("per_edge", edge, nms(edge, p, threshold, cap)),
        ("allocator_fixed_survivors", adaptive, baseline),
        ("allocator_rerun_nms", adaptive, nms(adaptive, p, threshold, cap)),
    ):
        arms[name] = (boxes[keep], p.classes[keep], p.confidence[keep], keep)
    return arms, actions


def matched_counts(boxes, classes, gt_boxes, gt_classes, threshold=0.5):
    matrix = overlaps(boxes, classes, gt_boxes, gt_classes)
    hits = np.zeros(len(gt_boxes), dtype=bool)
    for values in matrix:
        available = np.where(hits, -1.0, values)
        if len(available) and available.max() >= threshold:
            hits[available.argmax()] = True
    return np.bincount(gt_classes[hits], minlength=3), np.bincount(gt_classes[~hits], minlength=3)
