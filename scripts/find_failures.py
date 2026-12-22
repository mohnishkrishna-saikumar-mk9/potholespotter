"""Find the test images where the model goes most wrong, and save them with boxes drawn (SPEC 5.3).

A "failure" is either:
- a MISS (false negative): real damage with no matching prediction, or
- a FALSE ALARM (false positive): a prediction with no matching real damage.
Matching rule, the same idea mAP uses: same class and IoU >= 0.5. Each real box can be matched once.

Drawn image: real boxes GREEN (from the labels), model boxes RED (with confidence).

    python find_failures.py --weights best.pt --list india_test.txt --out failures/ --n 20 --conf 0.35
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
SHORT = ["long", "trans", "allig", "pothole"]

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> Box:
    """YOLO's normalised centre/size -> pixel corners."""
    return ((cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h)


def iou(a: Box, b: Box) -> float:
    """Intersection over Union: overlap area / combined area (0 = apart, 1 = identical)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt: list[tuple[int, Box]], pred: list[tuple[int, float, Box]],
          iou_thr: float = 0.5) -> tuple[list[int], list[int], list[int]]:
    """Greedy matching, most confident prediction first.

    Returns (matched_pred_idx, missed_gt_idx, false_alarm_pred_idx).
    """
    used_gt: set[int] = set()
    matched, false_alarms = [], []
    for pi in sorted(range(len(pred)), key=lambda i: -pred[i][1]):
        p_cls, _, p_box = pred[pi]
        best, best_iou = None, iou_thr
        for gi, (g_cls, g_box) in enumerate(gt):
            if gi in used_gt or g_cls != p_cls:
                continue
            v = iou(p_box, g_box)
            if v >= best_iou:
                best, best_iou = gi, v
        if best is None:
            false_alarms.append(pi)
        else:
            used_gt.add(best)
            matched.append(pi)
    missed = [gi for gi in range(len(gt)) if gi not in used_gt]
    return matched, missed, false_alarms


def read_gt(img_path: Path, img_w: int, img_h: int) -> list[tuple[int, Box]]:
    lbl = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    out = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
                out.append((c, yolo_to_xyxy(cx, cy, w, h, img_w, img_h)))
    return out


def pick_failures(rows: list[dict], n: int) -> list[dict]:
    """Half the slots for the worst misses, half for the worst false alarms, no image twice."""
    by_miss = sorted((r for r in rows if r["missed"]), key=lambda r: (-r["missed"], r["image"]))
    by_fa = sorted((r for r in rows if r["false_alarms"]), key=lambda r: (-r["false_alarms"], r["image"]))
    chosen, seen = [], set()
    for pool, quota in ((by_miss, n // 2), (by_fa, n - n // 2)):
        for r in pool:
            if len([c for c in chosen if c["pool"] == id(pool)]) >= quota:
                break
            if r["image"] not in seen:
                seen.add(r["image"])
                chosen.append({**r, "pool": id(pool)})
    for r in chosen:
        r.pop("pool")
    return chosen


def draw(img, gt, pred, missed, false_alarms):
    import cv2
    for gi, (c, b) in enumerate(gt):
        thick = 3 if gi in missed else 1  # missed real damage drawn thicker
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), thick)
        cv2.putText(img, f"GT {SHORT[c]}", (int(b[0]), max(12, int(b[1]) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
    for pi, (c, conf, b) in enumerate(pred):
        thick = 3 if pi in false_alarms else 1
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 230), thick)
        cv2.putText(img, f"{SHORT[c]} {conf:.2f}", (int(b[0]), min(img.shape[0] - 4, int(b[3]) + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 230), 1)
    return img


def find_failures(weights: Path, image_list: Path, out: Path, n: int = 20, conf: float = 0.35,
                  device: str | None = None) -> list[dict]:
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(weights))
    images = [Path(p) for p in image_list.read_text().split() if p.strip()]
    out.mkdir(parents=True, exist_ok=True)
    rows, cache = [], {}
    totals = {"missed": Counter(), "false_alarm": Counter(), "matched": Counter(), "gt": Counter()}
    for p in images:
        # One image per call: passing the whole list makes Ultralytics batch all 1,204 images at once,
        # which ran the T4 out of memory (CUDA OOM, Phase 3 run 1).
        res = model.predict(str(p), conf=conf, device=device, verbose=False)[0]
        h, w = res.orig_shape
        gt = read_gt(p, w, h)
        pred = [(int(c), float(s), tuple(map(float, b)))
                for c, s, b in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist())]
        matched, missed, fa = match(gt, pred)
        for gi in missed:
            totals["missed"][NAMES[gt[gi][0]]] += 1
        for pi in fa:
            totals["false_alarm"][NAMES[pred[pi][0]]] += 1
        for pi in matched:
            totals["matched"][NAMES[pred[pi][0]]] += 1
        for c, _ in gt:
            totals["gt"][NAMES[c]] += 1
        rows.append({"image": p.name, "gt_boxes": len(gt), "pred_boxes": len(pred), "missed": len(missed),
                     "false_alarms": len(fa),
                     "missed_classes": " ".join(SHORT[gt[i][0]] for i in missed),
                     "false_alarm_classes": " ".join(SHORT[pred[i][0]] for i in fa)})
        cache[p.name] = (p, gt, pred, missed, fa)

    chosen = pick_failures(rows, n)
    for i, r in enumerate(chosen, 1):
        p, gt, pred, missed, fa = cache[r["image"]]
        img = draw(cv2.imread(str(p)), gt, pred, set(missed), set(fa))
        r["file"] = f"failure_{i:02d}_{p.stem}.jpg"
        cv2.imwrite(str(out / r["file"]), img)
    with open(out / "failures.csv", "w", newline="") as f:
        cols = ["file", "image", "gt_boxes", "pred_boxes", "missed", "false_alarms", "missed_classes",
                "false_alarm_classes", "reason"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows({**r, "reason": ""} for r in chosen)  # reason is filled in by a human after looking
    summary = [f"conf={conf}, IoU>=0.5, {len(images)} images, weights {weights}"]
    for k in ("gt", "matched", "missed", "false_alarm"):
        summary.append(f"{k:12s} {dict(sorted(totals[k].items()))}")
    (out / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary), flush=True)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--list", type=Path, required=True, help="text file with one image path per line")
    ap.add_argument("--out", type=Path, default=Path("failures"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.35, help="0.35 is what results/failures/ was made with")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    find_failures(a.weights, a.list, a.out, a.n, a.conf, a.device)


if __name__ == "__main__":
    main()
