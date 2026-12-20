"""PPE (helmet + vest) inference module - OpenCV BGR image in, annotated RGB image + summary dict out.

Independent of the Kaggle training code. Requires: ultralytics, torch, opencv-python, numpy.
Files expected next to this module: config.json, the PPE weights, and (optionally) a COCO person-detector weights file.

    from ppe_inference import predict_frame
    annotated_rgb, summary = predict_frame(frame_bgr)

IMPORTANT LIMITATION: the training dataset has no 'person' boxes. Worker detection comes from a separate COCO-pretrained
person detector, and person<->PPE association is a geometric heuristic (see config.json -> association). It is NOT
trained or measured on ground truth; evaluate it with the manual protocol in the notebook before relying on it.
"""
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
_LOCK = threading.Lock()
_STATE = {}
_FORCED_DEVICE = None


def configure(device=None):
    """Force a device ('cpu', 'cuda:0') and drop loaded models so the next call reloads them. device=None -> auto."""
    global _FORCED_DEVICE
    with _LOCK:
        _FORCED_DEVICE = device
        _STATE.clear()


def _load():
    """Load models once and reuse them for every frame."""
    if _STATE:
        return _STATE
    with _LOCK:
        if _STATE:
            return _STATE
        import torch
        from ultralytics import YOLO
        cfg = json.loads((_HERE / "config.json").read_text())
        dev = _FORCED_DEVICE or ("cuda:0" if torch.cuda.is_available() else "cpu")
        ppe = YOLO(str(_HERE / cfg["ppe_weights"]))
        person = YOLO(str(_HERE / cfg["person_weights"])) if cfg.get("person_weights") else None
        dummy = np.zeros((cfg["imgsz"], cfg["imgsz"], 3), np.uint8)          # warm-up (cuDNN autotune, lazy init)
        ppe.predict(dummy, imgsz=cfg["imgsz"], device=dev, verbose=False)
        if person is not None:
            person.predict(dummy, imgsz=cfg.get("person_imgsz", 640), device=dev, verbose=False)
        _STATE.update(cfg=cfg, ppe=ppe, person=person, device=dev)
    return _STATE


def _validate(frame):
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame_bgr must be a numpy.ndarray (an OpenCV BGR image)")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 BGR image, got shape {frame.shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"expected dtype uint8, got {frame.dtype}")
    if frame.shape[0] < 16 or frame.shape[1] < 16:
        raise ValueError(f"image too small: {frame.shape}")
    return np.ascontiguousarray(frame)


def _dets_from_result(res, names, class_filter=None):
    out = []
    if res is None or res.boxes is None or len(res.boxes) == 0:
        return out
    xyxy = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy().astype(int)
    for b, c, k in zip(xyxy, conf, cls):
        if class_filter is not None and k not in class_filter:
            continue
        out.append({"class": names.get(int(k), str(int(k))), "class_id": int(k), "confidence": round(float(c), 4),
                    "bbox_xyxy": [round(float(v), 1) for v in b]})
    return out


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def associate(persons, ppe_dets, img_h, img_w, cfg):
    """Assign each PPE box to at most one person using its position relative to the person box.

    A PPE item counts as 'worn' only if (a) enough of its box lies inside the person box and (b) its centre falls in the
    expected body region (e.g. helmet near the top, vest on the torso). Items that fit no person stay unassigned.
    A person whose head is cut off by the image border, or who is tiny, is 'unverifiable' for the affected item.
    """
    A = cfg["association"]
    required, regions = A["required"], A["regions"]
    owner = {}
    for di, d in enumerate(ppe_dets):
        rule = regions.get(d["class"])
        if rule is None:
            continue
        b = d["bbox_xyxy"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        best = None
        for pi, p in enumerate(persons):
            pb = p["bbox_xyxy"]
            ph, pw = pb[3] - pb[1], pb[2] - pb[0]
            if ph <= 0 or pw <= 0:
                continue
            frac = _inter(b, pb) / max(_area(b), 1e-6)
            ry, rx = (cy - pb[1]) / ph, (cx - pb[0]) / pw
            if frac < A["min_overlap_frac"] or not (rule["y_min"] <= ry <= rule["y_max"]) or not (-0.1 <= rx <= 1.1):
                continue
            score = frac - 0.5 * abs(ry - (rule["y_min"] + rule["y_max"]) / 2)
            if best is None or score > best[0]:
                best = (score, pi)
        if best is not None:
            owner[di] = best[1]
    result = []
    for pi, p in enumerate(persons):
        pb = p["bbox_xyxy"]
        worn = {}
        for cls in required:
            cands = [(ppe_dets[di]["confidence"], di) for di, o in owner.items() if o == pi and ppe_dets[di]["class"] == cls]
            worn[cls] = max(cands)[1] if cands else None
        unverifiable = []
        if (pb[3] - pb[1]) < A["min_person_height_px"]:
            unverifiable = list(required)
        else:
            for cls in A.get("head_classes", ["helmet"]):
                if cls in required and pb[1] <= A["border_margin_px"]:
                    unverifiable.append(cls)
        missing = [c for c in required if worn[c] is None]
        verifiable_missing = [c for c in missing if c not in unverifiable]
        status = "compliant" if not missing else ("violation" if verifiable_missing else "unverifiable")
        result.append({"person_id": pi, "bbox_xyxy": pb, "confidence": p["confidence"],
                       "worn": {c: worn[c] is not None for c in required},
                       "worn_detection_index": {c: worn[c] for c in required},
                       "missing": missing, "unverifiable": [c for c in unverifiable if c in missing], "status": status})
    return result


_COL = {"helmet": (0, 200, 0), "vest": (0, 140, 255)}          # BGR drawing colours
_STATUS_COL = {"compliant": (0, 180, 0), "violation": (0, 0, 230), "unverifiable": (0, 200, 230)}


def _draw(frame, dets, persons, overall):
    out = frame.copy()
    th = max(2, out.shape[1] // 400)
    fs = max(0.45, out.shape[1] / 1400)
    for p in persons:
        x1, y1, x2, y2 = map(int, p["bbox_xyxy"])
        col = _STATUS_COL[p["status"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        txt = f"P{p['person_id']} {p['status']}" + (f" no:{','.join(p['missing'])}" if p["missing"] else "")
        cv2.putText(out, txt, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, max(1, th - 1), cv2.LINE_AA)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
        col = _COL.get(d["class"], (255, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, max(1, th - 1))
        cv2.putText(out, f"{d['class']} {d['confidence']:.2f}", (x1, min(out.shape[0] - 4, y2 + int(18 * fs))),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9, col, max(1, th - 1), cv2.LINE_AA)
    banner = {"VIOLATION": (0, 0, 230), "UNVERIFIABLE": (0, 200, 230), "COMPLIANT": (0, 180, 0), "NO_PERSON_DETECTED": (120, 120, 120)}[overall]
    cv2.rectangle(out, (0, 0), (out.shape[1], int(34 * fs) + 8), banner, -1)
    cv2.putText(out, overall, (8, int(26 * fs) + 4), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, (255, 255, 255), max(1, th - 1), cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)                     # single, explicit BGR -> RGB conversion


def predict_frames(frames_bgr, conf=None, iou=None, use_person_detector=True):
    """Batch version. Returns a list of (annotated_rgb, summary_dict)."""
    frames = [_validate(f) for f in frames_bgr]
    if not frames:
        return []
    S = _load()
    cfg, dev = S["cfg"], S["device"]
    conf = cfg["conf"] if conf is None else conf
    iou = cfg["iou"] if iou is None else iou
    names = {int(k): v for k, v in cfg["class_names"].items()}
    t0 = time.perf_counter()
    ppe_res = S["ppe"].predict(frames, imgsz=cfg["imgsz"], conf=conf, iou=iou, device=dev, verbose=False)   # ndarray input = BGR
    t1 = time.perf_counter()
    person_res = [None] * len(frames)
    if use_person_detector and S["person"] is not None:
        person_res = S["person"].predict(frames, imgsz=cfg.get("person_imgsz", 640), conf=cfg.get("person_conf", 0.35), iou=0.6,
                                         classes=[0], device=dev, verbose=False)
    t2 = time.perf_counter()
    outputs = []
    for fr, pr, qr in zip(frames, ppe_res, person_res):
        dets = _dets_from_result(pr, names)
        persons = _dets_from_result(qr, {0: "person"})
        assoc = associate(persons, dets, fr.shape[0], fr.shape[1], cfg)
        if not persons:
            overall = "NO_PERSON_DETECTED"
        elif any(a["status"] == "violation" for a in assoc):
            overall = "VIOLATION"
        elif any(a["status"] == "unverifiable" for a in assoc):
            overall = "UNVERIFIABLE"
        else:
            overall = "COMPLIANT"
        notes = []
        if not persons:
            notes.append("No person detected: PPE detections are reported but cannot be attributed to workers.")
        if S["person"] is None or not use_person_detector:
            notes.append("Person detector disabled: no association or compliance decision.")
        owned = {i for a in assoc for i in a["worn_detection_index"].values() if i is not None}
        summary = {
            "overall_status": overall, "n_persons": len(persons), "n_ppe_detections": len(dets),
            "detections": dets, "persons": assoc,
            "unassigned_detections": [i for i in range(len(dets)) if i not in owned],
            "violations": [{"person_id": a["person_id"], "missing": a["missing"]} for a in assoc if a["status"] == "violation"],
            "thresholds": {"ppe_conf": conf, "nms_iou": iou, "person_conf": cfg.get("person_conf"), "imgsz": cfg["imgsz"]},
            "inference_ms": {"ppe_detector": round((t1 - t0) * 1000 / len(frames), 2), "person_detector": round((t2 - t1) * 1000 / len(frames), 2)},
            "notes": notes,
        }
        outputs.append((_draw(fr, dets, assoc, overall), summary))
    return outputs


def predict_frame(frame_bgr, conf=None, iou=None, use_person_detector=True):
    """Input: OpenCV BGR image (numpy.ndarray, uint8, HxWx3).  Output: (annotated_rgb, summary_dict)."""
    return predict_frames([frame_bgr], conf=conf, iou=iou, use_person_detector=use_person_detector)[0]


def iter_video(source, stride=1, max_frames=None, **kw):
    """Yield (frame_index, annotated_rgb, summary) from a video file path or a webcam index (int). Models are loaded once."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"cannot open video source: {source!r}")
    i = n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                a, s = predict_frame(frame, **kw)
                yield i, a, s
                n += 1
                if max_frames and n >= max_frames:
                    break
            i += 1
    finally:
        cap.release()
