"""Pipeline: video real -> YOLO (pessoas/EPI) + movimento + fase (CLIP zero-shot) -> SQLite.

Uso:
  python -m obra.pipeline data/videos/X.mp4 --weights runs/ppe/weights/best.pt --step 1.0
"""
from __future__ import annotations
import argparse, json, time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import db

PHASES = {
    "corte":        "a worker cutting asphalt pavement with a saw on a street",
    "escavacao":    "an excavator or workers digging an open trench in the ground",
    "escora":       "wooden or metal shoring supports inside a deep trench",
    "tubulacao":    "a pipe being laid inside an open trench",
    "preenchimento": "soil being backfilled and compacted into a trench",
    "asfalto":      "fresh asphalt being laid and rolled on a road",
    "sem_obra":     "a street or scene with no construction activity",
}


class PhaseClassifier:
    """Zero-shot (sem rotulos proprios): serve como linha de base ate haver dataset de fases."""

    def __init__(self, device: str):
        from transformers import CLIPModel, CLIPProcessor
        name = "openai/clip-vit-base-patch32"
        self.proc = CLIPProcessor.from_pretrained(name)
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.device = device
        self.keys = list(PHASES)
        self.prompts = [f"a photo of {PHASES[k]}" for k in self.keys]

    def __call__(self, bgr: np.ndarray) -> tuple[str, float]:
        import torch
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        inp = self.proc(text=self.prompts, images=img, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            p = self.model(**inp).logits_per_image.softmax(-1)[0]
        i = int(p.argmax())
        return self.keys[i], float(p[i])


def _center_in(box, outer) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def analyse_detections(res, names: dict[int, str], roi_poly: np.ndarray | None):
    """Retorna n_pessoas, n_epi_ok, n_sem_capacete, n_sem_colete, boxes p/ overlay."""
    persons, helmets, vests, no_h, no_v, other = [], [], [], [], [], []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [None] * len(cls)
        for b, c, tid in zip(xyxy, cls, ids):
            if roi_poly is not None:
                cx, cy = float((b[0] + b[2]) / 2), float(b[3])  # pe da pessoa / base do objeto
                if cv2.pointPolygonTest(roi_poly, (cx, cy), False) < 0:
                    continue
            n = names[c].lower()
            item = (b, n, tid)
            if n == "person": persons.append(item)
            elif n == "helmet": helmets.append(item)
            elif n == "vest": vests.append(item)
            elif n == "no_helmet": no_h.append(item)
            elif n == "no_vest": no_v.append(item)
            else: other.append(item)

    ok = bad_h = bad_v = 0
    for b, _, _ in persons:
        h_bad = any(_center_in(x[0], b) for x in no_h)
        v_bad = any(_center_in(x[0], b) for x in no_v)
        h_ok = any(_center_in(x[0], b) for x in helmets)
        v_ok = any(_center_in(x[0], b) for x in vests)
        bad_h += h_bad and not h_ok
        bad_v += v_bad and not v_ok
        ok += not (h_bad and not h_ok) and not (v_bad and not v_ok)
    return dict(persons=len(persons), epi_ok=ok, no_helmet=bad_h, no_vest=bad_v,
                machines=len([o for o in other if o[1] in ("forklift", "truck", "excavator")])), \
        persons + helmets + vests + no_h + no_v + other


def draw_overlay(frame, boxes, info: dict, active_s: float, idle_s: float):
    for b, n, tid in boxes:
        bad = n.startswith("no_")
        col = (0, 0, 255) if bad else (0, 200, 0) if n in ("helmet", "vest") else (255, 160, 0)
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.putText(frame, n if tid is None else f"{n}#{tid}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    lines = [
        f"Status: {info['status']}",
        f"Fase: {info['phase']} ({info['phase_conf']:.0%})",
        f"Uso de EPI: {info['epi_pct']:.0f}%  pessoas: {info['persons']}",
        f"Ativo: {_hms(active_s)}  Parado: {_hms(idle_s)}",
    ]
    h = 24 * len(lines) + 10
    cv2.rectangle(frame, (8, 8), (400, 8 + h), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        col = (0, 220, 0) if (i == 0 and info["status"] == "TRABALHANDO") else (255, 255, 255)
        cv2.putText(frame, t, (16, 32 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return frame


def _hms(s: float) -> str:
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def run(video: str, weights: str, step: float, roi: list | None, phase_every: int,
        out_dir: str, db_path: str, device: str, max_seconds: float | None):
    from ultralytics import YOLO
    model = YOLO(weights)
    names = model.names
    phase_clf = PhaseClassifier(device if device != "0" else "cuda")

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(round(fps * step)))
    roi_poly = None
    if roi:
        roi_poly = (np.array(roi, dtype=np.float32) * [W, H]).astype(np.int32)  # roi em coords 0..1

    conn = db.connect(db_path)
    vid = db.add_video(conn, video, fps, total / fps, step)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out_path = str(Path(out_dir) / f"{Path(video).stem}_annotated.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / step if step < 1 else 2.0, (W, H))

    prev_gray, active_s, idle_s = None, 0.0, 0.0
    phase_hist: deque[str] = deque(maxlen=5)
    phase, phase_conf = "sem_obra", 0.0
    motion_hist: deque[float] = deque(maxlen=3)
    idx = n_done = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride:
            idx += 1
            continue
        ts = idx / fps
        if max_seconds and ts > max_seconds:
            break

        res = model.track(frame, persist=True, verbose=False, conf=0.25, device=device, imgsz=640)[0]
        det, boxes = analyse_detections(res, names, roi_poly)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(cv2.resize(gray, (320, int(320 * H / W))), (7, 7), 0)
        motion = 0.0
        if prev_gray is not None:
            d = cv2.absdiff(gray, prev_gray)
            if roi_poly is not None:
                m = np.zeros_like(gray)
                cv2.fillPoly(m, [(roi_poly * (gray.shape[1] / W)).astype(np.int32)], 255)
                d = cv2.bitwise_and(d, d, mask=m)
            motion = float((d > 25).mean())
        prev_gray = gray
        motion_hist.append(motion)
        m_avg = sum(motion_hist) / len(motion_hist)

        # regra simples e explicavel: pessoa na area + movimento, ou maquina + movimento forte
        working = (det["persons"] > 0 and m_avg > 0.004) or (m_avg > 0.03)
        status = "TRABALHANDO" if working else "PARADO"
        dt = stride / fps
        active_s += dt if working else 0
        idle_s += 0 if working else dt

        if n_done % phase_every == 0:
            crop = frame
            if roi_poly is not None:
                x, y, w, h = cv2.boundingRect(roi_poly)
                crop = frame[y:y + h, x:x + w]
            p, c = phase_clf(crop)
            phase_hist.append(p)
            phase = Counter(phase_hist).most_common(1)[0][0]
            phase_conf = c

        epi_pct = 100.0 * det["epi_ok"] / det["persons"] if det["persons"] else 100.0
        info = dict(status=status, phase=phase, phase_conf=phase_conf, epi_pct=epi_pct, persons=det["persons"])
        db.add_frame(conn, vid, ts, status=status, phase=phase, phase_conf=phase_conf, motion=m_avg,
                     epi_pct=epi_pct, **{k: det[k] for k in ("persons", "no_helmet", "no_vest", "machines")})
        writer.write(draw_overlay(frame.copy(), boxes, info, active_s, idle_s))
        n_done += 1
        idx += 1
        if n_done % 20 == 0:
            print(f"[{n_done}] t={ts:6.0f}s {status} fase={phase} epi={epi_pct:.0f}% ({(time.time()-t0)/n_done:.2f}s/frame)", flush=True)

    cap.release(); writer.release()
    # OpenCV grava mp4v, que navegador nao toca: reencoda para H.264
    import subprocess, os
    tmp = out_path + ".h264.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", out_path, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, out_path)
    db.finish_video(conn, vid, out_path)
    print("pronto:", out_path, "| video_id =", vid, "| frames analisados =", n_done)
    return vid


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--weights", default="runs/ppe/weights/best.pt")
    ap.add_argument("--step", type=float, default=1.0, help="segundos de video entre frames analisados")
    ap.add_argument("--roi", type=json.loads, default=None, help='poligono 0..1, ex: [[0.1,0.3],[0.9,0.3],[0.9,0.95],[0.1,0.95]]')
    ap.add_argument("--phase-every", type=int, default=5)
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--db", default="data/obra.db")
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-seconds", type=float, default=None)
    a = ap.parse_args()
    run(a.video, a.weights, a.step, a.roi, a.phase_every, a.out, a.db, a.device, a.max_seconds)
