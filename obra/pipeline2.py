"""Pipeline v2: 3 modelos YOLO + CLIP -> dados ricos por frame.

 - COCO yolo11s (track): pessoas e veiculos com ID
 - PPE (treinado, Construction-PPE): capacete/colete/sem capacete/sem colete -> EPI por pessoa
 - VALA (yolo11n-seg treinado com SAM): zonas 'escavacao' (vala aberta) e 'corte' (asfalto cortado)

Uso: python -m obra.pipeline2 VIDEO --ppe models/ppe_best.pt --seg models/vala_best.pt --step 2
"""
from __future__ import annotations
import argparse, json, os, subprocess, time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import db

TRACKER_YAML = str(Path(__file__).with_name("bytetrack_obra.yaml"))
COCO_CLASSES = {0: "pessoa", 2: "carro", 5: "onibus", 7: "caminhao"}
MACHINE_LABELS = {
    "a backhoe loader construction machine": "retroescavadeira",
    "a red dump truck": "caminhao_basculante",
    "a pickup truck or utility van": "utilitario",
    "a passenger car": "carro",
    "a box truck": "caminhao_bau",
}
SEG_NAMES = {0: "escavacao", 1: "corte"}


class ClipZeroShot:
    def __init__(self, device: str):
        from transformers import CLIPModel, CLIPProcessor
        n = "openai/clip-vit-base-patch32"
        self.proc, self.model = CLIPProcessor.from_pretrained(n), CLIPModel.from_pretrained(n).to(device).eval()
        self.device = device
        self.labels = list(MACHINE_LABELS)

    def machine_type(self, bgr: np.ndarray) -> str:
        import torch
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        inp = self.proc(text=[f"a photo of {l}" for l in self.labels], images=img, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            p = self.model(**inp).logits_per_image.softmax(-1)[0]
        return MACHINE_LABELS[self.labels[int(p.argmax())]]


def _c(b):  # centro
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside(pt, b):
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def epi_state(pbox, ppe):
    """Estado de capacete/colete de uma pessoa a partir das deteccoes do modelo PPE.
    Retorna ('ok'|'faltando'|'?', ...). '?' = o modelo nao viu nem o item nem a falta dele."""
    h = pbox[3] - pbox[1]
    head = (pbox[0], pbox[1], pbox[2], pbox[1] + 0.45 * h)
    def has(names, region):
        return any(n in names and _inside(_c(b), region) for b, n in ppe)
    helmet = "ok" if has({"helmet"}, head) else "faltando" if has({"no_helmet"}, head) else "?"
    vest = "ok" if has({"vest"}, pbox) else "faltando" if has({"no_vest"}, pbox) else "?"
    return helmet, vest


def seg_zones(res, W, H, scale_w=320):
    """-> dict cls -> {area_pct, box(norm), poly(norm), conf, mask(small uint8)}"""
    out = {}
    sh = int(scale_w * H / W)
    if res.masks is None:
        return out
    for poly, c, cf in zip(res.masks.xy, res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy()):
        if len(poly) < 3:
            continue
        name = SEG_NAMES.get(int(c), str(c))
        m = out.setdefault(name, {"mask": np.zeros((sh, scale_w), np.uint8), "polys": [], "conf": 0.0})
        cv2.fillPoly(m["mask"], [(poly * [scale_w / W, sh / H]).astype(np.int32)], 1)
        m["polys"].append(poly); m["conf"] = max(m["conf"], float(cf))
    for name, m in out.items():
        ys, xs = np.where(m["mask"] > 0)
        m["area_pct"] = 100.0 * float(m["mask"].mean())
        m["box"] = (xs.min() / scale_w, ys.min() / sh, (xs.max() + 1) / scale_w, (ys.max() + 1) / sh) if len(xs) else (0, 0, 0, 0)
        big = max(m["polys"], key=lambda p: cv2.contourArea(p.astype(np.float32)))
        m["poly_norm"] = (cv2.approxPolyDP(big.astype(np.float32).reshape(-1, 1, 2), 3, True).reshape(-1, 2) / [W, H]).round(4).tolist()
    return out


def overlay(frame, zones, persons, machines, panel):
    ov = frame.copy()
    for name, col in (("escavacao", (0, 220, 255)), ("corte", (255, 0, 255))):
        z = zones.get(name)
        if not z:
            continue
        for p in z["polys"]:
            cv2.fillPoly(ov, [p.astype(np.int32)], col)
    frame = cv2.addWeighted(ov, 0.35, frame, 0.65, 0)
    for name, col in (("escavacao", (0, 220, 255)), ("corte", (255, 0, 255))):
        z = zones.get(name)
        if not z:
            continue
        for p in z["polys"]:
            cv2.polylines(frame, [p.astype(np.int32)], True, col, 2)
        x, y = z["polys"][0].astype(np.int32).min(0)
        lbl = ("VALA" if name == "escavacao" else "CORTE") + f" {z['area_pct']:.1f}%"
        cv2.putText(frame, lbl, (int(x), max(15, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    for o in persons:
        bad = "faltando" in (o["helmet"], o["vest"]); ok = o["helmet"] == "ok" and o["vest"] == "ok"
        col = (0, 0, 255) if bad else (0, 200, 0) if ok else (0, 165, 255)
        x1, y1, x2, y2 = map(int, o["pix"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        tag = f"#{o['track_id']} C:{o['helmet'][0]} V:{o['vest'][0]}" + (" [VALA]" if o["in_trench"] else "")
        cv2.putText(frame, tag, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    for o in machines:
        x1, y1, x2, y2 = map(int, o["pix"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 120, 0), 2)
        cv2.putText(frame, f"#{o['track_id']} {o['machine_type']}" + (" *mov" if o["moving"] else ""), (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 1, cv2.LINE_AA)
    h = 24 * len(panel) + 10
    cv2.rectangle(frame, (8, 8), (470, 8 + h), (0, 0, 0), -1)
    for i, (t, col) in enumerate(panel):
        cv2.putText(frame, t, (16, 32 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return frame


def hms(s):
    s = int(s); return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def run(video, ppe_w, seg_w, step, roi, out_dir, db_path, device, max_seconds, start_s):
    from ultralytics import YOLO
    coco, ppe, seg = YOLO("yolo11s.pt"), YOLO(ppe_w), YOLO(seg_w)
    clip = ClipZeroShot("cuda" if device != "cpu" else "cpu")

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(round(fps * step)))
    roi_poly = None if not roi else (np.array(roi, np.float32) * [W, H]).astype(np.int32)
    if start_s:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
    idx = int(start_s * fps)

    conn = db.connect(db_path)
    vid = db.add_video(conn, video, fps, total / fps, step)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out_path = str(Path(out_dir) / f"{Path(video).stem}_v2_annotated.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (W, H))

    prev_box: dict[int, tuple] = {}
    mtype: dict[int, str] = {}
    phase_hist: deque[str] = deque(maxlen=5)
    active_s = idle_s = 0.0
    n_done, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - int(start_s * fps)) % stride:
            idx += 1; continue
        ts = idx / fps
        if max_seconds and ts - start_s > max_seconds:
            break

        rc = coco.track(frame, persist=True, tracker=TRACKER_YAML, classes=list(COCO_CLASSES), conf=0.25,
                        imgsz=960, device=device, verbose=False)[0]
        rp = ppe.predict(frame, conf=0.25, imgsz=960, device=device, verbose=False)[0]
        rs = seg.predict(frame, conf=0.30, imgsz=960, device=device, verbose=False)[0]

        ppe_dets = [(b, ppe.names[int(c)].lower()) for b, c in zip(rp.boxes.xyxy.cpu().numpy(), rp.boxes.cls.cpu().numpy())]
        zones = seg_zones(rs, W, H)
        trench = zones.get("escavacao")
        tmask = None
        if trench is not None:
            tmask = cv2.dilate(trench["mask"], np.ones((9, 9), np.uint8))

        def in_trench(box):
            if tmask is None:
                return False
            sx = tmask.shape[1] / W
            x1, y1, x2, y2 = [int(v * sx) for v in box]
            sub = tmask[max(0, y1):y2, max(0, x1):x2]
            return sub.size > 0 and float(sub.mean()) > 0.12

        persons, machines = [], []
        if rc.boxes is not None and len(rc.boxes):
            ids = rc.boxes.id.cpu().numpy().astype(int) if rc.boxes.id is not None else [-1] * len(rc.boxes)
            for b, c, cf, tid in zip(rc.boxes.xyxy.cpu().numpy(), rc.boxes.cls.cpu().numpy().astype(int),
                                     rc.boxes.conf.cpu().numpy(), ids):
                if roi_poly is not None and cv2.pointPolygonTest(roi_poly, (float((b[0] + b[2]) / 2), float(b[3])), False) < 0:
                    continue
                tid = int(tid)
                moving = int(tid in prev_box and _iou(prev_box[tid], b) < 0.85)
                prev_box[tid] = tuple(b)
                o = {"pix": b, "track_id": tid, "conf": float(cf), "moving": moving, "box": (b[0] / W, b[1] / H, b[2] / W, b[3] / H)}
                if c == 0:
                    o["cls"] = "pessoa"; o["helmet"], o["vest"] = epi_state(b, ppe_dets); o["in_trench"] = int(in_trench(b))
                    persons.append(o)
                else:
                    if tid not in mtype or tid < 0:
                        x1, y1, x2, y2 = [int(v) for v in b]
                        crop = frame[max(0, y1):y2, max(0, x1):x2]
                        mtype[tid] = clip.machine_type(crop) if crop.size else COCO_CLASSES[c]
                    o["cls"] = "maquina"; o["machine_type"] = mtype[tid]; o["in_trench"] = int(in_trench(b))
                    machines.append(o)

        known = [p for p in persons if "faltando" in (p["helmet"], p["vest"]) or (p["helmet"] == "ok" and p["vest"] == "ok")]
        epi_ok = sum(1 for p in known if "faltando" not in (p["helmet"], p["vest"]))
        epi_pct = 100.0 * epi_ok / len(known) if known else None
        n_in = sum(p["in_trench"] for p in persons)
        backhoes = [m for m in machines if m["machine_type"] == "retroescavadeira"]
        trucks = [m for m in machines if m["machine_type"] in ("caminhao_basculante", "caminhao_bau")]
        bh_in = int(any(m["in_trench"] for m in backhoes))
        bh_moving = any(m["moving"] for m in backhoes)
        working = n_in > 0 or bh_moving or any(p["moving"] for p in persons)
        dt = stride / fps
        active_s += dt if working else 0; idle_s += 0 if working else dt

        tr_area = trench["area_pct"] if trench else 0.0
        cut_area = zones["corte"]["area_pct"] if "corte" in zones else 0.0
        if tr_area > 0.3:
            ph = "escavacao" if (n_in or bh_in) else "vala_aberta"
        elif cut_area > 0:
            ph = "corte"
        else:
            ph = "sem_marcacao"
        phase_hist.append(ph); phase = Counter(phase_hist).most_common(1)[0][0]

        db.add_frame(conn, vid, ts, status="TRABALHANDO" if working else "PARADO", phase=phase, phase_conf=None, motion=None,
                     persons=len(persons), epi_pct=epi_pct, no_helmet=sum(p["helmet"] == "faltando" for p in persons),
                     no_vest=sum(p["vest"] == "faltando" for p in persons), machines=len(machines),
                     persons_in_trench=n_in, epi_unknown=len(persons) - len(known), trench_area_pct=tr_area, cut_area_pct=cut_area,
                     machines_moving=sum(m["moving"] for m in machines), backhoe_in_trench=bh_in,
                     persons_moving=sum(p["moving"] for p in persons), trucks=len(trucks), backhoes=len(backhoes))
        db.add_objects(conn, vid, ts, persons + machines)
        for name, z in zones.items():
            db.add_zone(conn, vid, ts, name, z["area_pct"], z["box"], json.dumps(z["poly_norm"]), z["conf"])
        conn.commit()

        panel = [
            (f"Status: {'TRABALHANDO' if working else 'PARADO'}   Fase: {phase}", (0, 220, 0) if working else (255, 255, 255)),
            (f"EPI: {'-' if epi_pct is None else f'{epi_pct:.0f}%'} ({len(known)}/{len(persons)} avaliadas)", (255, 255, 255)),
            (f"Pessoas: {len(persons)} (na vala: {n_in})  Maq.: {len(machines)}", (255, 255, 255)),
            (f"Vala: {tr_area:.1f}%  Corte: {cut_area:.1f}%", (0, 220, 255)),
            (f"Ativo: {hms(active_s)}  Parado: {hms(idle_s)}", (255, 255, 255)),
        ]
        writer.write(overlay(frame.copy(), zones, persons, machines, panel))
        n_done += 1; idx += 1
        if n_done % 20 == 0:
            print(f"[{n_done}] t={ts:6.0f}s {phase} pessoas={len(persons)} vala={tr_area:.1f}% ({(time.time() - t0) / n_done:.2f}s/frame)", flush=True)

    cap.release(); writer.release()
    tmp = out_path + ".h264.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", out_path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, out_path)
    db.finish_video(conn, vid, out_path)
    print("pronto:", out_path, "| video_id =", vid, "| frames =", n_done)
    return vid


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--ppe", default="models/ppe_best.pt")
    ap.add_argument("--seg", default="models/vala_best.pt")
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--roi", type=json.loads, default=None)
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--db", default="data/obra.db")
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--start", type=float, default=0.0)
    a = ap.parse_args()
    run(a.video, a.ppe, a.seg, a.step, a.roi, a.out, a.db, a.device, a.max_seconds, a.start)
