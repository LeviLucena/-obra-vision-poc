"""API de leitura para o front. Independente do processamento: so le o SQLite (modo WAL)."""
import os, time
import csv, io
import cv2
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from . import db

DB = os.environ.get("OBRA_DB", "data/obra.db")
app = FastAPI(title="Obra Vision POC")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
conn = db.connect(DB)
STALE_AFTER_S = 30  # sem frame novo ha mais que isso => alerta
PLAY_FPS = 2.0      # o video anotado toca 1 frame analisado a cada 1/PLAY_FPS s


def rows(sql, *a):
    return [dict(r) for r in conn.execute(sql, a).fetchall()]


def _video(vid):
    v = rows("SELECT * FROM videos WHERE id=?", vid)
    if not v:
        raise HTTPException(404, "video nao encontrado")
    return v[0]


@app.get("/videos")
def videos():
    return rows("""SELECT v.*, (SELECT COUNT(*) FROM frames f WHERE f.video_id=v.id) n_frames,
                   (SELECT COUNT(*) FROM objects o WHERE o.video_id=v.id) n_objects,
                   (SELECT COUNT(*) FROM zones z WHERE z.video_id=v.id) n_zones
                   FROM videos v ORDER BY v.id DESC""")


@app.get("/health")
def health():
    """Entrada / processamento / saida: responde 'esta chegando imagem? esta processando?'."""
    now = time.time()
    out = []
    for v in rows("SELECT id,source,status,last_frame_at,started_at FROM videos ORDER BY id DESC LIMIT 20"):
        age = None if v["last_frame_at"] is None else round(now - v["last_frame_at"], 1)
        state = "concluido" if v["status"] == "concluido" else (
            "sem_frames" if age is None else "travado" if age > STALE_AFTER_S else "processando")
        out.append({**v, "segundos_desde_ultimo_frame": age, "estado": state})
    return {"agora": now, "fontes": out}


@app.get("/videos/{vid}/frames")
def frames(vid: int, limit: int = 5000):
    return rows("SELECT * FROM frames WHERE video_id=? ORDER BY ts LIMIT ?", vid, limit)


@app.get("/videos/{vid}/timeline")
def timeline(vid: int):
    """Series temporais p/ graficos. play_s = segundo correspondente no video anotado."""
    fr = rows("""SELECT ts,status,phase,persons,persons_in_trench,epi_pct,trench_area_pct,cut_area_pct,
                 machines,machines_moving,backhoes,trucks FROM frames WHERE video_id=? ORDER BY ts""", vid)
    for i, f in enumerate(fr):
        f["play_s"] = i / PLAY_FPS
    return fr


@app.get("/videos/{vid}/objects")
def objects(vid: int, ts: float | None = None, cls: str | None = None, limit: int = 5000):
    q, a = "SELECT * FROM objects WHERE video_id=?", [vid]
    if ts is not None:
        q += " AND ts=?"; a.append(ts)
    if cls:
        q += " AND cls=?"; a.append(cls)
    return rows(q + " ORDER BY ts LIMIT ?", *a, limit)


@app.get("/videos/{vid}/zones")
def zones(vid: int, cls: str | None = None):
    q, a = "SELECT * FROM zones WHERE video_id=?", [vid]
    if cls:
        q += " AND cls=?"; a.append(cls)
    return rows(q + " ORDER BY ts", *a)


def _dt(vid):
    ts = [r["ts"] for r in rows("SELECT ts FROM frames WHERE video_id=? ORDER BY ts", vid)]
    return (ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 1 else _video(vid)["step_s"]


@app.get("/videos/{vid}/tracks")
def tracks(vid: int):
    """Uma linha por objeto rastreado (pessoa/maquina): tempo em cena, movimento, vala e EPI."""
    dt = _dt(vid)
    out = []
    for t in rows("""SELECT cls, track_id, MIN(ts) first_ts, MAX(ts) last_ts, COUNT(*) n,
                     SUM(moving) n_moving, SUM(in_trench) n_trench,
                     SUM(helmet='faltando') n_no_helmet, SUM(helmet='ok') n_helmet,
                     SUM(vest='faltando') n_no_vest, SUM(vest='ok') n_vest,
                     MAX(machine_type) machine_type
                     FROM objects WHERE video_id=? AND track_id>=0 GROUP BY cls, track_id ORDER BY first_ts""", vid):
        out.append({
            "tipo": t["cls"], "id": t["track_id"], "maquina": t["machine_type"],
            "primeiro_s": t["first_ts"], "ultimo_s": t["last_ts"],
            "tempo_em_cena_s": round(t["n"] * dt, 1), "tempo_em_movimento_s": round((t["n_moving"] or 0) * dt, 1),
            "tempo_na_vala_s": round((t["n_trench"] or 0) * dt, 1),
            "capacete": "faltando" if t["n_no_helmet"] else "ok" if t["n_helmet"] else "?",
            "colete": "faltando" if t["n_no_vest"] else "ok" if t["n_vest"] else "?",
        })
    return out


@app.get("/videos/{vid}/summary")
def summary(vid: int):
    v = _video(vid)
    fr = rows("SELECT * FROM frames WHERE video_id=? ORDER BY ts", vid)
    if not fr:
        return {"video": v, "frames": 0}
    dt = _dt(vid)
    S = lambda cond: round(sum(dt for f in fr if cond(f)), 1)
    active, idle = S(lambda f: f["status"] == "TRABALHANDO"), S(lambda f: f["status"] == "PARADO")

    # fases (derivadas da segmentacao da vala/corte + atividade)
    segs, cur = [], None
    for f in fr:
        if cur and cur["fase"] == f["phase"]:
            cur["fim_s"] = f["ts"] + dt
        else:
            cur = {"fase": f["phase"], "inicio_s": f["ts"], "fim_s": f["ts"] + dt}; segs.append(cur)
    per_phase = {}
    for s in segs:
        s["duracao_s"] = round(s["fim_s"] - s["inicio_s"], 1)
        per_phase[s["fase"]] = round(per_phase.get(s["fase"], 0) + s["duracao_s"], 1)

    epi_vals = [f["epi_pct"] for f in fr if f["epi_pct"] is not None]
    tk = tracks(vid)
    pessoas = [t for t in tk if t["tipo"] == "pessoa"]
    maq = {}
    for t in tk:
        if t["tipo"] == "maquina":
            m = maq.setdefault(t["maquina"] or "?", {"objetos_rastreados": 0, "tempo_em_cena_s": 0.0, "tempo_em_movimento_s": 0.0})
            m["objetos_rastreados"] += 1; m["tempo_em_cena_s"] += t["tempo_em_cena_s"]; m["tempo_em_movimento_s"] += t["tempo_em_movimento_s"]
    tr = [f["trench_area_pct"] or 0 for f in fr]
    return {
        "video": v, "frames": len(fr), "intervalo_amostra_s": round(dt, 2),
        "tempo_ativo_s": active, "tempo_parado_s": idle,
        "epi": {
            "uso_medio_pct": round(sum(epi_vals) / len(epi_vals), 1) if epi_vals else None,
            "frames_com_violacao": sum(1 for f in fr if f["no_helmet"] or f["no_vest"]),
            "deteccoes_sem_capacete": sum(f["no_helmet"] or 0 for f in fr),
            "deteccoes_sem_colete": sum(f["no_vest"] or 0 for f in fr),
            "pessoas_rastreadas_sem_capacete": sum(1 for p in pessoas if p["capacete"] == "faltando"),
            "pessoas_rastreadas_sem_colete": sum(1 for p in pessoas if p["colete"] == "faltando"),
            "nota": "EPI so conta pessoas em que o modelo viu o item (ou a falta dele); '?' fica de fora.",
        },
        "pessoas": {
            "pico_simultaneo": max(f["persons"] or 0 for f in fr),
            "media_por_frame": round(sum(f["persons"] or 0 for f in fr) / len(fr), 2),
            "rastreadas_estimativa": len(pessoas),
            "tempo_com_pessoa_na_vala_s": S(lambda f: (f["persons_in_trench"] or 0) > 0),
            "pico_na_vala": max(f["persons_in_trench"] or 0 for f in fr),
            "nota": "IDs de rastreio com amostragem de 2 s trocam com frequencia: 'rastreadas' superestima pessoas unicas.",
        },
        "vala": {
            "area_maxima_pct": round(max(tr), 2), "area_final_pct": round(tr[-1], 2),
            "tempo_com_vala_aberta_s": S(lambda f: (f["trench_area_pct"] or 0) > 0.3),
            "primeira_vala_aberta_s": next((f["ts"] for f in fr if (f["trench_area_pct"] or 0) > 0.3), None),
            "tempo_com_retroescavadeira_na_vala_s": S(lambda f: f["backhoe_in_trench"]),
            "area_corte_max_pct": round(max(f["cut_area_pct"] or 0 for f in fr), 2),
        },
        "maquinas": {k: {a: round(b, 1) if isinstance(b, float) else b for a, b in m.items()} for k, m in maq.items()},
        "tempo_por_fase_s": per_phase, "segmentos_fase": segs,
    }


@app.get("/videos/{vid}/annotated")
def annotated(vid: int):
    v = rows("SELECT annotated FROM videos WHERE id=?", vid)
    if not v or not v[0]["annotated"] or not os.path.exists(v[0]["annotated"]):
        raise HTTPException(404, "video anotado ainda nao disponivel")
    return FileResponse(v[0]["annotated"], media_type="video/mp4")


@app.get("/videos/{vid}/frame")
def frame_image(vid: int, ts: float, raw: int = 1, w: int = 960):
    """JPEG de um instante: raw=1 => video original (sem desenho); raw=0 => video anotado."""
    v = _video(vid)
    first = rows("SELECT MIN(ts) t FROM frames WHERE video_id=?", vid)[0]["t"] or 0.0
    if raw:
        path, pos_ms = v["source"], ts * 1000
    else:
        path, pos_ms = v["annotated"], ((ts - first) / v["step_s"]) / PLAY_FPS * 1000
    if not path or not os.path.exists(path):
        raise HTTPException(404, "arquivo de video nao encontrado")
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, pos_ms)
    ok, img = cap.read(); cap.release()
    if not ok:
        raise HTTPException(404, "frame fora do video")
    h = int(img.shape[0] * w / img.shape[1])
    ok, buf = cv2.imencode(".jpg", cv2.resize(img, (w, h)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/videos/{vid}/export.csv")
def export_csv(vid: int, table: str = "frames"):
    if table not in ("frames", "objects", "zones"):
        raise HTTPException(400, "table deve ser frames, objects ou zones")
    data = rows(f"SELECT * FROM {table} WHERE video_id=? ORDER BY ts", vid)
    buf = io.StringIO()
    if data:
        w = csv.DictWriter(buf, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=obra_{vid}_{table}.csv"})


@app.get("/")
def home():
    return RedirectResponse("/dashboard/")


_dash = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard")
os.makedirs(_dash, exist_ok=True)
app.mount("/dashboard", StaticFiles(directory=_dash, html=True), name="dashboard")
