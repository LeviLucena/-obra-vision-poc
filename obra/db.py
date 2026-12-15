import sqlite3, time

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(
  id INTEGER PRIMARY KEY, source TEXT, fps REAL, duration_s REAL, step_s REAL,
  annotated TEXT, status TEXT DEFAULT 'processando', started_at REAL, last_frame_at REAL, finished_at REAL);
CREATE TABLE IF NOT EXISTS frames(
  id INTEGER PRIMARY KEY, video_id INTEGER, ts REAL, status TEXT, phase TEXT, phase_conf REAL,
  motion REAL, persons INTEGER, epi_pct REAL, no_helmet INTEGER, no_vest INTEGER, machines INTEGER);
CREATE INDEX IF NOT EXISTS ix_frames_video ON frames(video_id, ts);
-- v2: um registro por objeto detectado/rastreado em cada frame analisado
CREATE TABLE IF NOT EXISTS objects(
  id INTEGER PRIMARY KEY, video_id INTEGER, ts REAL, cls TEXT, track_id INTEGER,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL, conf REAL,
  helmet TEXT, vest TEXT, in_trench INTEGER, moving INTEGER, machine_type TEXT);
CREATE INDEX IF NOT EXISTS ix_obj_video ON objects(video_id, ts);
-- v2: zonas segmentadas (vala/corte) por frame
CREATE TABLE IF NOT EXISTS zones(
  id INTEGER PRIMARY KEY, video_id INTEGER, ts REAL, cls TEXT, area_pct REAL,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL, polygon TEXT, conf REAL);
CREATE INDEX IF NOT EXISTS ix_zones_video ON zones(video_id, ts);
"""

# colunas novas em frames (migracao: bancos antigos continuam validos)
EXTRA_FRAME_COLS = {
    "persons_in_trench": "INTEGER", "epi_unknown": "INTEGER", "trench_area_pct": "REAL",
    "cut_area_pct": "REAL", "machines_moving": "INTEGER", "backhoe_in_trench": "INTEGER",
    "persons_moving": "INTEGER", "trucks": "INTEGER", "backhoes": "INTEGER",
}


def connect(path: str) -> sqlite3.Connection:
    c = sqlite3.connect(path, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")  # leitura da API nao bloqueia o processamento
    c.executescript(SCHEMA)
    have = {r[1] for r in c.execute("PRAGMA table_info(frames)")}
    for col, typ in EXTRA_FRAME_COLS.items():
        if col not in have:
            c.execute(f"ALTER TABLE frames ADD COLUMN {col} {typ}")
    c.commit()
    return c


def add_video(c, source, fps, duration, step) -> int:
    cur = c.execute("INSERT INTO videos(source,fps,duration_s,step_s,started_at) VALUES(?,?,?,?,?)",
                    (source, fps, duration, step, time.time()))
    c.commit()
    return cur.lastrowid


def add_frame(c, vid, ts, **k):
    cols = ["video_id", "ts"] + list(k)
    c.execute(f"INSERT INTO frames({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
              [vid, ts] + list(k.values()))
    c.execute("UPDATE videos SET last_frame_at=? WHERE id=?", (time.time(), vid))


def add_objects(c, vid, ts, objs: list[dict]):
    for o in objs:
        c.execute("""INSERT INTO objects(video_id,ts,cls,track_id,x1,y1,x2,y2,conf,helmet,vest,in_trench,moving,machine_type)
                     VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (vid, ts, o["cls"], o.get("track_id"), *[float(v) for v in o["box"]], o.get("conf"), o.get("helmet"), o.get("vest"),
                   int(o.get("in_trench", 0)), int(o.get("moving", 0)), o.get("machine_type")))


def add_zone(c, vid, ts, cls, area_pct, box, polygon_json, conf):
    c.execute("INSERT INTO zones(video_id,ts,cls,area_pct,x1,y1,x2,y2,polygon,conf) VALUES(?,?,?,?,?,?,?,?,?,?)",
              (vid, ts, cls, float(area_pct), *[float(v) for v in box], polygon_json, float(conf)))


def finish_video(c, vid, annotated):
    c.execute("UPDATE videos SET status='concluido', annotated=?, finished_at=? WHERE id=?",
              (annotated, time.time(), vid))
    c.commit()
