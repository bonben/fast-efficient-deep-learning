"""Measurement server for the Raspberry Pi: receives ONNX files, measures them one
at a time, keeps the leaderboard. No student code is ever executed: only ONNX
graphs, through onnxruntime, in a separate process with time and memory limits.

Run: python serveur.py   (see README.md in this folder)
"""
import contextlib
import hashlib
import hmac
import html
import json
import os
import re
import resource
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("EFFDL_DATA", Path.home() / "effdl-bench"))
PORT = int(os.environ.get("EFFDL_PORT", "8000"))
THRESHOLD = float(os.environ.get("EFFDL_THRESHOLD", "0.90"))  # accuracy needed to be ranked
MAX_MB = 64
MAX_QUEUE = 40
MAX_PENDING_PER_GROUP = 2
JOB_TIMEOUT = 1500        # seconds, whole measurement
JOB_MEMORY = 3 * 1024**3  # bytes of address space for the measurement process
GROUP_RE = re.compile(r"^[A-Za-z0-9_-]{2,30}$")

DATA.mkdir(parents=True, exist_ok=True)
(DATA / "soumissions").mkdir(exist_ok=True)
DB = DATA / "bench.sqlite"
CODE_FILE = DATA / "code.txt"
TESTSET = DATA / "cifar10_test.npz"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = (MAX_MB + 1) * 1024 * 1024
wake = threading.Event()


@contextlib.contextmanager
def db():
    """Une connexion à la base : validée puis fermée en sortie (`with sqlite3.connect()` seul ne ferme pas)."""
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()


def init_db():
    with db() as con:
        con.execute(
            """create table if not exists soumission (
                 id integer primary key autoincrement,
                 groupe text not null, fichier text not null, sha256 text not null,
                 recu real not null, debut real, fin real,
                 etat text not null,          -- queued, running, done, failed
                 resultat text                -- JSON from mesure.py
               )"""
        )
        con.execute("update soumission set etat='queued', debut=null where etat='running'")


def class_code():
    try:
        return CODE_FILE.read_text().strip()
    except FileNotFoundError:
        return ""


def as_dict(row):
    d = {k: row[k] for k in ("id", "groupe", "fichier", "sha256", "recu", "debut", "fin", "etat")}
    d["resultat"] = json.loads(row["resultat"]) if row["resultat"] else None
    return d


def position(con, sid):
    return con.execute(
        "select count(*) from soumission where etat in ('queued','running') and id < ?", (sid,)
    ).fetchone()[0]


# ---------------------------------------------------------------- worker

def limits():
    resource.setrlimit(resource.RLIMIT_AS, (JOB_MEMORY, JOB_MEMORY))
    os.setsid()


def measure(path):
    try:
        proc = subprocess.run(
            [sys.executable, str(HERE / "mesure.py"), str(path), str(TESTSET)],
            capture_output=True, text=True, timeout=JOB_TIMEOUT, preexec_fn=limits,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"measurement stopped after {JOB_TIMEOUT // 60} minutes"}
    lines = proc.stdout.strip().splitlines()
    try:
        return json.loads(lines[-1])
    except Exception:
        print("mesure.py failed:", proc.returncode, proc.stderr[-2000:], flush=True)
        if proc.returncode < 0:
            return {"ok": False, "error": "the measurement process was killed (memory limit or crash in onnxruntime)"}
        return {"ok": False, "error": "the measurement process failed (see the teacher)"}


def worker():
    while True:
        with db() as con:
            row = con.execute("select * from soumission where etat='queued' order by id limit 1").fetchone()
            if row:
                con.execute("update soumission set etat='running', debut=? where id=?", (time.time(), row["id"]))
        if not row:
            wake.wait(timeout=5)
            wake.clear()
            continue
        result = measure(DATA / "soumissions" / f"{row['id']}.onnx")
        with db() as con:
            con.execute(
                "update soumission set etat=?, fin=?, resultat=? where id=?",
                ("done" if result.get("ok") else "failed", time.time(), json.dumps(result), row["id"]),
            )
        print(f"submission {row['id']} ({row['groupe']}): {json.dumps(result)[:300]}", flush=True)


# ---------------------------------------------------------------- API

def error(message, status=400):
    return jsonify({"ok": False, "error": message}), status


@app.errorhandler(413)
def too_large(_):
    return error(f"file larger than {MAX_MB} MB", 413)


@app.post("/api/submit")
def submit():
    code = class_code()
    if not code:
        return error("submissions are closed", 403)
    if not hmac.compare_digest(request.form.get("code", "").strip().encode(), code.encode()):
        time.sleep(1)  # slows down guessing
        return error("wrong class code", 403)
    groupe = request.form.get("group", "").strip()
    if not GROUP_RE.match(groupe):
        return error("group name: 2 to 30 characters among letters, digits, '-' and '_'")
    f = request.files.get("file")
    if f is None:
        return error("no file")
    raw = f.read()
    if len(raw) < 16:
        return error("empty file")
    if len(raw) > MAX_MB * 1024 * 1024:
        return error(f"file larger than {MAX_MB} MB", 413)
    sha = hashlib.sha256(raw).hexdigest()
    name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(f.filename or "model.onnx"))[:80]
    with db() as con:
        same = con.execute(
            "select id from soumission where groupe=? and sha256=? and etat!='failed'", (groupe, sha)
        ).fetchone()
        if same:
            return jsonify({"ok": True, "id": same["id"], "duplicate": True, "position": position(con, same["id"])})
        waiting = con.execute("select count(*) from soumission where etat in ('queued','running')").fetchone()[0]
        if waiting >= MAX_QUEUE:
            return error("the queue is full, try again in a few minutes", 429)
        mine = con.execute(
            "select count(*) from soumission where etat in ('queued','running') and groupe=?", (groupe,)
        ).fetchone()[0]
        if mine >= MAX_PENDING_PER_GROUP:
            return error(f"your group already has {mine} submissions waiting", 429)
        cur = con.execute(
            "insert into soumission (groupe, fichier, sha256, recu, etat) values (?,?,?,?, 'pending')",
            (groupe, name, sha, time.time()),
        )
        sid = cur.lastrowid
        (DATA / "soumissions" / f"{sid}.onnx").write_bytes(raw)
        con.execute("update soumission set etat='queued' where id=?", (sid,))
        pos = position(con, sid)
    wake.set()
    return jsonify({"ok": True, "id": sid, "position": pos})


@app.get("/api/submission/<int:sid>")
def submission(sid):
    with db() as con:
        row = con.execute("select * from soumission where id=?", (sid,)).fetchone()
        if not row:
            return error("unknown submission", 404)
        d = as_dict(row)
        d["position"] = position(con, sid) if row["etat"] in ("queued", "running") else 0
    d["ok"] = True
    return jsonify(d)


def leaderboard():
    """Best submission of each group: ranked ones (accuracy >= threshold) by latency,
    then the others by accuracy."""
    with db() as con:
        rows = [as_dict(r) for r in con.execute("select * from soumission where etat='done' order by id")]
    best = {}
    for r in rows:
        res = r["resultat"]
        ranked = res["accuracy"] >= THRESHOLD
        key = (0, res["latency_ms"]) if ranked else (1, -res["accuracy"])
        if r["groupe"] not in best or key < best[r["groupe"]][0]:
            best[r["groupe"]] = (key, r, ranked)
    out = []
    for key, r, ranked in sorted(best.values(), key=lambda t: t[0]):
        out.append({"group": r["groupe"], "id": r["id"], "file": r["fichier"], "ranked": ranked,
                    "submissions": sum(1 for x in rows if x["groupe"] == r["groupe"]), **r["resultat"]})
    return out


@app.get("/api/leaderboard")
def api_leaderboard():
    return jsonify({"ok": True, "threshold": THRESHOLD, "leaderboard": leaderboard()})


# ---------------------------------------------------------------- page

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>EFFDL Raspberry Pi benchmark</title>
<style>
body{font-family:system-ui,sans-serif;margin:1.5rem auto;max-width:1000px;padding:0 1rem;color:#222}
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:2rem}
table{border-collapse:collapse;width:100%;font-size:.92rem}
th,td{padding:.35rem .6rem;border-bottom:1px solid #ddd;text-align:right;white-space:nowrap}
th:nth-child(2),td:nth-child(2){text-align:left}
tr.out td{color:#888}.err{color:#b00;white-space:normal;text-align:left}
form{display:flex;flex-wrap:wrap;gap:.6rem;align-items:center}
input,button{font-size:1rem;padding:.3rem .5rem}
#msg{margin-top:.6rem}code{background:#f2f2f2;padding:.1rem .3rem}
.note{color:#555;font-size:.9rem}
</style></head><body>
<h1>Efficient Deep Learning: Raspberry Pi 5 benchmark</h1>
<p class="note">CIFAR-10 test set (10,000 images). Latency: one image, one thread, one Cortex-A76 core,
median of __RUNS__ runs. Throughput: whole test set, 4 threads. Memory: what loading and running the model
adds to the process. Ranked: accuracy of at least __THR__ %, fastest first. Click a group for the details.</p>
__BODY__
<h2>Submit a model</h2>
<form id="f">
<input name="group" placeholder="group name" required pattern="[A-Za-z0-9_-]{2,30}">
<input name="code" placeholder="class code" required>
<input name="file" type="file" accept=".onnx" required>
<button>Submit</button>
</form>
<div id="msg" class="note">Or from a terminal: <code>python submit.py trained-model.onnx --group NAME --code CODE</code></div>
<script>
const f=document.getElementById('f'),msg=document.getElementById('msg');
for(const k of ['group','code']){const el=f.elements[k];el.value=localStorage.getItem('effdl_'+k)||'';}
let busy=false;
f.addEventListener('submit',async e=>{e.preventDefault();busy=true;
  for(const k of ['group','code'])localStorage.setItem('effdl_'+k,f.elements[k].value);
  msg.textContent='Uploading...';
  try{const r=await fetch('api/submit',{method:'POST',body:new FormData(f)});const j=await r.json();
    if(!j.ok){msg.textContent='Refused: '+j.error;busy=false;return;}
    msg.textContent='Submission '+j.id+' received'+(j.duplicate?' (already submitted)':'')+', '+j.position+' before it in the queue.';
    setTimeout(()=>location.reload(),3000);
  }catch(err){msg.textContent='Upload failed: '+err;busy=false;}});
setInterval(()=>{if(!busy&&!f.elements.file.value)location.reload();},15000);
</script></body></html>"""


def scatter():
    """Accuracy against latency, every measured submission, as an inline SVG."""
    with db() as con:
        rows = [as_dict(r) for r in con.execute("select * from soumission where etat='done' order by id")]
    pts = [(r["resultat"]["latency_ms"], r["resultat"]["accuracy"] * 100, r) for r in rows]
    pts = [p for p in pts if p[0] > 0]
    if len(pts) < 2:
        return ""
    import math
    W, H, L, R, T, B = 900, 360, 55, 15, 15, 40
    lo = math.log10(min(p[0] for p in pts)) - 0.1
    hi = math.log10(max(p[0] for p in pts)) + 0.1
    ymin = max(0.0, min(min(p[1] for p in pts), THRESHOLD * 100) - 3)
    ymax = 100.0
    X = lambda v: L + (math.log10(v) - lo) / (hi - lo) * (W - L - R)
    Y = lambda v: T + (ymax - v) / (ymax - ymin) * (H - T - B)
    groups = sorted({p[2]["groupe"] for p in pts})
    colors = ["#1f78b4", "#33a02c", "#e31a1c", "#ff7f00", "#6a3d9a", "#b15928", "#a6cee3", "#b2df8a",
              "#fb9a99", "#fdbf6f", "#cab2d6", "#777777"]
    out = [f"<h2>Accuracy against latency (all measured models)</h2>"
           f"<svg viewBox='0 0 {W} {H}' style='width:100%;font-size:11px;font-family:system-ui'>"
           f"<rect x='{L}' y='{T}' width='{W - L - R}' height='{H - T - B}' fill='none' stroke='#bbb'/>"]
    y = THRESHOLD * 100
    out.append(f"<line x1='{L}' x2='{W - R}' y1='{Y(y):.1f}' y2='{Y(y):.1f}' stroke='#b00' stroke-dasharray='4 3'/>")
    step = 10 if ymax - ymin > 40 else 5 if ymax - ymin > 15 else 2
    v = math.ceil(ymin / step) * step
    while v <= ymax:
        out.append(f"<text x='{L - 6}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v:.0f} %</text>")
        v += step
    for dec in range(math.floor(lo), math.ceil(hi) + 1):
        for m in (1, 2, 5):
            t = m * 10 ** dec
            if lo <= math.log10(t) <= hi:
                out.append(f"<text x='{X(t):.1f}' y='{H - B + 15}' text-anchor='middle'>{t:g} ms</text>"
                           f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{T}' y2='{H - B}' stroke='#eee'/>")
    for lat, acc, r in pts:
        c = colors[groups.index(r["groupe"]) % len(colors)]
        out.append(f"<a href='s/{r['id']}'><circle cx='{X(lat):.1f}' cy='{Y(acc):.1f}' r='5' fill='{c}' fill-opacity='.8'>"
                   f"<title>{html.escape(r['groupe'])} #{r['id']}: {acc:.2f} %, {lat:.2f} ms</title></circle></a>")
    out.append(f"<text x='{(L + W - R) / 2}' y='{H - 5}' text-anchor='middle'>latency per image (log scale)</text></svg>")
    out.append("<p class='note'>" + " ".join(
        f"<span style='color:{colors[i % len(colors)]}'>&#9679;</span> {html.escape(g)}" for i, g in enumerate(groups)) + "</p>")
    return "".join(out)


DETAIL = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex">
<title>Submission __ID__</title><style>
body{font-family:system-ui,sans-serif;margin:1.5rem auto;max-width:700px;padding:0 1rem;color:#222}
h1{font-size:1.3rem}h2{font-size:1.05rem;margin-top:1.6rem}
table{border-collapse:collapse;width:100%}td{padding:.3rem .6rem;border-bottom:1px solid #ddd}
td:last-child{text-align:right}.bar{background:#1f78b4;height:.8rem;display:inline-block}
.err{color:#b00}.note{color:#555;font-size:.9rem}</style></head><body>
<p><a href="../">Back to the leaderboard</a></p>__BODY__</body></html>"""


@app.get("/s/<int:sid>")
def detail(sid):
    e = html.escape
    with db() as con:
        row = con.execute("select * from soumission where id=?", (sid,)).fetchone()
        if not row:
            return "unknown submission", 404
        r = as_dict(row)
        pos = position(con, sid)
    res = r["resultat"] or {}
    p = [f"<h1>Submission {sid}, group {e(r['groupe'])}</h1>",
         f"<p class='note'>{e(r['fichier'])}, received {time.strftime('%d/%m %H:%M:%S', time.localtime(r['recu']))}, "
         f"sha256 {r['sha256'][:12]}</p>"]
    if r["etat"] in ("queued", "running"):
        p.append(f"<p>{'Being measured' if r['etat'] == 'running' else f'Waiting, {pos} before it'}.</p>"
                 "<script>setTimeout(()=>location.reload(),5000)</script>")
    elif r["etat"] == "failed":
        p.append(f"<p class='err'>Refused: {e(res.get('error', ''))}</p>")
    else:
        rows = [
            ("Accuracy (10,000 test images)", f"{res['accuracy'] * 100:.2f} %"),
            ("Latency, 1 image, 1 thread (median)", f"{res['latency_ms']:.3f} ms"),
            ("Latency, 90th percentile", f"{res['latency_p90_ms']:.3f} ms"),
            ("Throughput, 4 threads", f"{res['throughput_ips']:.0f} images/s"),
            ("Memory added by the model", f"{res['memory_mb']:.1f} MB"),
            ("File size", f"{res['size_bytes'] / 1e6:.3f} MB"),
            ("Parameters stored in the file", fmt_params(res["params"])),
            ("Non-zero parameters", fmt_params(res["nonzero_params"])),
            ("Graph nodes", str(res["nodes"])),
            ("Batch dimension", "dynamic" if res["batch"] is None else str(res["batch"])),
            ("Board temperature, before and after", f"{res['temp_before']} / {res['temp_after']} °C"),
        ]
        p.append("<table>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</table>")
        if res.get("throttled") not in ("0x0", "", None):
            p.append(f"<p class='err'>The board reported throttling ({e(res['throttled'])}): timings may be pessimistic.</p>")
        if res.get("time_per_op"):
            p.append("<h2>Where the time goes (share of inference time per operator)</h2><table>")
            for op, share in res["time_per_op"].items():
                n = res["ops"].get(op, "")
                p.append(f"<tr><td>{e(op)} <span class='note'>{'x' + str(n) if n else ''}</span></td>"
                         f"<td><span class='bar' style='width:{share * 200:.0f}px'></span> {share * 100:.1f} %</td></tr>")
            p.append("</table><p class='note'>Operators as onnxruntime runs them, after its own graph optimisations.</p>")
    return DETAIL.replace("__ID__", str(sid)).replace("__BODY__", "\n".join(p))


def fmt_params(n):
    return f"{n:,}".replace(",", " ")


@app.get("/")
def page():
    e = html.escape
    parts = []
    board = leaderboard()
    parts.append("<h2>Leaderboard (best model of each group)</h2>")
    if board:
        parts.append("<table><tr><th>#</th><th>Group</th><th>Accuracy</th><th>Latency</th>"
                     "<th>Throughput</th><th>Memory</th><th>File size</th><th>Parameters</th><th>Non-zero</th><th>Tries</th></tr>")
        rank = 0
        for b in board:
            rank += 1
            parts.append(
                f"<tr class='{'' if b['ranked'] else 'out'}'><td>{rank if b['ranked'] else ''}</td>"
                f"<td><a href='s/{b['id']}'>{e(b['group'])}</a></td>"
                f"<td>{b['accuracy'] * 100:.2f} %</td><td>{b['latency_ms']:.2f} ms</td>"
                f"<td>{b['throughput_ips']:.0f} img/s</td><td>{b['memory_mb']:.1f} MB</td>"
                f"<td>{b['size_bytes'] / 1e6:.2f} MB</td>"
                f"<td>{fmt_params(b['params'])}</td><td>{fmt_params(b['nonzero_params'])}</td><td>{b['submissions']}</td></tr>")
        parts.append("</table>")
        parts.append(scatter())
    else:
        parts.append("<p class='note'>No measured model yet.</p>")

    with db() as con:
        recent = [as_dict(r) for r in con.execute("select * from soumission order by id desc limit 25")]
    parts.append("<h2>Latest submissions</h2>")
    if recent:
        parts.append("<table><tr><th>Id</th><th>Group</th><th>Received</th><th>State</th><th>Accuracy</th><th>Latency</th><th>Parameters</th></tr>")
        for r in recent:
            when = time.strftime("%H:%M:%S", time.localtime(r["recu"]))
            res = r["resultat"] or {}
            if r["etat"] == "done":
                cells = (f"<td>done</td><td>{res['accuracy'] * 100:.2f} %</td><td>{res['latency_ms']:.2f} ms</td>"
                         f"<td>{fmt_params(res['params'])}</td>")
            elif r["etat"] == "failed":
                cells = f"<td>refused</td><td colspan='3' class='err'>{e(res.get('error', ''))}</td>"
            else:
                cells = f"<td>{'measuring' if r['etat'] == 'running' else 'waiting'}</td><td></td><td></td><td></td>"
            parts.append(f"<tr><td><a href='s/{r['id']}'>{r['id']}</a></td><td>{e(r['groupe'])}</td><td>{when}</td>{cells}</tr>")
        parts.append("</table>")
    else:
        parts.append("<p class='note'>Nothing yet.</p>")
    body = "\n".join(parts)
    return (PAGE.replace("__BODY__", body).replace("__THR__", f"{THRESHOLD * 100:.0f}").replace("__RUNS__", "200"))


def main():
    if not TESTSET.exists():
        sys.exit(f"missing test set: {TESTSET}")
    init_db()
    threading.Thread(target=worker, daemon=True).start()
    from waitress import serve
    print(f"EFFDL bench on port {PORT}, data in {DATA}, class code {'set' if class_code() else 'MISSING: submissions closed'}", flush=True)
    serve(app, host="0.0.0.0", port=PORT, threads=8, max_request_body_size=1024**3)


if __name__ == "__main__":
    main()
