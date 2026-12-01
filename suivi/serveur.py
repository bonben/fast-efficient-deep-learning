"""Page du cours et suivi des entraînements de la classe (remplace Weights & Biases).

Tourne sur la machine de l'enseignant, sans dépendance (bibliothèque standard de Python).

    /                 page du cours : boutons Cours, Quiz, Résultats, Dépôt ONNX
    /cours            supports (les PDF de cours/*/)
    /resultats        tous les entraînements de la classe : nuage de points, fiche au survol, tableau
    /api/...          reçoit les entraînements envoyés par main.py, sert les données à la page

Données dans suivi/data/ : suivi.sqlite, onnx/<id>.onnx, code.txt (code de la classe).
Lancement : python3 suivi/serveur.py [port]   (8796 par défaut)
"""
import hmac
import html
import json
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
DATA = os.path.join(ICI, "data")
ONNX = os.path.join(DATA, "onnx")
os.makedirs(ONNX, exist_ok=True)
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8796
TITRE = "Efficient Deep Learning"
SOUS_TITRE = "ENSEIRB-MATMECA, décembre 2026"
ADRESSE = os.environ.get("EFFDL_ADRESSE", "https://roustam.tail998fff.ts.net:10000")  # celle du QR code (qr.svg)
LIEN_QUIZ = os.environ.get("EFFDL_QUIZ", "quiz/")
LIEN_BANC = os.environ.get("EFFDL_BANC", "https://roustam.tail998fff.ts.net:8443")
ONNX_MAX = 64 * 1024 * 1024
VERROU = threading.Lock()


def base():
    db = sqlite3.connect(os.path.join(DATA, "suivi.sqlite"), timeout=10)
    db.row_factory = sqlite3.Row
    return db


with base() as db:
    db.execute("""CREATE TABLE IF NOT EXISTS run(
        id TEXT PRIMARY KEY, cle TEXT, groupe TEXT, debut REAL, maj REAL, fin REAL,
        config TEXT, params INTEGER, mac INTEGER, final REAL, cmd TEXT, diff TEXT, machine TEXT, note TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS epoque(
        run TEXT, epoque INTEGER, train_loss REAL, test_loss REAL, train_acc REAL, test_acc REAL, lr REAL, secondes REAL,
        PRIMARY KEY(run, epoque))""")


def code_classe():
    try:
        return open(os.path.join(DATA, "code.txt")).read().strip()
    except OSError:
        return ""


def supports():
    """Les PDF de cours/<dossier>/<dossier>.pdf, dans l'ordre des noms."""
    d = os.path.join(RACINE, "cours")
    out = []
    for nom in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        p = os.path.join(d, nom, nom + ".pdf")
        if os.path.isfile(p):
            out.append((nom, p))
    return out


def liste_runs():
    with base() as db:
        runs = [dict(r) for r in db.execute(
            "SELECT id, groupe, debut, maj, fin, config, params, mac, final, cmd, machine, note, diff != '' AS modifie FROM run ORDER BY debut")]
        hist = {}
        for e in db.execute("SELECT * FROM epoque ORDER BY run, epoque"):
            hist.setdefault(e["run"], []).append(
                [e["epoque"], e["train_loss"], e["test_loss"], e["train_acc"], e["test_acc"], e["secondes"]])
    for r in runs:
        r["config"] = json.loads(r["config"] or "{}")
        r["hist"] = hist.get(r["id"], [])
        r["onnx"] = os.path.isfile(os.path.join(ONNX, r["id"] + ".onnx"))
    return {"maintenant": time.time(), "runs": runs}


STYLE = """
:root{--bg:#fbfcfd;--panel:#fff;--fg:#17222b;--muted:#5d6b76;--rule:#dfe5ea;--p1:rgb(31,120,180);--p2:rgb(166,206,227);
--p3:rgb(51,160,44);--p7:rgb(255,127,0);--p9:rgb(106,61,154)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font-family:"Segoe UI",system-ui,sans-serif;font-size:17px}
.wrap{max-width:760px;margin:0 auto;padding:28px 16px}h1{font-size:1.7rem;margin:0}p.sous{color:var(--muted);margin:.3rem 0 1.6rem}
a.btn{display:block;background:var(--panel);border:1px solid var(--rule);border-left:8px solid var(--c);border-radius:6px;
padding:18px 20px;margin:14px 0;text-decoration:none;color:var(--fg)}a.btn b{font-size:1.3rem;display:block}
a.btn span{color:var(--muted);font-size:.95rem}a.btn:hover{border-color:var(--c)}a{color:var(--p1)}
p.qr{text-align:center;color:var(--muted);margin-top:28px}p.qr img{width:min(340px,80%);height:auto}
"""


def page(titre, corps):
    return (f"<!doctype html><html lang=fr><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(titre)}</title><style>{STYLE}</style><div class=wrap>{corps}</div></html>")


def accueil():
    return page(TITRE, f"""<h1>{TITRE}</h1><p class=sous>{SOUS_TITRE}</p>
<a class=btn style="--c:var(--p1)" href="cours"><b>Cours</b><span>Les supports projetés en séance</span></a>
<a class=btn style="--c:var(--p7)" href="{LIEN_QUIZ}"><b>Quiz</b><span>Répondre aux questions posées pendant le cours</span></a>
<a class=btn style="--c:var(--p3)" href="resultats"><b>Résultats</b><span>Tous les entraînements de la classe : courbes, architectures, commandes</span></a>
<a class=btn style="--c:var(--p9)" href="{LIEN_BANC}"><b>Dépôt ONNX</b><span>Mesure sur la Raspberry Pi 5 et classement</span></a>
<p class=qr><img src="qr.svg" alt="QR code de cette page"><br>{ADRESSE}</p>""")


def page_cours():
    s = supports()
    items = "".join(f'<a class=btn style="--c:var(--p1)" href="cours/{n}.pdf"><b>{html.escape(n.capitalize())}</b>'
                    f'<span>PDF, mis à jour le {time.strftime("%d/%m à %H h %M", time.localtime(os.path.getmtime(p)))}</span></a>'
                    for n, p in s) or "<p>Aucun support pour l'instant.</p>"
    return page("Cours", f"<h1>Cours</h1><p class=sous><a href='./'>Retour</a></p>{items}")


class Handler(BaseHTTPRequestHandler):
    server_version = "suivi"

    def log_message(self, *a):
        pass

    def envoi(self, corps, type_="text/html; charset=utf-8", code=200, cache=False):
        if isinstance(corps, (dict, list)):
            corps, type_ = json.dumps(corps), "application/json"
        if isinstance(corps, str):
            corps = corps.encode()
        self.send_response(code)
        self.send_header("Content-Type", type_)
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "max-age=300" if cache else "no-store")
        self.end_headers()
        self.wfile.write(corps)

    def fichier(self, chemin, type_):
        try:
            with open(chemin, "rb") as f:
                self.envoi(f.read(), type_)
        except OSError:
            self.envoi("absent", code=404)

    def do_GET(self):
        u = urlparse(self.path)
        c = u.path.rstrip("/") or "/"
        if c == "/":
            return self.envoi(accueil())
        if c == "/qr.svg":
            return self.fichier(os.path.join(ICI, "qr.svg"), "image/svg+xml")
        if c == "/cours":
            return self.envoi(page_cours())
        m = re.fullmatch(r"/cours/([\w-]+)\.pdf", c)
        if m:
            p = dict(supports()).get(m.group(1))
            return self.fichier(p, "application/pdf") if p else self.envoi("absent", code=404)
        if c == "/resultats":
            return self.fichier(os.path.join(ICI, "resultats.html"), "text/html; charset=utf-8")
        if c == "/api/runs":
            return self.envoi(liste_runs())
        m = re.fullmatch(r"/api/diff/(\w+)", c)
        if m:
            with base() as db:
                r = db.execute("SELECT diff FROM run WHERE id=?", (m.group(1),)).fetchone()
            return self.envoi(r["diff"] if r else "", "text/plain; charset=utf-8")
        m = re.fullmatch(r"/onnx/(\w+)\.onnx", c)
        if m:
            return self.fichier(os.path.join(ONNX, m.group(1) + ".onnx"), "application/octet-stream")
        self.envoi("absent", code=404)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        if n > ONNX_MAX:
            return self.envoi({"erreur": "trop gros"}, code=413)
        corps = self.rfile.read(n)
        if u.path == "/api/onnx":
            q = parse_qs(u.query)
            run = self.run_autorise(q.get("id", [""])[0], q.get("cle", [""])[0])
            if not run:
                return self.envoi({"erreur": "run inconnu"}, code=403)
            with open(os.path.join(ONNX, run + ".onnx"), "wb") as f:
                f.write(corps)
            return self.envoi({"ok": True})
        try:
            d = json.loads(corps)
        except ValueError:
            return self.envoi({"erreur": "JSON attendu"}, code=400)
        if u.path == "/api/debut":
            code = code_classe()
            if not code:
                return self.envoi({"erreur": "le suivi est fermé (pas de code de classe)"}, code=403)
            if not hmac.compare_digest(str(d.get("code", "")).strip().encode(), code.encode()):
                return self.envoi({"erreur": "mauvais code de classe"}, code=403)
            groupe = re.sub(r"\s+", " ", str(d.get("group", ""))).strip()[:30]
            if not groupe:
                return self.envoi({"erreur": "nom de groupe manquant"}, code=400)
            run, cle, t = secrets.token_hex(4), secrets.token_hex(8), time.time()
            with VERROU, base() as db:
                db.execute("INSERT INTO run VALUES(?,?,?,?,?,NULL,?,?,?,NULL,?,?,?,?)",
                           (run, cle, groupe, t, t, json.dumps(d.get("config", {})), int(d.get("params") or 0),
                            int(d.get("mac") or 0), str(d.get("cmd", ""))[:2000], str(d.get("diff", ""))[:300000],
                            str(d.get("machine", ""))[:60], str(d.get("note", ""))[:500]))
            return self.envoi({"id": run, "cle": cle})
        run = self.run_autorise(str(d.get("id", "")), str(d.get("cle", "")))
        if not run:
            return self.envoi({"erreur": "run inconnu"}, code=403)
        f = lambda k: float(d[k]) if d.get(k) is not None else None
        if u.path == "/api/epoque":
            with VERROU, base() as db:
                db.execute("INSERT OR REPLACE INTO epoque VALUES(?,?,?,?,?,?,?,?)",
                           (run, int(d.get("epoch", 0)), f("train_loss"), f("test_loss"), f("train_accuracy"),
                            f("test_accuracy"), f("lr"), f("seconds")))
                db.execute("UPDATE run SET maj=? WHERE id=?", (time.time(), run))
            return self.envoi({"ok": True})
        if u.path == "/api/fin":
            with VERROU, base() as db:
                db.execute("UPDATE run SET fin=?, maj=?, final=? WHERE id=?", (time.time(), time.time(), f("final_accuracy"), run))
            return self.envoi({"ok": True})
        self.envoi({"erreur": "absent"}, code=404)

    def run_autorise(self, run, cle):
        with base() as db:
            r = db.execute("SELECT cle FROM run WHERE id=?", (run,)).fetchone()
        return run if r and hmac.compare_digest(r["cle"].encode(), cle.encode()) else None


if __name__ == "__main__":
    print(f"suivi sur le port {PORT}, code de classe {'présent' if code_classe() else 'ABSENT : suivi fermé'}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
