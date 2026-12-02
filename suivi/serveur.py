"""Page du cours et suivi des entraînements de la classe (remplace Weights & Biases).

Tourne sur la machine de l'enseignant, sans dépendance (bibliothèque standard de Python).

    /                 page du cours : boutons Cours, Quiz, Résultats, Dépôt ONNX
    /cours            supports (les PDF de cours/*/)
    /resultats        tous les entraînements de la classe : nuage de points, fiche au survol, tableau
    /prof?cle=...     page de l'enseignant : lien vers le pilotage du quiz, composition des groupes (clé dans data/cle.txt)
    /api/...          reçoit les entraînements envoyés par main.py, sert les données à la page

Données dans suivi/data/ : suivi.sqlite, onnx/<id>.onnx, code.txt (code de la classe).
Lancement : python3 suivi/serveur.py [port]   (8796 par défaut)
"""
import gzip
import hashlib
import hmac
import html
import json
import math
import os
import re
import secrets
import contextlib
import sqlite3
import sys
import threading
import time
import urllib.request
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
BANC_LOCAL = os.environ.get("EFFDL_BANC_LOCAL", "http://192.168.60.227:8000")  # le banc, vu depuis cette machine
ONNX_MAX = 64 * 1024 * 1024
VERROU = threading.Lock()


@contextlib.contextmanager
def base():
    """Une connexion à la base : validée puis fermée en sortie (`with sqlite3.connect()` seul ne ferme pas)."""
    db = sqlite3.connect(os.path.join(DATA, "suivi.sqlite"), timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


with base() as db:
    db.execute("""CREATE TABLE IF NOT EXISTS run(
        id TEXT PRIMARY KEY, cle TEXT, groupe TEXT, debut REAL, maj REAL, fin REAL,
        config TEXT, params INTEGER, mac INTEGER, final REAL, cmd TEXT, diff TEXT, machine TEXT, note TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS epoque(
        run TEXT, epoque INTEGER, train_loss REAL, test_loss REAL, train_acc REAL, test_acc REAL, lr REAL, secondes REAL,
        PRIMARY KEY(run, epoque))""")
    # mesures du banc Raspberry Pi, rattachées aux entraînements par l'empreinte du fichier ONNX
    db.execute("CREATE TABLE IF NOT EXISTS mesure(sid INTEGER PRIMARY KEY, sha256 TEXT, groupe TEXT, etat TEXT, resultat TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS membre(groupe TEXT, etudiant TEXT PRIMARY KEY)")  # qui est sur quel poste
    if "sha256" not in [c[1] for c in db.execute("PRAGMA table_info(run)")]:
        db.execute("ALTER TABLE run ADD COLUMN sha256 TEXT")
        for nom in os.listdir(ONNX):
            with open(os.path.join(ONNX, nom), "rb") as f:
                db.execute("UPDATE run SET sha256=? WHERE id=?", (hashlib.sha256(f.read()).hexdigest(), nom[:-5]))
    if "supprime" not in [c[1] for c in db.execute("PRAGMA table_info(run)")]:
        db.execute("ALTER TABLE run ADD COLUMN supprime REAL")  # date du retrait de la page (rien n'est effacé)


def code_classe():
    try:
        return open(os.path.join(DATA, "code.txt")).read().strip()
    except OSError:
        return ""


def groupes_admis():
    """Noms de groupe acceptés : une ligne par nom dans data/groupes.txt. Sans ce fichier, tout nom est accepté."""
    try:
        with open(os.path.join(DATA, "groupes.txt")) as f:
            return [l.strip() for l in f if l.strip()]
    except OSError:
        return []


def lignes(nom):
    try:
        with open(os.path.join(DATA, nom)) as f:
            return [l.strip() for l in f if l.strip()]
    except OSError:
        return []


def cle_prof():
    return (lignes("cle.txt") or [""])[0]


def etat_groupes():
    """Pour la page de l'enseignant : postes, étudiants (data/etudiants.txt), composition des groupes, runs reçus."""
    with base() as db:
        membres = {}
        for m in db.execute("SELECT groupe, etudiant FROM membre ORDER BY rowid"):
            membres.setdefault(m["groupe"], []).append(m["etudiant"])
        runs = {r["groupe"]: r["n"] for r in db.execute("SELECT groupe, count(*) AS n FROM run GROUP BY groupe")}
    return {"postes": [g for g in groupes_admis() if g != "prof"], "etudiants": lignes("etudiants.txt"),
            "membres": membres, "runs": runs}


PAGE_PROF = """<h1>Enseignant</h1><p class=sous><a href="./">Page du cours</a></p>
<a class=btn style="--c:var(--p7)" href="quiz/prof?cle=CLE"><b>Quiz</b><span>Piloter les questions, écran à projeter</span></a>
<a class=btn style="--c:var(--p3)" href="resultats"><b>Résultats</b><span>Les entraînements de la classe</span></a>
<h2>Groupes</h2>
<p class=sous id=bilan></p>
<table id=t></table>
<style>h2{margin:1.6rem 0 .2rem}table{border-collapse:collapse;width:100%}td{padding:5px 6px;border-bottom:1px solid var(--rule)}
td:first-child{font-weight:600;white-space:nowrap}select{font:inherit;padding:4px;max-width:100%;width:100%}
.n{color:var(--muted);font-size:.85rem;white-space:nowrap}.ok{color:var(--p3)}.wrap{max-width:980px}</style>
<script>
const K="CLE";let E={};
async function charge(){E=await (await fetch("api/groupes?cle="+K)).json();dessine()}
function dessine(){
  const pris=new Set(Object.values(E.membres).flat());
  document.getElementById("bilan").textContent=pris.size+" étudiants placés sur "+E.etudiants.length+". Restent : "+(E.etudiants.filter(e=>!pris.has(e)).join(", ")||"personne")+".";
  document.getElementById("t").innerHTML=E.postes.map(p=>{const m=E.membres[p]||[];
    return "<tr><td>"+p+"</td>"+[0,1].map(i=>"<td><select data-p='"+p+"' data-i='"+i+"'><option value=''>étudiant "+(i+1)+"</option>"+
      E.etudiants.filter(e=>!pris.has(e)||e===m[i]).map(e=>"<option"+(e===m[i]?" selected":"")+">"+e+"</option>").join("")+"</select></td>").join("")+
      "<td class='n"+(E.runs[p]?" ok":"")+"'>"+(E.runs[p]?E.runs[p]+" run"+(E.runs[p]>1?"s":""):"aucun run")+"</td></tr>"}).join("");
}
document.getElementById("t").addEventListener("change",async ev=>{
  const p=ev.target.dataset.p,m=[...document.querySelectorAll("select[data-p='"+p+"']")].map(s=>s.value).filter(Boolean);
  E=await (await fetch("api/groupes?cle="+K,{method:"POST",body:JSON.stringify({poste:p,membres:m})})).json();dessine()});
charge();setInterval(()=>{if(!document.activeElement||document.activeElement.tagName!=="SELECT")charge()},5000);
</script>"""


def supports():
    """Les PDF de cours/<dossier>/<dossier>.pdf, dans l'ordre des noms."""
    d = os.path.join(RACINE, "cours")
    out = []
    for nom in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        p = os.path.join(d, nom, nom + ".pdf")
        if os.path.isfile(p):
            out.append((nom, p))
    return out


def releve_banc():
    """Recopie les soumissions du banc de mesure, toutes les 15 s, en parcourant leurs identifiants."""
    while True:
        try:
            with base() as db:
                finis = {r["sid"] for r in db.execute("SELECT sid FROM mesure WHERE etat IN ('done', 'failed')")}
            sid, absents = 1, 0
            while absents < 20:  # les identifiants ont des trous : on s'arrête après 20 absents de suite
                if sid not in finis:
                    try:
                        with urllib.request.urlopen(f"{BANC_LOCAL}/api/submission/{sid}", timeout=5) as r:
                            d = json.loads(r.read())
                    except urllib.error.HTTPError:
                        sid, absents = sid + 1, absents + 1
                        continue
                    with VERROU, base() as db:
                        db.execute("INSERT OR REPLACE INTO mesure VALUES(?,?,?,?,?)",
                                   (sid, d.get("sha256"), d.get("groupe"), d.get("etat"), json.dumps(d.get("resultat"))))
                sid, absents = sid + 1, 0
        except Exception as e:
            print("relevé du banc :", type(e).__name__, e, flush=True)
        time.sleep(15)


def liste_runs(depuis=0):
    """Tous les entraînements. Les courbes (hist) ne sont jointes que pour ceux qui ont bougé depuis `depuis` :
    le navigateur garde les autres, ce qui évite de renvoyer 1 Mo toutes les 10 s à chaque page ouverte."""
    with base() as db:
        runs = [dict(r) for r in db.execute(
            "SELECT id, groupe, debut, maj, fin, config, params, mac, final, cmd, machine, note, sha256, diff != '' AS modifie FROM run WHERE supprime IS NULL ORDER BY debut")]
        mesures = {}
        for m in db.execute("SELECT * FROM mesure ORDER BY sid"):  # la dernière mesure d'un même fichier l'emporte
            if m["sha256"] and not (m["etat"] != "done" and m["sha256"] in mesures):
                mesures[m["sha256"]] = m
        recents = {r["id"] for r in runs if (r["maj"] or 0) >= depuis}
        hist = {i: [] for i in recents}
        for e in db.execute("SELECT * FROM epoque ORDER BY run, epoque"):
            if e["run"] in hist:
                hist[e["run"]].append(
                    [e["epoque"], e["train_loss"], e["test_loss"], e["train_acc"], e["test_acc"], e["secondes"]])
    for r in runs:
        r["config"] = json.loads(r["config"] or "{}")
        if r["id"] in recents:
            r["hist"] = hist[r["id"]]
        r["onnx"] = os.path.isfile(os.path.join(ONNX, r["id"] + ".onnx"))
        m, r["pi"] = mesures.get(r.pop("sha256")), None
        if m:
            res = json.loads(m["resultat"] or "null") or {}
            r["pi"] = {"sid": m["sid"], "etat": m["etat"], **{k: res.get(k) for k in
                       ("accuracy", "latency_ms", "throughput_ips", "memory_mb", "size_bytes", "params")}}
    return {"maintenant": time.time(), "banc": LIEN_BANC, "runs": runs}


STYLE = """
:root{--bg:#fbfcfd;--panel:#fff;--fg:#17222b;--muted:#5d6b76;--rule:#dfe5ea;--p1:rgb(31,120,180);--p2:rgb(166,206,227);
--p3:rgb(51,160,44);--p7:rgb(255,127,0);--p9:rgb(106,61,154)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font-family:"Segoe UI",system-ui,sans-serif;font-size:17px}
.wrap{max-width:760px;margin:0 auto;padding:28px 16px}h1{font-size:1.7rem;margin:0}p.sous{color:var(--muted);margin:.3rem 0 1.6rem}
a.btn{display:block;background:var(--panel);border:1px solid var(--rule);border-left:8px solid var(--c);border-radius:6px;
padding:18px 20px;margin:14px 0;text-decoration:none;color:var(--fg)}a.btn b{font-size:1.3rem;display:block}
a.btn span{color:var(--muted);font-size:.95rem}a.btn:hover{border-color:var(--c)}a{color:var(--p1)}
p.qr{text-align:center;color:var(--muted);margin-top:28px}p.qr img{width:min(340px,80%);height:auto}
.fiche h2{font-size:1.2rem;margin:1.8rem 0 .4rem;padding-bottom:.2rem;border-bottom:2px solid var(--p2)}
.fiche h3{font-size:1.02rem;margin:1.1rem 0 .2rem}.fiche p,.fiche li{line-height:1.5}.fiche ul{padding-left:1.2rem}
.fiche pre{background:#f1f4f7;border:1px solid var(--rule);border-radius:6px;padding:10px 12px;overflow-x:auto;font-size:.84rem}
.fiche code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.9em}
.fiche table{border-collapse:collapse;width:100%;font-size:.92rem;margin:.5rem 0}.fiche .tab{overflow-x:auto}
.fiche td,.fiche th{padding:5px 8px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}
.fiche td:first-child,.fiche th:first-child{text-align:left;white-space:normal}.fiche th{color:var(--muted);font-weight:600}
.fiche .q{background:var(--panel);border:1px solid var(--rule);border-left:6px solid var(--p1);border-radius:6px;padding:10px 14px;margin:.6rem 0}
.fiche .piste{background:var(--panel);border:1px solid var(--rule);border-left:6px solid var(--p3);border-radius:6px;padding:4px 14px 8px;margin:.7rem 0}
.fiche .piege{border-left-color:var(--p7)}
"""


def page(titre, corps):
    return (f"<!doctype html><html lang=fr><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(titre)}</title><style>{STYLE}</style><div class=wrap>{corps}</div></html>")


def accueil():
    tp = "".join(f'<a class=btn style="--c:var(--p3)" href="tp/{d}"><b>{nom_tp(d)}</b>'
                 f'<span>{html.escape(", ".join(t for _, _, t, _ in f))}</span></a>' for d, f in fiches_tp().items())
    # le bilan n'est ouvert à la classe que si le fichier data/bilan_public existe (sinon : clé enseignant)
    bilan = ('<a class=btn style="--c:var(--p3)" href="bilan"><b>Bilan du défi</b><span>Score de la classe au fil du temps, '
             'records, frontière précision / paramètres</span></a>') if os.path.exists(os.path.join(DATA, "bilan_public")) else ""
    return page(TITRE, f"""<h1>{TITRE}</h1><p class=sous>{SOUS_TITRE}</p>
<a class=btn style="--c:var(--p1)" href="cours"><b>Cours</b><span>Les supports projetés en séance</span></a>
<a class=btn style="--c:var(--p7)" href="{LIEN_QUIZ}"><b>Quiz</b><span>Répondre aux questions posées pendant le cours</span></a>
<a class=btn style="--c:var(--p3)" href="resultats"><b>Résultats</b><span>Tous les entraînements de la classe : courbes, architectures, commandes</span></a>
{bilan}
<a class=btn style="--c:var(--p9)" href="{LIEN_BANC}"><b>Dépôt ONNX</b><span>Mesure sur la Raspberry Pi 5 et classement</span></a>
{tp}
<p class=qr><img src="qr.svg" alt="QR code de cette page"><br>{ADRESSE}</p>""")


def fiches_tp():
    """Les fiches de TP : tp/<dossier>/<fiche>.html, dont la première ligne est <!-- Titre | sous-titre -->."""
    d, r = os.path.join(RACINE, "tp"), {}
    for dossier in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        for f in sorted(os.listdir(os.path.join(d, dossier))) if os.path.isdir(os.path.join(d, dossier)) else []:
            if f.endswith(".html"):
                chemin = os.path.join(d, dossier, f)
                with open(chemin, encoding="utf-8") as h:
                    m = re.match(r"<!--\s*(.*?)\s*\|\s*(.*?)\s*-->", h.readline())
                r.setdefault(dossier, []).append((f[:-5], chemin, m.group(1) if m else f[:-5], m.group(2) if m else ""))
    return r


def nom_tp(dossier):
    return "TP " + re.sub(r"([a-z])(\d)", r"\1 \2", dossier)  # jour2 : « TP jour 2 »


def page_tp(dossier):
    items = "".join(f'<a class=btn style="--c:var(--p3)" href="{dossier}/{n}"><b>{html.escape(t)}</b>'
                    f'<span>{html.escape(st)}</span></a>' for n, _, t, st in fiches_tp().get(dossier, []))
    return page(nom_tp(dossier), f"<h1>{nom_tp(dossier)}</h1><p class=sous><a href='../'>Retour</a></p>{items}")


def page_fiche(dossier, nom):
    for n, chemin, titre, st in fiches_tp().get(dossier, []):
        if n == nom:
            with open(chemin, encoding="utf-8") as h:
                corps = h.read()
            return page(titre, f"<h1>{html.escape(titre)}</h1><p class=sous><a href='../{dossier}'>{nom_tp(dossier)}</a>"
                               f"</p><div class=fiche>{corps}</div>")


P0, PREF = 2_775_434, 25_322  # score de la classe : 0 pour le réseau fourni, 18 pour la référence (grading.py)


def score(params):
    return max(0.0, min(20.0, 18 * math.log(P0 / params) / math.log(P0 / PREF)))


def nb(x, d=0):
    return f"{x:,.{d}f}".replace(",", "\u202f").replace(".", ",")


def page_bilan():
    """Bilan du défi : le score de la classe au fil du temps, et la frontière précision / paramètres."""
    with base() as db:
        runs = [dict(r) for r in db.execute(
            "SELECT id, groupe, fin, config, params, final FROM run WHERE supprime IS NULL AND fin IS NOT NULL "
            "AND final IS NOT NULL AND params > 0 AND groupe != 'prof' ORDER BY fin")]
    if not runs:
        return page("Bilan du défi", "<h1>Bilan du défi</h1><p class=sous><a href='./'>Retour</a></p><p>Aucun entraînement terminé.</p>")
    jours = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]
    heure = lambda t: f"{jours[time.localtime(t).tm_wday]} {time.strftime('%H h %M', time.localtime(t))}"
    records, mini = [], None
    for r in runs:  # les records successifs : chaque réseau à 90 % plus petit que tous les précédents
        if r["final"] >= 0.9 and (mini is None or r["params"] < mini):
            mini = r["params"]
            records.append(r)
    W, H, ml, mr, mt, mb = 720, 300, 40, 14, 14, 34
    t0, t1 = runs[0]["fin"], max(runs[-1]["fin"], runs[0]["fin"] + 3600)
    X = lambda t: ml + (t - t0) / (t1 - t0) * (W - ml - mr)
    Y = lambda v: mt + (20 - v) / 20 * (H - mt - mb)
    g = []
    for v in (0, 5, 10, 15, 18, 20):
        g.append(f'<line x1="{ml}" x2="{W - mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--rule)"'
                 f'{" stroke-dasharray=\"4 3\"" if v == 18 else ""}/>'
                 f'<text x="{ml - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>')
    t = time.mktime(time.localtime(t0)[:4] + (0, 0, 0, 0, -1)) + 3600
    pas = 7200 if t1 - t0 < 86400 else 21600
    while t < t1:
        if (time.localtime(t).tm_hour * 3600) % pas == 0:
            g.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{mt}" y2="{H - mb}" stroke="var(--rule)"/>'
                     f'<text x="{X(t):.1f}" y="{H - mb + 16}" text-anchor="middle">{jours[time.localtime(t).tm_wday]} {time.localtime(t).tm_hour} h</text>')
        t += 3600
    if records:
        d, y = f"M{X(t0):.1f},{Y(0):.1f}", Y(0)
        for r in records:
            d += f" H{X(r['fin']):.1f} V{Y(score(r['params'])):.1f}"
        d += f" H{X(t1):.1f}"
        g.append(f'<path d="{d}" fill="none" stroke="var(--p1)" stroke-width="2.5"/>')
        g += [f'<circle cx="{X(r["fin"]):.1f}" cy="{Y(score(r["params"])):.1f}" r="4" fill="var(--p1)"><title>'
              f'{html.escape(r["groupe"])}, {nb(r["params"])} paramètres</title></circle>' for r in records]
    courbe = f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;font-size:12px;fill:var(--muted)">{"".join(g)}</svg>'

    # frontière : précision de test contre nombre de paramètres (échelle logarithmique)
    vus = [r for r in runs if r["final"] >= 0.80]
    lo, hi = math.log10(min(r["params"] for r in vus) * 0.8), math.log10(max(r["params"] for r in vus) * 1.25)
    X2 = lambda p_: ml + (math.log10(p_) - lo) / (hi - lo) * (W - ml - mr)
    Y2 = lambda a: mt + (96 - 100 * a) / 16 * (H - mt - mb)
    g = []
    for v in (80, 85, 90, 95):
        g.append(f'<line x1="{ml}" x2="{W - mr}" y1="{Y2(v / 100):.1f}" y2="{Y2(v / 100):.1f}" '
                 f'stroke="{"var(--p7)" if v == 90 else "var(--rule)"}"{" stroke-dasharray=\"4 3\"" if v == 90 else ""}/>'
                 f'<text x="{ml - 6}" y="{Y2(v / 100) + 4:.1f}" text-anchor="end">{v}</text>')
    for e in range(3, 8):
        for m in (1, 2, 5):
            if lo <= math.log10(m * 10 ** e) <= hi:
                x = X2(m * 10 ** e)
                etiq = f"{m * 10 ** e // 1000} k" if e < 6 else f"{m * 10 ** (e - 6)} M"
                g.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" y2="{H - mb}" stroke="var(--rule)"/>'
                         f'<text x="{x:.1f}" y="{H - mb + 16}" text-anchor="middle">{etiq}</text>')
    front, meilleur = [], 0
    for r in sorted(vus, key=lambda r: (r["params"], -r["final"])):  # à taille croissante, ce qui améliore la précision
        if r["final"] > meilleur:
            meilleur = r["final"]
            front.append(r)
    ids = {r["id"] for r in front}
    g += [f'<circle cx="{X2(r["params"]):.1f}" cy="{Y2(r["final"]):.1f}" r="{4 if r["id"] in ids else 2.5}" '
          f'fill="{"var(--p1)" if r["id"] in ids else "var(--p2)"}"><title>{html.escape(r["groupe"])}, {nb(r["params"])} '
          f'paramètres, {nb(100 * r["final"], 2)} %</title></circle>' for r in sorted(vus, key=lambda r: r["id"] in ids)]
    g.append('<path d="' + " ".join(f'{"L" if i else "M"}{X2(r["params"]):.1f},{Y2(r["final"]):.1f}' for i, r in enumerate(front))
             + '" fill="none" stroke="var(--p1)" stroke-width="1.5"/>')
    if lo <= math.log10(PREF) <= hi:
        g.append(f'<line x1="{X2(PREF):.1f}" x2="{X2(PREF):.1f}" y1="{mt}" y2="{H - mb}" stroke="var(--p3)" stroke-dasharray="2 3"/>'
                 f'<text x="{X2(PREF) + 4:.1f}" y="{mt + 10}" style="fill:var(--p3)">référence, 18 / 20</text>')
    nuage = f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;font-size:12px;fill:var(--muted)">{"".join(g)}</svg>'

    def archi(r):
        c = json.loads(r["config"] or "{}")
        sep = c.get("separable")
        sep = "tout séparable" if sep is True else "non séparable" if not sep else "séparable par étage " + " ".join(str(int(v)) for v in sep)
        return (f'blocs {" ".join(map(str, c.get("blocks", [])))}, largeurs {" ".join(map(str, c.get("widths", [])))}, {sep}, '
                f'{c.get("epochs", "?")} époques' + (", avec enseignant" if c.get("teacher") else "") + (", mixup" if c.get("mixup") else ""))
    lignes = "".join(f'<tr><td style="white-space:nowrap">{heure(r["fin"])}</td><td>{html.escape(r["groupe"])}</td><td>{nb(r["params"])}</td>'
                     f'<td>{nb(100 * r["final"], 2)} %</td><td>{nb(score(r["params"]), 1)}</td><td style="text-align:left;white-space:normal">{archi(r)}</td></tr>'
                     for r in records)
    groupes = len({r["groupe"] for r in runs})
    return page("Bilan du défi", f"""<h1>Bilan du défi</h1><p class=sous><a href='./'>Retour</a> · {nb(len(runs))} entraînements terminés,
{groupes} groupes · score actuel : <b>{nb(score(records[-1]["params"]), 1) if records else "0"} / 20</b></p><div class=fiche>
<h2>Score de la classe au fil du temps</h2>{courbe}
<p>Chaque marche est un réseau à 90 % plus petit que tous les précédents. Tirets : 18 / 20, le réseau de référence
({nb(PREF)} paramètres).</p>
<h2>Les records successifs</h2><div class=tab><table>
<tr><th>Heure</th><th>Groupe</th><th>Paramètres</th><th>Précision</th><th>Score</th><th style="text-align:left">Réseau</th></tr>{lignes}</table></div>
<h2>Précision contre nombre de paramètres</h2>{nuage}
<p>Un point par entraînement terminé (précision de test à la dernière époque, à partir de 80 %). En foncé et reliés : la
frontière, c'est-à-dire les réseaux qu'aucun réseau plus petit n'égale. Tirets orange : le seuil de 90 %.</p></div>""")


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
        compresse = len(corps) > 20000 and "gzip" in self.headers.get("Accept-Encoding", "")
        if compresse:  # la liste des entraînements pèse 1 Mo, relue toutes les 10 s par chaque navigateur
            corps = gzip.compress(corps, 5)
        self.send_response(code)
        self.send_header("Content-Type", type_)
        if compresse:
            self.send_header("Content-Encoding", "gzip")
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
        m = re.fullmatch(r"/tp/([\w-]+)(?:/([\w-]+))?", c)
        if m:
            corps = page_fiche(*m.groups()) if m.group(2) else page_tp(m.group(1)) if m.group(1) in fiches_tp() else None
            return self.envoi(corps) if corps else self.envoi("absent", code=404)
        if c == "/bilan":
            cle = cle_prof()
            if not os.path.exists(os.path.join(DATA, "bilan_public")) and not (
                    cle and hmac.compare_digest(parse_qs(u.query).get("cle", [""])[0].encode(), cle.encode())):
                return self.envoi(page("Bilan du défi", "<h1>Bilan du défi</h1><p class=sous><a href='./'>Retour</a></p>"
                                                         "<p>Le bilan sera ouvert jeudi matin.</p>"))
            return self.envoi(page_bilan())
        if c == "/resultats":
            return self.fichier(os.path.join(ICI, "resultats.html"), "text/html; charset=utf-8")
        if c in ("/prof", "/api/groupes"):
            cle = cle_prof()
            if not cle or not hmac.compare_digest(parse_qs(u.query).get("cle", [""])[0].encode(), cle.encode()):
                return self.envoi("clé manquante ou fausse", code=403)
            return self.envoi(page("Enseignant", PAGE_PROF.replace("CLE", cle)) if c == "/prof" else etat_groupes())
        if c == "/api/runs":
            try:
                depuis = float(parse_qs(u.query).get("depuis", ["0"])[0])
            except ValueError:
                depuis = 0
            return self.envoi(liste_runs(depuis))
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
        if u.path == "/api/groupes":
            cle = cle_prof()
            if not cle or not hmac.compare_digest(parse_qs(u.query).get("cle", [""])[0].encode(), cle.encode()):
                return self.envoi({"erreur": "clé manquante ou fausse"}, code=403)
            d = json.loads(corps)
            poste, connus = str(d.get("poste", "")), set(lignes("etudiants.txt"))
            if poste not in groupes_admis():
                return self.envoi({"erreur": "poste inconnu"}, code=400)
            with VERROU, base() as db:
                db.execute("DELETE FROM membre WHERE groupe=?", (poste,))
                for e in d.get("membres", [])[:2]:
                    if e in connus:
                        db.execute("INSERT OR REPLACE INTO membre VALUES(?,?)", (poste, e))
            return self.envoi(etat_groupes())
        if u.path == "/api/onnx":
            q = parse_qs(u.query)
            run = self.run_autorise(q.get("id", [""])[0], q.get("cle", [""])[0])
            if not run:
                return self.envoi({"erreur": "run inconnu"}, code=403)
            with open(os.path.join(ONNX, run + ".onnx"), "wb") as f:
                f.write(corps)
            with VERROU, base() as db:
                db.execute("UPDATE run SET sha256=? WHERE id=?", (hashlib.sha256(corps).hexdigest(), run))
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
            admis = groupes_admis()
            if admis:
                trouve = [g for g in admis if g.lower() == groupe.lower()]
                if not trouve:
                    return self.envoi({"erreur": "groupe inconnu : " + groupe + ". Noms acceptés : " + ", ".join(admis)}, code=403)
                groupe = trouve[0]
            run, cle, t = secrets.token_hex(4), secrets.token_hex(8), time.time()
            with VERROU, base() as db:
                db.execute("INSERT INTO run VALUES(?,?,?,?,?,NULL,?,?,?,NULL,?,?,?,?,NULL,NULL)",
                           (run, cle, groupe, t, t, json.dumps(d.get("config", {})), int(d.get("params") or 0),
                            int(d.get("mac") or 0), str(d.get("cmd", ""))[:2000], str(d.get("diff", ""))[:300000],
                            str(d.get("machine", ""))[:60], str(d.get("note", ""))[:500]))
            return self.envoi({"id": run, "cle": cle})
        if u.path == "/api/supprimer":  # bouton de la page Résultats : l'entraînement est masqué, pas effacé
            code, donne = code_classe(), str(d.get("code", "")).strip().encode()
            if not (code and hmac.compare_digest(donne, code.encode())) and \
                    not (cle_prof() and hmac.compare_digest(donne, cle_prof().encode())):
                return self.envoi({"erreur": "mauvais code de classe"}, code=403)
            with VERROU, base() as db:
                n = db.execute("UPDATE run SET supprime=? WHERE id=? AND supprime IS NULL",
                               (time.time(), str(d.get("id", "")))).rowcount
            return self.envoi({"ok": True}) if n else self.envoi({"erreur": "run inconnu"}, code=404)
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
    threading.Thread(target=releve_banc, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
