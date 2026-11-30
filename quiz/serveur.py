"""Quiz de cours : les étudiants répondent sur leur poste, l'enseignant pilote et projette.

Aucune dépendance (bibliothèque standard). Tourne sur berthier, pas sur la Raspberry Pi.
    python3 serveur.py [port]          (défaut 8795, écoute sur 127.0.0.1)
Pages :  /            étudiants
         /prof?cle=…  enseignant (la clé est dans cle.txt, créée au premier lancement)
Questions : questions.json (relu à chaque requête, modifiable en cours de route).
Réponses : quiz.sqlite, table reponse (question, groupe, nom, valeur, date).
"""
import html, json, os, secrets, sqlite3, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ICI = os.path.dirname(os.path.abspath(__file__))
VERROU = threading.Lock()
ETAT = {"question": None, "phase": "attente"}   # phase : attente, ouverte, fermee, corrigee
PRESENTS = {}                                   # (groupe, nom) -> date du dernier passage


def cle():
    p = os.path.join(ICI, "cle.txt")
    if not os.path.exists(p):
        open(p, "w").write(secrets.token_hex(4) + "\n")
    return open(p).read().strip()


def questions():
    return json.load(open(os.path.join(ICI, "questions.json"), encoding="utf-8"))


def base():
    c = sqlite3.connect(os.path.join(ICI, "quiz.sqlite"))
    c.execute("create table if not exists reponse (question text, groupe text, nom text, valeur text, date real,"
              " primary key (question, groupe, nom))")
    return c


def question(qid):
    return next((q for q in questions() if q["id"] == qid), None)


def juste(q, valeur):
    try:
        return int(str(valeur).replace(" ", "").replace(" ", "")) == int(q["reponse"])
    except ValueError:
        return False


def resume(q):
    """Répartition des réponses à une question : [(valeur affichée, nombre, juste)]."""
    with VERROU:
        c = base(); lignes = c.execute("select valeur, count(*) from reponse where question=? group by valeur"
                                       " order by count(*) desc", (q["id"],)).fetchall(); c.close()
    out = []
    for v, n in lignes:
        lib = q["choix"][int(v)] if "choix" in q and v.isdigit() and int(v) < len(q["choix"]) else v
        out.append((lib, n, juste(q, v)))
    return out


PAGE = """<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quiz</title><style>
body{font-family:Helvetica,Arial,sans-serif;margin:0;background:#fff;color:#000}
main{max-width:860px;margin:0 auto;padding:16px}
h1{font-size:1.2rem;color:#1f78b4;margin:.2em 0 .6em}
img{max-width:100%;border:1px solid #a6cee3}
input,button{font-size:1.1rem;padding:.5em .7em;margin:.2em .2em .2em 0;border:1px solid #1f78b4;border-radius:3px}
button{background:#1f78b4;color:#fff;cursor:pointer} button.sec{background:#fff;color:#1f78b4}
.q{font-size:1.25rem;margin:.6em 0} .ok{background:#b2df8a} .ko{background:#fb9a99}
.note{background:#a6cee3;padding:.6em;border-radius:3px;margin:.6em 0}
table{border-collapse:collapse;width:100%} td{padding:.25em .5em;border-bottom:1px solid #a6cee3}
.barre{background:#a6cee3;height:1.1em;display:inline-block;vertical-align:middle}
.barre.ok{background:#33a02c}
</style><main>%s</main></html>"""

ETUDIANT = """<h1>Efficient Deep Learning : quiz</h1>
<div id="qui"><input id="groupe" placeholder="groupe" size="10"> <input id="nom" placeholder="prénom" size="12">
<button onclick="garder()">OK</button></div><div id="zone"></div>
<script>
let cur=null, sig=null, envoye={};
function garder(){localStorage.groupe=groupe.value.trim();localStorage.nom=nom.value.trim();sig=null;maj()}
const up=new URLSearchParams(location.search);if(up.get("groupe"))localStorage.groupe=up.get("groupe");if(up.get("nom"))localStorage.nom=up.get("nom");
groupe.value=localStorage.groupe||"";nom.value=localStorage.nom||"";
async function envoyer(v){
  v=String(v).trim(); if(!v)return;
  const r=await fetch("repondre",{method:"POST",body:JSON.stringify({question:cur,groupe:localStorage.groupe,nom:localStorage.nom,valeur:v})});
  if(r.ok){envoye[cur]=v;sig=null;maj()}
}
async function maj(){
  if(!localStorage.groupe||!localStorage.nom){zone.innerHTML="<p class=note>Indiquer le groupe et le prénom.</p>";return}
  let e; try{e=await (await fetch("etat?groupe="+encodeURIComponent(localStorage.groupe)+"&nom="+encodeURIComponent(localStorage.nom))).json()}catch(x){return}
  const s=e.question+"|"+e.phase+"|"+(envoye[e.question]||"");
  if(s===sig)return;            // rien de nouveau : on ne touche pas à la saisie en cours
  sig=s; cur=e.question;
  if(!e.question){zone.innerHTML="<p class=note>En attente de la prochaine question.</p>";return}
  let h="<p class=q>"+e.texte+"</p>";
  if(e.phase==="ouverte"){
    if(e.choix){h+=e.choix.map((c,i)=>"<button "+(envoye[cur]==String(i)?"":"class=sec")+" onclick='envoyer("+i+")'>"+c+"</button>").join(" ")}
    else{h+="<input id=rep inputmode=numeric placeholder='réponse' value='"+(envoye[cur]||"")+"' onkeydown='if(event.key===&quot;Enter&quot;)envoyer(rep.value)'> <button onclick='envoyer(rep.value)'>Envoyer</button>"}
    if(envoye[cur]!==undefined)h+="<p class=note>Réponse enregistrée. Elle reste modifiable tant que la question est ouverte.</p>";
  }else if(e.phase==="fermee"){h+="<p class=note>Question fermée.</p>"}
  else if(e.phase==="corrigee"){h+="<p class=note>Réponse : <b>"+e.reponse+"</b> ("+e.calcul+")"+(envoye[cur]!==undefined?" ; votre réponse : "+(e.choix?e.choix[envoye[cur]]:envoye[cur]):"")+"</p>"}
  if(e.image)h+="<img src='images/"+e.image+"'>";
  zone.innerHTML=h;
}
maj();setInterval(maj,2000);
</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def envoi(self, corps, type_="text/html; charset=utf-8", code=200):
        if isinstance(corps, str):
            corps = corps.encode()
        self.send_response(code); self.send_header("Content-Type", type_)
        self.send_header("Content-Length", str(len(corps))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(corps)

    def do_GET(self):
        u = urlparse(self.path); arg = parse_qs(u.query); chemin = u.path.rstrip("/") or "/"
        if chemin == "/":
            return self.envoi(PAGE.replace('%s', ETUDIANT))
        if chemin == "/etat":
            g, n = arg.get("groupe", [""])[0].strip()[:40], arg.get("nom", [""])[0].strip()[:40]
            if g and n:
                PRESENTS[(g, n)] = time.time()
            q = question(ETAT["question"]) if ETAT["question"] else None
            e = {"question": None, "phase": ETAT["phase"]}
            if q:
                e.update(question=q["id"], texte=q["texte"], image=q.get("image"), choix=q.get("choix"))
                if ETAT["phase"] == "corrigee":
                    e.update(reponse=q["choix"][q["reponse"]] if "choix" in q else f"{q['reponse']:,}".replace(",", " "),
                             calcul=q.get("calcul", ""))
            return self.envoi(json.dumps(e), "application/json")
        if chemin.startswith("/images/"):
            p = os.path.join(ICI, "images", os.path.basename(chemin))
            if os.path.isfile(p):
                return self.envoi(open(p, "rb").read(), "image/svg+xml" if p.endswith(".svg") else "image/png")
            return self.envoi("absent", code=404)
        if chemin == "/prof":
            if arg.get("cle", [""])[0] != cle():
                return self.envoi("clé manquante ou fausse", code=403)
            a, qid = arg.get("action", [""])[0], arg.get("q", [""])[0]
            if a == "ouvrir" and question(qid):
                ETAT.update(question=qid, phase="ouverte")
            elif a in ("fermee", "corrigee", "ouverte") and ETAT["question"]:
                ETAT["phase"] = a
            elif a == "attente":
                ETAT.update(question=None, phase="attente")
            if a:
                self.send_response(303); self.send_header("Location", "prof?cle=" + cle()); self.end_headers(); return
            return self.envoi(PAGE.replace('%s', self.prof()))
        self.envoi("absent", code=404)

    def prof(self):
        """Page de l'enseignant : une liste de blocs ; le navigateur ne remplace que ceux qui changent."""
        k = cle(); qs = questions(); cur = question(ETAT["question"]) if ETAT["question"] else None
        actifs = sorted(a for a, t in PRESENTS.items() if time.time() - t < 15)
        b = []
        if not cur:   # page d'accueil à projeter : adresse, QR code, participants connectés
            p = os.path.join(ICI, "adresse.txt")
            url = open(p).read().strip() if os.path.exists(p) else ""
            groupes = sorted({g for g, _ in actifs})
            b.append("<h1 style='font-size:2rem;text-align:center'>Efficient Deep Learning : quiz</h1>")
            b.append(f"<p style='font-size:1.9rem;margin:.3em;text-align:center'><b>{html.escape(url)}</b></p>")
            b.append("<p style='text-align:center;margin:0'><img src='images/qr.svg' style='width:340px;height:340px;border:0'></p>")
            b.append("<p class=q style='text-align:center'>Indiquer votre groupe et votre prénom, puis attendre la première question.</p>")
            b.append(f"<p class=note style='font-size:1.3rem;text-align:center'><b>{len(actifs)}</b> participant(s) connecté(s)"
                     + (" : " + html.escape(", ".join(f"{g} ({sum(1 for a, _ in actifs if a == g)})" for g in groupes)) if groupes else "")
                     + "</p>")
            b.append(f"<p style='text-align:center'><a href='prof?cle={k}&action=ouvrir&q={qs[0]['id']}'><button>Commencer ({qs[0]['id']})</button></a></p>")
        else:
            r = resume(cur); total = sum(n for _, n, _ in r); montre = ETAT["phase"] == "corrigee"
            b.append("<h1>Quiz : pilotage</h1>")
            b.append(f"<p class=q><b>{cur['id']}</b> {html.escape(cur['texte'])}</p>")
            b.append(f"<p class=note>{total} réponse(s) sur {len(actifs)} connecté(s). Phase : {ETAT['phase']}.</p>")
            suiv = next((qs[i + 1]["id"] for i, q in enumerate(qs) if q["id"] == cur["id"] and i + 1 < len(qs)), None)
            b.append(f"<p><a href='prof?cle={k}&action=fermee'><button class=sec>Fermer</button></a>"
                     f"<a href='prof?cle={k}&action=corrigee'><button>Corriger</button></a>"
                     + (f"<a href='prof?cle={k}&action=ouvrir&q={suiv}'><button>Question suivante ({suiv})</button></a>" if suiv else "")
                     + f"<a href='prof?cle={k}&action=attente'><button class=sec>Accueil (QR code)</button></a></p>")
            t = ""
            if ETAT["phase"] != "ouverte":
                for lib, n, ok in r[:12]:
                    t += (f"<tr><td>{html.escape(str(lib))}</td><td>{n}</td><td><span class='barre {'ok' if ok and montre else ''}'"
                          f" style='width:{int(300 * n / max(total, 1))}px'></span></td></tr>")
            b.append(f"<table>{t}</table>")
            rep = cur["choix"][cur["reponse"]] if "choix" in cur else f"{cur['reponse']:,}".replace(",", " ")
            b.append(f"<p class=note>Réponse : <b>{html.escape(str(rep))}</b> ({html.escape(cur.get('calcul', ''))})</p>" if montre else "<p></p>")
            b.append(f"<p><img src='images/{cur['image']}'></p>" if cur.get("image") else "<p></p>")
        liste = "".join(f"<tr><td><a href='prof?cle={k}&action=ouvrir&q={q['id']}'><button class=sec>{q['id']}</button></a></td>"
                        f"<td>{html.escape(q['texte'])}</td></tr>" for q in qs)
        b.append(f"<div><h1>Questions</h1><table>{liste}</table></div>")
        return "".join(b) + """<script>
setInterval(async()=>{
  let t; try{t=await (await fetch(location.href)).text()}catch(x){return}
  const neuf=new DOMParser().parseFromString(t,"text/html").querySelector("main"), vieux=document.querySelector("main");
  if(!neuf)return;
  const a=[...vieux.children].filter(e=>e.tagName!=="SCRIPT"), b=[...neuf.children].filter(e=>e.tagName!=="SCRIPT");
  if(a.length!==b.length){location.reload();return}
  a.forEach((e,i)=>{if(e.outerHTML!==b[i].outerHTML)e.replaceWith(document.importNode(b[i],true))});
},2000);
</script>"""

    def do_POST(self):
        if urlparse(self.path).path.rstrip("/") != "/repondre":
            return self.envoi("absent", code=404)
        try:
            d = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4096)))
            qid, groupe, nom, valeur = (str(d[x]).strip()[:40] for x in ("question", "groupe", "nom", "valeur"))
        except Exception:
            return self.envoi("requête invalide", code=400)
        compact = valeur.replace(" ", "").replace("\u202f", "").replace("\u00a0", "")
        if compact.lstrip("-").isdigit():
            valeur = str(int(compact))   # « 4 608 » et « 4608 » sont la même réponse
        if ETAT["phase"] != "ouverte" or qid != ETAT["question"] or not groupe or not nom or not valeur:
            return self.envoi("question fermée", code=409)
        with VERROU:
            c = base(); c.execute("insert or replace into reponse values (?,?,?,?,?)", (qid, groupe, nom, valeur, time.time()))
            c.commit(); c.close()
        self.envoi("ok", "text/plain")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8795
    print(f"quiz sur http://127.0.0.1:{port}/  ; enseignant : /prof?cle={cle()}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
