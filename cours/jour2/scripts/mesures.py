"""Mesures du jour 2 (distillation, élagage, quantification), faites avec les outils des étudiants.

Usage, depuis la racine du dépôt (torchinfo dans PYTHONPATH) :
    python cours/jour2/scripts/mesures.py ETAPE [ETAPE ...]

Étapes : base, distillation, elagage, structure, int8, pi, dat
(quantification simulée des poids : quantif_poids.py, à part).

Chaque mesure est une commande main.py, prune.py ou quantize.py, lancée avec
EFFDL_SUIVI=http://127.0.0.1:9 (serveur injoignable : rien n'arrive sur la page de la classe)
et --group prof --code x. Ses fichiers vont dans scripts/out/NOM/, son résultat dans
scripts/out/NOM/resultat.json ; une mesure déjà faite n'est pas relancée.
L'étape « dat » écrit les fichiers de fig/ et le résumé scripts/resultats.json.
"""
import datetime
import glob
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, "..", "..", ".."))
OUT = os.path.join(ICI, "out")
FIG = os.path.join(ICI, "..", "fig")
ENV = dict(os.environ, EFFDL_SUIVI="http://127.0.0.1:9")
GRAINES = (0, 1, 2)
TAUX = (50, 70, 80, 90, 95)
TAUX_FILTRES = (25, 50, 75)


def dossier(nom):
    return os.path.join(OUT, nom)


def ckpt(nom):
    return lire(nom)["checkpoint"]


def lire(nom):
    with open(os.path.join(dossier(nom), "resultat.json")) as f:
        return json.load(f)


def fait(nom):
    return os.path.isfile(os.path.join(dossier(nom), "resultat.json"))


def lancer(nom, script, *args):
    """Lance un entraînement (main.py ou prune.py) et range son résultat. Rend le résultat."""
    if fait(nom):
        return lire(nom)
    d = dossier(nom)
    os.makedirs(d, exist_ok=True)
    for vieux in glob.glob(os.path.join(d, "*")):  # restes d'un essai interrompu
        os.remove(vieux)
    args = [str(a) for a in args]
    cmd = [sys.executable, script, *args, "--group", "prof", "--code", "x", "--chkpt_path", d]
    with open(os.path.join(d, "sortie.log"), "w") as log:
        subprocess.run(cmd, cwd=RACINE, env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
    pt = glob.glob(os.path.join(d, "*.pt"))[0]
    run = os.path.basename(pt)[:-3]
    with open(os.path.join(RACINE, "runs", run + ".json")) as f:
        rec = json.load(f)
    res = dict(nom=nom, commande="python3.11 " + shlex.join([script, *args]), date=datetime.date.today().isoformat(),
               run=run, params=rec["params"], mac=rec["mac"], config=rec["config"],
               precision=round(100 * rec["final_accuracy"], 2), checkpoint=pt, onnx=pt[:-3] + ".onnx",
               secondes=rec["epochs"][-1]["seconds"] if rec["epochs"] else 0)
    with open(os.path.join(d, "resultat.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"{nom}: {res['precision']:.2f} %, {res['params']} paramètres", flush=True)
    return res


def en_parallele(taches, n=3):
    """Lance des mesures indépendantes, n à la fois (les réseaux sont petits, la carte suffit)."""
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(lambda t: lancer(*t), taches))


def base():
    """Réseau de base (ResNet-14 largeur 32), teacher (largeur 64), référence étroite (largeur 16)."""
    en_parallele([
        ("base_r14w32", "main.py", "--blocks", 2, 2, 2, "--widths", 32, "--seed", 0),
        ("teacher_r14w64", "main.py", "--blocks", 2, 2, 2, "--widths", 64, "--seed", 0),
    ])


def distillation():
    """Students ResNet-8 et ResNet-14 de largeur 16, avec et sans teacher, trois graines, 30 époques."""
    taches = []
    for nom, arch in (("r8w16", ()), ("r14w16", ("--blocks", 2, 2, 2, "--widths", 16))):
        for g in GRAINES:
            taches.append((f"{nom}_seul_g{g}", "main.py", *arch, "--seed", g))
            taches.append((f"{nom}_kd_g{g}", "main.py", *arch, "--seed", g, "--teacher", ckpt("teacher_r14w64"),
                           "--temperature", 4, "--alpha", 0.9))
    en_parallele(taches)


def elagage():
    """Élagage non structuré du réseau de base : la précision sans fine-tuning est dans la config du run."""
    en_parallele([(f"elagage_{t}", "prune.py", ckpt("base_r14w32"), "--amount", t / 100, "--epochs", 5, "--lr", 0.01,
                   "--seed", 0) for t in TAUX])


def structure():
    """Élagage structuré du réseau de base : filtres internes retirés, 10 époques de fine-tuning."""
    en_parallele([(f"structure_{t}", "prune.py", ckpt("base_r14w32"), "--structured", "--amount", t / 100,
                   "--epochs", 10, "--lr", 0.01, "--seed", 0) for t in TAUX_FILTRES])


def int8():
    """Quantification 8 bits par onnxruntime du réseau de base."""
    nom = "int8_base"
    if fait(nom):
        return
    d = dossier(nom)
    os.makedirs(d, exist_ok=True)
    onnx_float = os.path.join(d, "base.onnx")
    with open(lire("base_r14w32")["onnx"], "rb") as src, open(onnx_float, "wb") as dst:
        dst.write(src.read())
    cmd = [sys.executable, "quantize.py", onnx_float, "--calibration", "500"]
    sortie = subprocess.run(cmd, cwd=RACINE, env=ENV, capture_output=True, text=True, check=True).stdout
    with open(os.path.join(d, "sortie.log"), "w") as f:
        f.write(sortie)
    print(sortie)
    res = dict(nom=nom, commande="python3.11 quantize.py base.onnx --calibration 500",
               date=datetime.date.today().isoformat(), sortie=sortie.strip().splitlines(),
               onnx_float=onnx_float, onnx_int8=onnx_float[:-5] + "-int8.onnx")
    with open(os.path.join(d, "resultat.json"), "w") as f:
        json.dump(res, f, indent=1)


def pi():
    """Mesure sur la Raspberry Pi 5 (banc du cours, groupe prof) des ONNX produits."""
    code = subprocess.run(["ssh", "-o", "BatchMode=yes", "raspberry", "cat", "effdl-bench/code.txt"],
                          capture_output=True, text=True, check=True).stdout.strip()
    fichiers = {"base_r14w32": lire("base_r14w32")["onnx"], "teacher_r14w64": lire("teacher_r14w64")["onnx"],
                "r14w16_seul_g0": lire("r14w16_seul_g0")["onnx"], "r8w16_seul_g0": lire("r8w16_seul_g0")["onnx"],
                "int8_base": lire("int8_base")["onnx_int8"]}
    fichiers.update({f"structure_{t}": lire(f"structure_{t}")["onnx"] for t in TAUX_FILTRES})
    fichiers.update({f"elagage_{t}": lire(f"elagage_{t}")["onnx"] for t in (90,)})
    for nom, fichier in fichiers.items():
        cible = os.path.join(OUT, "pi", nom + ".json")
        if os.path.isfile(cible):
            continue
        os.makedirs(os.path.dirname(cible), exist_ok=True)
        sortie = subprocess.run([sys.executable, "submit.py", fichier, "--group", "prof", "--code", code],
                                cwd=RACINE, capture_output=True, text=True).stdout
        print(nom, sortie, flush=True)
        ident = [l.split()[1] for l in sortie.splitlines() if l.startswith("Submission ")]
        if not ident:
            continue
        import urllib.request
        from submit import DEFAULT_SERVER
        serveur = os.environ.get("EFFDL_SERVER", DEFAULT_SERVER)
        with urllib.request.urlopen(f"{serveur}/api/submission/{ident[0]}", timeout=60) as r:
            s = json.loads(r.read())
        if s.get("etat") == "done":
            with open(cible, "w") as f:
                json.dump(dict(nom=nom, fichier=fichier, depot=ident[0], date=datetime.date.today().isoformat(),
                               **s["resultat"]), f, indent=1)


def dat():
    """Écrit les .dat des figures et le résumé de toutes les mesures."""
    def ecrire(nom, entete, lignes):
        with open(os.path.join(FIG, nom), "w") as f:
            f.write(entete + "\n")
            for l in lignes:
                f.write(" ".join(str(x) for x in l) + "\n")

    tout = {}
    for f in sorted(glob.glob(os.path.join(OUT, "*", "resultat.json"))):
        with open(f) as g:
            r = json.load(g)
        for cle in ("checkpoint", "onnx", "onnx_float", "onnx_int8"):
            if cle in r:
                r[cle] = os.path.relpath(r[cle], RACINE)
        tout[r["nom"]] = r
    for f in sorted(glob.glob(os.path.join(OUT, "pi", "*.json"))):
        with open(f) as g:
            r = json.load(g)
        r["fichier"] = os.path.relpath(r["fichier"], RACINE)
        tout.setdefault(r["nom"], {"nom": r["nom"]})["pi"] = r
    with open(os.path.join(ICI, "resultats.json"), "w") as f:
        json.dump(tout, f, indent=1, ensure_ascii=False)

    if all(f"elagage_{t}" in tout for t in TAUX):
        b = tout["base_r14w32"]
        e = [tout[f"elagage_{t}"] for t in TAUX]
        total = e[0]["config"]["prunable_weights"]
        ecrire("elagage_sans.dat", "taux restants acc",
               [(0, total, b["precision"])] +
               [(t, r["config"]["nonzero_weights"], round(100 * r["config"]["accuracy_after_pruning"], 2))
                for t, r in zip(TAUX, e)])
        ecrire("elagage_avec.dat", "taux restants acc",
               [(t, r["config"]["nonzero_weights"], r["precision"]) for t, r in zip(TAUX, e)])
    if all(f"structure_{t}" in tout for t in TAUX_FILTRES):
        lignes = []
        for nom in ["base_r14w32"] + [f"structure_{t}" for t in TAUX_FILTRES] + ["r14w16_seul_g0"]:
            r = tout.get(nom)
            if r and "precision" in r:
                lat = r.get("pi", {}).get("latency_ms")
                lignes.append((nom, r["params"], r["mac"], r["precision"], f"{lat:.3f}" if lat else "nan"))
        ecrire("structure.dat", "nom params mac acc latence_ms", lignes)
    print(f"{len(tout)} mesures dans scripts/resultats.json")


if __name__ == "__main__":
    sys.path.insert(0, RACINE)
    for etape in sys.argv[1:]:
        {"base": base, "distillation": distillation, "elagage": elagage, "structure": structure,
         "int8": int8, "pi": pi, "dat": dat}[etape]()
