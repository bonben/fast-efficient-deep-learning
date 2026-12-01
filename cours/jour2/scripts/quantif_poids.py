"""Quantification simulée des poids seuls du réseau de base, sur 8, 6, 4, 3 et 2 bits.

Usage, depuis la racine du dépôt :
    python cours/jour2/scripts/quantif_poids.py CHECKPOINT [--epochs 5] [--lr 0.01]

Quantification uniforme symétrique, un facteur d'échelle par filtre (par neurone pour la couche
dense), appliquée aux poids de toutes les convolutions et de la couche dense. Les activations, les
BatchNorm et le biais de la couche dense restent en flottants 32 bits.
  - sans fine-tuning : les poids entraînés sont arrondis, le réseau est évalué tel quel ;
  - avec fine-tuning : 5 époques de la boucle de main.py (lr 0,01), les poids étant quantifiés
    dans la passe avant et le gradient passant comme si l'arrondi n'existait pas
    (straight-through estimator).
Écrit fig/quantif_ptq.dat, fig/quantif_qat.dat, fig/quantif_ref.dat et scripts/quantif_poids.json.
Reprend le script du cours ENSTA (cours4_compression/scripts/snippets.py).
"""
import argparse
import copy
import datetime
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, "..", "..", ".."))
sys.path.insert(0, RACINE)
from main import data_loaders, evaluate, set_seed, train  # noqa: E402
from resnet import load_model  # noqa: E402

BITS = (8, 6, 4, 3, 2)


def quantifier(w, bits):
    """2^(bits-1) - 1 niveaux de chaque côté de zéro, une échelle par filtre."""
    qmax = 2 ** (bits - 1) - 1
    dims = tuple(range(1, w.dim()))
    echelle = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-8) / qmax
    return torch.round(w / echelle).clamp(-qmax, qmax) * echelle


class FauxQuant(nn.Module):
    """Remplace le poids par sa version quantifiée sans bloquer le gradient (straight-through)."""

    def __init__(self, bits):
        super().__init__()
        self.bits = bits

    def forward(self, w):
        return w + (quantifier(w, self.bits) - w).detach()


def modele_quantifie(modele, bits):
    modele = copy.deepcopy(modele)
    for m in modele.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            parametrize.register_parametrization(m, "weight", FauxQuant(bits))
    return modele


def taille_ko(modele, bits):
    """Poids des convolutions et de la couche dense sur `bits` bits, le reste sur 32 bits."""
    total = 0
    for m in modele.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            total += m.weight.numel() * bits + (m.bias.numel() * 32 if m.bias is not None else 0)
        elif isinstance(m, nn.BatchNorm2d):
            total += 2 * m.num_features * 32
    return round(total / 8 / 1000, 1)


def ecrire(nom, lignes):
    with open(os.path.join(ICI, "..", "fig", nom), "w") as f:
        f.write("bits acc\n")
        for l in lignes:
            f.write(" ".join(str(x) for x in l) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", dest="learning_rate", type=float, default=0.01)
    a = p.parse_args()
    a.batch_size, a.momentum, a.weight_decay, a.mixup, a.workers = 128, 0.9, 5e-4, False, 8

    appareil = torch.device("cuda")
    base = load_model(a.checkpoint).to(appareil)
    train_loader, test_loader = data_loaders(a)
    pc = lambda m: round(100 * evaluate(m, test_loader, appareil)[1], 2)
    res = dict(date=datetime.date.today().isoformat(), checkpoint=os.path.relpath(a.checkpoint, RACINE),
               epochs=a.epochs, lr=a.learning_rate, graine=0,
               flottant=dict(bits=32, taille_ko=taille_ko(base, 32), precision=pc(base)), ptq=[], qat=[])
    print("flottant", res["flottant"], flush=True)
    for bits in BITS:
        res["ptq"].append(dict(bits=bits, taille_ko=taille_ko(base, bits), precision=pc(modele_quantifie(base, bits))))
        print("sans fine-tuning", res["ptq"][-1], flush=True)
    for bits in BITS:
        set_seed(0)
        m = modele_quantifie(base, bits)
        precision = round(100 * train(m, train_loader, test_loader, a), 2)
        res["qat"].append(dict(bits=bits, taille_ko=taille_ko(base, bits), precision=precision))
        print("avec fine-tuning", res["qat"][-1], flush=True)
    with open(os.path.join(ICI, "quantif_poids.json"), "w") as f:
        json.dump(res, f, indent=1)
    ecrire("quantif_ptq.dat", [(r["bits"], r["precision"]) for r in res["ptq"]])
    ecrire("quantif_qat.dat", [(r["bits"], r["precision"]) for r in res["qat"]])
    ecrire("quantif_ref.dat", [(1.5, res["flottant"]["precision"]), (8.5, res["flottant"]["precision"])])
