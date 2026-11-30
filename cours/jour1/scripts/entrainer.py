"""Entraînements d'illustration du jour 1 (recette de main.py, lots de 128, graine 0).
Usage : python scripts/entrainer.py NOM PROFONDEUR LARGEUR [--groups G] [--separable] [--sans-da] [--epochs 30]
Écrit fig/NOM.dat (une ligne par époque), scripts/NOM.pt et scripts/NOM.onnx.
"""
import argparse, os, sys, time
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.join(ICI, "..", "..", "..")
sys.path.insert(0, RACINE)
from export_onnx import build_model, export


def separer(model):
    """Remplace chaque convolution 3x3 des blocs par une convolution par canal 3x3 puis une 1x1."""
    for bloc in model.blocks:
        for nom in ("conv1", "conv2"):
            c = getattr(bloc, nom)
            setattr(bloc, nom, nn.Sequential(
                nn.Conv2d(c.in_channels, c.in_channels, 3, stride=c.stride, padding=1, groups=c.in_channels, bias=False),
                nn.Conv2d(c.in_channels, c.out_channels, 1, bias=False)))
    return model


p = argparse.ArgumentParser()
p.add_argument("nom"); p.add_argument("depth", type=int); p.add_argument("width", type=int)
p.add_argument("--groups", type=int, default=1); p.add_argument("--separable", action="store_true")
p.add_argument("--sans-da", action="store_true"); p.add_argument("--epochs", type=int, default=30)
a = p.parse_args()
torch.manual_seed(0)
base = [v2.PILToTensor(), v2.ToDtype(torch.float32, scale=True)]
aug = [v2.PILToTensor(), v2.RandomHorizontalFlip(), v2.RandomCrop(32, padding=4), v2.ToDtype(torch.float32, scale=True)]
data = os.path.join(RACINE, "datasets")
train = datasets.CIFAR10(data, train=True, transform=v2.Compose(base if a.sans_da else aug))
test = datasets.CIFAR10(data, train=False, transform=v2.Compose(base))
tl = DataLoader(train, batch_size=128, shuffle=True, num_workers=8, persistent_workers=True)
vl = DataLoader(test, batch_size=500, num_workers=4, persistent_workers=True)
model = build_model(a.depth, a.width, a.groups)
if a.separable:
    model = separer(model)
params = sum(q.numel() for q in model.parameters())
model = model.cuda()
crit = nn.CrossEntropyLoss()
opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
out = open(os.path.join(ICI, "..", "fig", a.nom + ".dat"), "w")
out.write("epoque perte_train perte_test prec_train prec_test lr secondes\n")
t0 = time.time()
for ep in range(1, a.epochs + 1):
    model.train(); tot = n = ok = 0
    lr = opt.param_groups[0]["lr"]
    for x, y in tl:
        x, y = x.cuda(), y.cuda()
        opt.zero_grad(); o = model(x); loss = crit(o, y); loss.backward(); opt.step()
        tot += loss.item() * len(y); n += len(y); ok += (o.argmax(1) == y).sum().item()
    sched.step()
    model.eval(); vt = vn = vok = 0
    with torch.no_grad():
        for x, y in vl:
            x, y = x.cuda(), y.cuda(); o = model(x)
            vt += crit(o, y).item() * len(y); vn += len(y); vok += (o.argmax(1) == y).sum().item()
    line = f"{ep} {tot/n:.4f} {vt/vn:.4f} {100*ok/n:.2f} {100*vok/vn:.2f} {lr:.5f} {time.time()-t0:.1f}"
    out.write(line + "\n"); out.flush()
print(f"RESULTAT {a.nom} params={params} prec_test={100*vok/vn:.2f} prec_train={100*ok/n:.2f} secondes={time.time()-t0:.0f}", flush=True)
torch.save(model.state_dict(), os.path.join(ICI, a.nom + ".pt"))
export(model, os.path.join(ICI, a.nom + ".onnx"))
