"""Premier entraînement du jour 1 : ResNet-8, largeur 16, recette de main.py.
Écrit fig/premier_entrainement.dat (une ligne par époque) et un checkpoint.
Usage : python scripts/premier_entrainement.py [epoques] [batch]
"""
import sys, time, os
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.join(ICI, "..", "..", "..")
sys.path.insert(0, RACINE)
from resnet import ResNet

epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 128
torch.manual_seed(0)
train_tf = v2.Compose([v2.PILToTensor(), v2.RandomHorizontalFlip(), v2.RandomCrop(32, padding=4),
                       v2.ToDtype(torch.float32, scale=True)])
test_tf = v2.Compose([v2.PILToTensor(), v2.ToDtype(torch.float32, scale=True)])
data = os.path.join(RACINE, "datasets")
train = datasets.CIFAR10(data, train=True, download=False, transform=train_tf)
test = datasets.CIFAR10(data, train=False, download=False, transform=test_tf)
tl = DataLoader(train, batch_size=batch, shuffle=True, num_workers=8, persistent_workers=True)
vl = DataLoader(test, batch_size=500, num_workers=4, persistent_workers=True)
w = 16
model = ResNet([(w, 1, [1, 1]), (w * 2, 2, [1, 1]), (w * 4, 2, [1, 1])]).cuda()
crit = nn.CrossEntropyLoss()
opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
out = open(os.path.join(ICI, "..", "fig", "premier_entrainement.dat"), "w")
out.write("epoque perte_train perte_test prec_train prec_test lr secondes\n")
t0 = time.time()
for ep in range(1, epochs + 1):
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
    print(line, flush=True); out.write(line + "\n"); out.flush()
torch.save(model.state_dict(), os.path.join(ICI, "resnet8_w16.pt"))
