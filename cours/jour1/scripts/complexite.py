"""Paramètres et multiplications-accumulations (MAC) des ResNet du dépôt, couche par couche."""
import sys, os
import torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from resnet import ResNet
B = {8: [1, 1, 1], 14: [2, 2, 2], 18: [2, 2, 2, 2]}
def build_model(d, w, g):
    return ResNet(B[d], [w], g)

def mesure(model):
    rows = []
    def hook(name):
        def f(m, i, o):
            if isinstance(m, nn.Conv2d):
                p = m.weight.numel(); mac = p * o.shape[2] * o.shape[3]
                rows.append((name, f"conv {m.kernel_size[0]}x{m.kernel_size[0]} {m.in_channels}->{m.out_channels} s{m.stride[0]}", tuple(o.shape[1:]), p, mac))
            elif isinstance(m, nn.BatchNorm2d):
                rows.append((name, "bn", tuple(o.shape[1:]), 2 * m.num_features, 0))
            elif isinstance(m, nn.Linear):
                rows.append((name, f"linear {m.in_features}->{m.out_features}", tuple(o.shape[1:]), m.weight.numel() + m.bias.numel(), m.weight.numel()))
        return f
    for n, m in model.named_modules():
        m.register_forward_hook(hook(n))
    model.eval()(torch.zeros(1, 3, 32, 32))
    return rows

if __name__ == "__main__":
    for d in (8, 14, 18):
        for w in (16, 32, 64):
            r = mesure(build_model(d, w, 1))
            print(f"ResNet-{d} largeur {w}: params {sum(x[3] for x in r):,}  MAC {sum(x[4] for x in r):,}")
    print()
    for x in mesure(build_model(8, 16, 1)):
        print(x)

    # Répartition par étage pour ResNet-8 largeur 16 (convolutions et couche dense, sans BatchNorm)
    r = [x for x in mesure(build_model(8, 16, 1)) if x[1] != "bn"]
    etages = {"32x32": [x for x in r if x[0] in ("conv1",) or x[0].startswith("blocks.0")],
              "16x16": [x for x in r if x[0].startswith("blocks.1")],
              "8x8": [x for x in r if x[0].startswith("blocks.2")],
              "dense": [x for x in r if x[0] == "linear"]}
    P = sum(x[3] for x in r); M = sum(x[4] for x in r)
    ici = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(ici, "..", "fig", "repartition.dat"), "w") as f:
        f.write("etage params mac part_params part_mac\n")
        for k, v in etages.items():
            p = sum(x[3] for x in v); m = sum(x[4] for x in v)
            f.write(f"{k} {p} {m} {100*p/P:.1f} {100*m/M:.1f}\n")
