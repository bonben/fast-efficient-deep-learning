"""Descente de gradient sur une perte jouet à deux paramètres : écrit fig/descente_a.dat et fig/descente_b.dat.
La même fonction est tracée par fig/descente.tex."""
import math, os

def perte(x, y):
    return (1.3 - math.exp(-((x - 1) ** 2 + (y - 0.3) ** 2))
            - 0.6 * math.exp(-((x + 1.2) ** 2 + (y + 0.5) ** 2) / 0.8) + 0.05 * (x * x + y * y))

def gradient(x, y, h=1e-5):
    return ((perte(x + h, y) - perte(x - h, y)) / (2 * h), (perte(x, y + h) - perte(x, y - h)) / (2 * h))

ici = os.path.dirname(os.path.abspath(__file__))
for nom, (x, y) in (("a", (-0.25, 1.9)), ("b", (-1.3, 1.7))):
    with open(os.path.join(ici, "..", "fig", f"descente_{nom}.dat"), "w") as f:
        f.write("w1 w2 perte\n")
        for pas in range(41):
            if pas % 2 == 0:
                f.write(f"{x:.4f} {y:.4f} {perte(x, y) + 0.02:.4f}\n")
            gx, gy = gradient(x, y)
            x, y = x - 0.25 * gx, y - 0.25 * gy
    print(nom, round(x, 2), round(y, 2), round(perte(x, y), 3))
