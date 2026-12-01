"""Descente de gradient sur une perte jouet à deux paramètres : écrit fig/descente_a.dat et fig/descente_b.dat.
La même fonction est tracée par fig/descente.tex."""
import math, os

def perte(x, y):
    # une colline à l'arrière, deux vallées à l'avant (la droite est la plus profonde)
    return (1.3 * math.exp(-(x ** 2 + (y - 1.1) ** 2) / 0.9)
            - 1.1 * math.exp(-((x - 1.15) ** 2 + (y + 0.7) ** 2) / 0.55)
            - 0.75 * math.exp(-((x + 1.15) ** 2 + (y + 0.7) ** 2) / 0.55) + 0.06 * (x * x + y * y))

def gradient(x, y, h=1e-5):
    return ((perte(x + h, y) - perte(x - h, y)) / (2 * h), (perte(x, y + h) - perte(x, y - h)) / (2 * h))

ici = os.path.dirname(os.path.abspath(__file__))
for nom, (x, y) in (("a", (0.22, 0.75)), ("b", (-0.22, 0.75))):
    with open(os.path.join(ici, "..", "fig", f"descente_{nom}.dat"), "w") as f:
        f.write("w1 w2 perte\n")
        for pas in range(61):
            if pas % 3 == 0:
                f.write(f"{x:.4f} {y:.4f} {perte(x, y) + 0.04:.4f}\n")
            gx, gy = gradient(x, y)
            x, y = x - 0.12 * gx, y - 0.12 * gy
    print(nom, round(x, 2), round(y, 2), round(perte(x, y), 3))
