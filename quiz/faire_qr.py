"""Refait images/qr.svg à partir de adresse.txt (à relancer si l'adresse du quiz change).
Demande le paquet segno : python3 -m venv /tmp/qr && /tmp/qr/bin/pip install segno && /tmp/qr/bin/python faire_qr.py
"""
import os, segno
ici = os.path.dirname(os.path.abspath(__file__))
url = open(os.path.join(ici, "adresse.txt")).read().strip()
segno.make(url, error="m").save(os.path.join(ici, "images", "qr.svg"), scale=10, border=2, dark="#000", light="#fff")
print("QR code de", url)
