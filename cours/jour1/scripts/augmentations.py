"""Augmentations classiques appliquées à une photo, pour la page « Augmentations classiques ».
Usage : python scripts/augmentations.py   (écrit fig/photos/aug_*.jpg, transformations de torchvision.transforms.v2)
"""
import os
import torch
from PIL import Image
from torchvision.transforms import v2

ICI = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.path.join(ICI, "..", "fig", "photos")
img = Image.open(os.path.join(PHOTOS, "leroux.jpg")).convert("RGB").resize((200, 200))
T = {
    "original": v2.Identity(),
    "recadrage": v2.RandomCrop(200, padding=25),
    "symetrie": v2.RandomHorizontalFlip(p=1.0),
    "rotation": v2.RandomRotation((20, 20)),
    "echelle": v2.RandomResizedCrop(200, scale=(0.35, 0.35), ratio=(1.0, 1.0)),
    "jitter": v2.ColorJitter(brightness=(0.55, 0.55), contrast=(1.6, 1.6)),
    "flou": v2.GaussianBlur(kernel_size=15, sigma=(3.0, 3.0)),
    "effacement": v2.Compose([v2.PILToTensor(), v2.RandomErasing(p=1.0, scale=(0.12, 0.12), ratio=(1.0, 1.0)), v2.ToPILImage()]),
}
for nom, t in T.items():
    torch.manual_seed(3)
    t(img).convert("L").save(os.path.join(PHOTOS, f"aug_{nom}.jpg"), quality=88)
    print(nom)
