import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

# Inizializzazione (feature=2048 corrisponde al layer avgpool standard)
fid = FrechetInceptionDistance(feature=2048).to(device)
kid = KernelInceptionDistance(subset_size=500).to(device)

# Aggiornamento incrementale sui batch: le immagini devono essere uint8 in [0, 255]
# Per le immagini reali:
fid.update(real_images_uint8, real=True)
kid.update(real_images_uint8, real=True)

# Per le immagini generate dal modello:
fid.update(fake_images_uint8, real=False)
kid.update(fake_images_uint8, real=False)

# Calcolo finale
fid_score = fid.compute().item()
kid_mean, kid_std = kid.compute()