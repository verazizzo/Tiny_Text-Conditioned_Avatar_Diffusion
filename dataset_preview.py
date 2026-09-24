import os
import glob
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torchvision import transforms
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from PIL import Image

dataset_path = "./dataset"

# Dataset personalizzato con caricamento Attributi
class CartoonDatasetWithAttributes(Dataset):
    def __init__(self, root_dir, transform=None):
        self.image_paths = glob.glob(os.path.join(root_dir, "**", "*.png"), recursive=True)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Caricamento immagine
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
            
        # Caricamento attributi CSV
        csv_path = img_path.replace('.png', '.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path, header=None)
            # Estrae la colonna dei valori (indice 1) e converte in tensore Float
            labels = df.iloc[:, 1].values.astype(np.float32)
            labels_tensor = torch.tensor(labels)
        else:
            labels_tensor = torch.tensor([])

        return image, labels_tensor

# 3. Trasformazioni
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# 4. Inizializzazione Dataset completo
full_dataset = CartoonDatasetWithAttributes(root_dir=dataset_path, transform=transform)

# Estrae un sottoinsieme di 10.000 elementi per limitare il carico computazionale
subset_indices = list(range(10000))
dataset_10k = Subset(full_dataset, subset_indices)

# 5. Split in Train e Test (es. 80% - 20% dei 10k estratti)
train_size = int(0.8 * len(dataset_10k))
test_size = len(dataset_10k) - train_size
train_dataset, test_dataset = random_split(dataset_10k, [train_size, test_size])

print(f"Totale immagini estratte: {len(dataset_10k)}")
print(f"Immagini di training: {len(train_dataset)}")
print(f"Immagini di test: {len(test_dataset)}")

# 6. DataLoader
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

# 6.5 Estrazione dei nomi delle chiavi (header)
# Prende il percorso della prima immagine nel dataset e cerca il rispettivo CSV
primo_percorso_immagine = full_dataset.image_paths[0]
primo_percorso_csv = primo_percorso_immagine.replace('.png', '.csv')

# Legge il CSV e salva la prima colonna (indice 0) come lista di stringhe
df_campione = pd.read_csv(primo_percorso_csv, header=None)
chiavi_attributi = df_campione.iloc[:, 0].tolist()

# 7. Verifica dati caricati (Aggiornata)
def verify_batch(dataloader, chiavi):
    images, labels = next(iter(dataloader))
    print(f"Shape batch immagini: {images.shape}")
    print(f"Shape batch etichette: {labels.shape}\n")
    
    num_immagini_da_mostrare = 4
    fig, axes = plt.subplots(1, num_immagini_da_mostrare, figsize=(15, 4))
    fig.suptitle("Anteprima immagini e attributi (vedi console per i valori grezzi)", fontsize=14)
    
    for i in range(num_immagini_da_mostrare):
        # Elaborazione Immagine
        img_np = images[i].permute(1, 2, 0).cpu().numpy()
        axes[i].imshow(img_np)
        axes[i].axis("off")
        axes[i].set_title(f"Immagine {i}")
        
        # Elaborazione Attributi
        attributi_grezzi = labels[i].tolist()
        
        print(f"--- Immagine {i} ---")
        # zip() accoppia ogni chiave testuale al rispettivo valore numerico
        for chiave, valore in zip(chiavi, attributi_grezzi):
            # Formatta il valore come intero per rimuovere il decimale .0
            print(f"{chiave}: {int(valore)}") 
        print("\n")

    plt.tight_layout()
    plt.show()

verify_batch(train_loader, chiavi_attributi)