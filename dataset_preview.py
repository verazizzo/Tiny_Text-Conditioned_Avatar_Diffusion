import os
import glob
import textwrap
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torchvision import transforms
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from PIL import Image

from build_legend import load_legend, legend_name, make_caption

dataset_path = "./dataset"

# Dataset personalizzato con caricamento Attributi
class CartoonDatasetWithAttributes(Dataset):
    def __init__(self, root_dir, transform=None):
        self.image_paths = glob.glob(os.path.join(root_dir, "**", "*.png"), recursive=True)
        self.transform = transform
        # Index -> English name mapping used to build the captions
        self.legend = load_legend()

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
            # Attributes by name (not by row order) to build the caption
            attrs = dict(zip(df.iloc[:, 0], df.iloc[:, 1].astype(int)))
            caption = make_caption(attrs, self.legend)
        else:
            labels_tensor = torch.tensor([])
            caption = ""

        return image, labels_tensor, caption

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

# 7. Visualizzatore Dinamico Interattivo
def visualizzatore_dinamico(dataset, chiavi):
    # Crea una figura con due aree: una per l'immagine, una per il testo
    fig, (ax_img, ax_txt) = plt.subplots(1, 2, figsize=(10, 5))
    fig.canvas.manager.set_window_title("Preview Dataset")
    
    # Memorizziamo l'indice in un dizionario per renderlo modificabile dalla funzione interna
    stato = {'indice': 0}
    
    def aggiorna_schermo(idx):
        ax_img.clear()
        ax_txt.clear()
        
        # Estrazione diretta tramite il metodo __getitem__ della classe Dataset
        image, labels, caption = dataset[idx]
        
        # Rendering dell'immagine
        img_np = image.permute(1, 2, 0).cpu().numpy()
        ax_img.imshow(img_np)
        ax_img.axis("off")
        ax_img.set_title(f"Campione {idx} di {len(dataset)-1}")
        
        # Rendering degli attributi come testo sulla parte destra della finestra
        ax_txt.axis("off")
        attributi_grezzi = labels.tolist()
        
        # Costruisce una singola stringa multi-riga formattata
        # Each line: attribute: index (legend name)
        legend = full_dataset.legend
        testo_formattato = "\n".join([f"{chiave}: {int(valore)} ({legend_name(legend, chiave, int(valore))})"
                                      for chiave, valore in zip(chiavi, attributi_grezzi)])

        # Inserisce il testo nel grafico destro
        ax_txt.text(0.0, 0.78, testo_formattato, fontsize=9, va='top', ha='left', family='monospace')

        # Caption shown above the attribute list
        ax_txt.text(0.0, 1.0, textwrap.fill(caption, 55), fontsize=11, va='top', ha='left', fontweight='bold')
        
        fig.canvas.draw()

    def gestore_tastiera(event):
        # Incrementa o decrementa l'indice in base al tasto premuto, mantenendo i limiti del dataset
        if event.key == 'right':
            stato['indice'] = min(stato['indice'] + 1, len(dataset) - 1)
            aggiorna_schermo(stato['indice'])
        elif event.key == 'left':
            stato['indice'] = max(stato['indice'] - 1, 0)
            aggiorna_schermo(stato['indice'])

    # Collega la pressione dei tasti della tastiera alla funzione Python
    fig.canvas.mpl_connect('key_press_event', gestore_tastiera)
    
    # Mostra la prima immagine all'avvio
    aggiorna_schermo(stato['indice'])
    plt.tight_layout()
    plt.show()

# Esecuzione passata direttamente al dataset
visualizzatore_dinamico(train_dataset, chiavi_attributi)