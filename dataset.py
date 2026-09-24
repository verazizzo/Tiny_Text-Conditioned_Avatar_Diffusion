import kagglehub
import os

pathDataset10k = "./dataset/10k"
pathDataset100k = "./dataset/100k"
# Download latest version
if not os.path.exists(pathDataset100k):
    path = kagglehub.dataset_download("akp2005/googles-cartoon-set",output_dir=pathDataset100k, force_download=True)
if not os.path.exists(pathDataset10k):
    path = kagglehub.dataset_download("imreallyjohn/cartoonset10k",output_dir=pathDataset10k, force_download=True)
