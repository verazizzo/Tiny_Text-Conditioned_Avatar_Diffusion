import kagglehub
import os

pathDataset = "./dataset"
# Download latest version
if not os.path.exists(pathDataset):
    path = kagglehub.dataset_download("akp2005/googles-cartoon-set",output_dir=pathDataset )
    path = kagglehub.dataset_download("imreallyjohn/cartoonset10k",output_dir=pathDataset )
