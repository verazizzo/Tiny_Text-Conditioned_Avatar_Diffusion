import kagglehub
import os

pathDataset = "./dataset"
# Download latest version
if os.path.exists(pathDataset):
    path = pathDataset
else:
    path = kagglehub.dataset_download("akp2005/googles-cartoon-set", path=pathDataset )

print("Path to dataset files:", path)