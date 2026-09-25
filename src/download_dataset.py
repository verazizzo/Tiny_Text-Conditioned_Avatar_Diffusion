"""Download the Google Cartoon Set (100k) from Kaggle into CFG.raw_dir."""

import os

from src.config import CFG


def download_dataset():
    """Download the dataset unless CFG.raw_dir already exists."""
    if os.path.exists(CFG.raw_dir):
        print(f"Dataset already in {CFG.raw_dir}, download skipped")
        return
    import kagglehub

    kagglehub.dataset_download("akp2005/googles-cartoon-set", output_dir=CFG.raw_dir, force_download=True)
