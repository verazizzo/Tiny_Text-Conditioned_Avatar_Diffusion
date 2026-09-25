"""Download the Google Cartoon Set (100k) from Kaggle into CFG.raw_dir."""

import os

import kagglehub

from config import CFG

if not os.path.exists(CFG.raw_dir):
    kagglehub.dataset_download("akp2005/googles-cartoon-set", output_dir=CFG.raw_dir, force_download=True)
