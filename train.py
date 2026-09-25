"""Training entry point: prepares the data, then trains the model.

Run from the project root:  py train.py
"""

from src.config import set_seed
from src.data_loading import make_dataloaders
from src.download_dataset import download_dataset
from src.preprocessing import preprocess_images
from utils.build_legend import build_captions, build_index, check_legend


def prepare_data():
    """Download the dataset (if missing), index the attributes, check the legend,
    cache the captions, preprocess the images."""
    download_dataset()
    build_index()
    check_legend()
    build_captions()
    preprocess_images()


def train(train_loader, test_loader):
    # The diffusion model is not implemented yet: it will be trained here.
    print("Training not implemented yet")


if __name__ == "__main__":
    set_seed()
    prepare_data()
    train_loader, test_loader = make_dataloaders()
    print(f"Training images: {len(train_loader.dataset)}, test images: {len(test_loader.dataset)}")
    train(train_loader, test_loader)
