import kagglehub
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

#import torchvision.transforms as transforms #to apply transformations to the data (e.g., convert images to tensors)
#from torch.utils.data.sampler import SubsetRandomSampler  #to create a sampler that samples elements randomly from a given list of indices

pathDataset = "./dataset"
# Download latest version
if not os.path.exists(pathDataset):
    path = kagglehub.dataset_download("akp2005/googles-cartoon-set",output_dir=pathDataset, force_download=True)


# number of subprocesses to use for data loading
num_workers = 0
# how many samples per batch to load
batch_size = 20
# percentage of training set to use as validation
valid_size = 0.2

# augment only the training dataset 
train_transform = transforms.Compose([
    #transforms.RandomHorizontalFlip(),  # randomly flip the image horizontally
    #transforms.RandomRotation(10),      # randomly rotate the image by up to 10 degrees
    transforms.ToTensor(),
    #transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), # normalize pixel values to a similar scale
    transforms.Resize((64, 64)),
])

# do not apply random augmentation to test/validation data
# because evaluation must be deterministic and comparable
test_transform = transforms.Compose([
    transforms.ToTensor(),
    #transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

dataset = glob.glob(os.path.join(pathDataset, "**", "*.png"), recursive=True)
transform = transform