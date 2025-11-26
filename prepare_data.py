
import torch

import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10, CIFAR100, MNIST, FashionMNIST

from torch.utils.data import DataLoader, Subset

# 1. Define Dataset-Specific Constants
DATASETS = {
    'CIFAR10': {
        'cls': CIFAR10,
        'mean': (0.5, 0.5, 0.5), 'std': (0.5, 0.5, 0.5),
        'channels': 3, 'size': 32
    },
    'CIFAR100': {
        'cls': CIFAR100,
        'mean': (0.5, 0.5, 0.5), 'std': (0.5, 0.5, 0.5),
        'channels': 3, 'size': 32
    },
    'MNIST': {
        'cls': MNIST,
        'mean': (0.5,), 'std': (0.5,),
        'channels': 1, 'size': 28 # Will resize to 32
    },
    'FashionMNIST': {
        'cls': FashionMNIST,
        'mean': (0.5,), 'std': (0.5,),
        'channels': 1, 'size': 28 # Will resize to 32
    }
}



def prepare_data(dataset_name='CIFAR10', batch_size=4, num_workers=2, train_sample_size=None, test_sample_size=None):
    # 1. Define Dataset-Specific Constants

    print(f"--- Preparing Data: {dataset_name} ---")
    if dataset_name not in DATASETS:
        raise ValueError(f"Dataset {dataset_name} not supported. Choose from: {list(DATASETS.keys())}")

    info = DATASETS[dataset_name]

    # 2. Build Transforms
    # ViT likes multiples of patch_size (e.g., 4 or 8).
    # MNIST (28x28) is usually resized to 32x32 for compatibility with standard ViT configs.
    transforms_list = [
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(info['mean'], info['std'])
    ]

    train_transform = transforms.Compose([
        # 1. Geometric / Pixel Augmentations (Work on PIL Images 0-255)
        transforms.Resize((32, 32)),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),

        # --- Place AutoAugment HERE (Before ToTensor) ---
        transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),

        # 2. Convert to Float Tensor (0.0 - 1.0)
        transforms.ToTensor(),

        # 3. Normalization (Math on Float Tensors)
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),

        # 4. Erasure (Works on Tensors)
        transforms.RandomErasing(p=0.25)
    ])

    test_transform = transforms.Compose(transforms_list)

    # 3. Load Datasets
    DatasetClass = info['cls']
    train_set = DatasetClass(root='./data', train=True, download=True, transform=train_transform)
    test_set = DatasetClass(root='./data', train=False, download=True, transform=test_transform)

    # Subsampling
    if train_sample_size is not None:
        indices = torch.randperm(len(train_set))[:train_sample_size]
        train_set = Subset(train_set, indices)
    if test_sample_size is not None:
        indices = torch.randperm(len(test_set))[:test_sample_size]
        test_set = Subset(test_set, indices)

    # 4. Dataloaders
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # 5. Extract Metadata
    if hasattr(train_set, 'classes'):
        # CIFAR returns list of strings
        classes = train_set.classes
    else:
        # MNIST returns nothing, we make string labels "0", "1", etc.
        # Use original dataset from Subset if necessary
        root_set = train_set.dataset if isinstance(train_set, Subset) else train_set
        classes = [str(i) for i in range(len(root_set.classes))] if hasattr(root_set, 'classes') else [str(i) for i in
                                                                                                       range(10)]

    # Metadata package for Model Config
    meta = {
        'num_classes': len(classes),
        'num_channels': info['channels'],
        'image_size': 32,
        'class_names': classes
    }

    return train_loader, test_loader, meta