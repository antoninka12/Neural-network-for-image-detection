"""Rozszerzenie istniejącej sieci MNISTCNN na obrazy CIFAR-10."""
from torch import nn
from torchvision import datasets, transforms

from mnist_model import MNISTCNN


class CIFAR10CNN(MNISTCNN):
    def __init__(self):
        super().__init__()
        # CIFAR-10: obraz RGB, 3 x 32 x 32.
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        # Po dwóch poolingach: 32 x 8 x 8.
        self.fc1 = nn.Linear(32 * 8 * 8, 64)


def get_cifar10_datasets():
    transform = transforms.ToTensor()
    train = datasets.CIFAR10(
        root="data", train=True, download=True, transform=transform
    )
    test = datasets.CIFAR10(
        root="data", train=False, download=True, transform=transform
    )
    return train, test
