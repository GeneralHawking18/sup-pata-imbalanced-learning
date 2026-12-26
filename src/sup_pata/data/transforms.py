"""Double-augmentation transforms for VICReg (notebook cell 7).

Port note: the notebook used module globals `img_size = 32` and `zoomout_img_size = 48`.
They are constructor arguments here so the same code serves CIFAR (32 px) and
Motorbike (224 px, zoom-out 256 px as in the thesis double-augment table).
"""
import numpy as np
import torch
from PIL import ImageFilter, ImageOps
from torchvision import transforms

IMG_SIZE = 32
ZOOMOUT_IMG_SIZE = 48


# GaussianBlur class
class GaussianBlur(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if np.random.rand() < self.p:
            sigma = np.random.rand() * 1.9 + 0.1
            return img.filter(ImageFilter.GaussianBlur(sigma))
        else:
            return img


# Solarization
class Solarization(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if np.random.rand() < self.p:
            return ImageOps.solarize(img)
        else:
            return img


class VICreg_LowTransform(object):
    def __init__(self, img_size=IMG_SIZE, zoomout_img_size=ZOOMOUT_IMG_SIZE):
        self.transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),  # convert image to tensor
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # normalize
            ]
        )
        self.transform_prime = transforms.Compose(
            [
                transforms.Resize((zoomout_img_size, zoomout_img_size)),  # resize up
                transforms.RandomHorizontalFlip(),  # random horizontal flip
                transforms.RandomCrop(img_size),  # random crop back to img_size
                transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.2, hue=0.1)], p=0.8),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),  # light gaussian blur
                transforms.RandomRotation(10),  # random rotation in [-10, 10] degrees
                transforms.ToTensor(),  # convert image to tensor
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # normalize
            ]
        )


    def __call__(self, sample):
        x1 = self.transform(sample)
        x2 = self.transform_prime(sample)
        return torch.stack([x1, x2], dim = 0)

class VICreg_MediumTransform(object):
    def __init__(self, img_size=IMG_SIZE, zoomout_img_size=ZOOMOUT_IMG_SIZE):
        self.transform = transforms.Compose(
            [
                # transforms.Resized(img_size, interpolation=InterpolationMode.BICUBIC),
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.transform_prime = transforms.Compose(
            [
                # transforms.RandomResizedCrop(img_size, interpolation=InterpolationMode.BICUBIC),
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply([transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                GaussianBlur(p=0.1),
                Solarization(p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __call__(self, sample):
        x1 = self.transform(sample)
        x2 = self.transform_prime(sample)
        return torch.stack([x1, x2], dim = 0)

# TrainTransform class
class VICreg_Transform(object):
    def __init__(self, img_size=IMG_SIZE, zoomout_img_size=ZOOMOUT_IMG_SIZE):
        self.transform = transforms.Compose(
            [
                # transforms.Resized(img_size, interpolation=InterpolationMode.BICUBIC),
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply([transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                GaussianBlur(p=1.0),
                Solarization(p=0.0),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.transform_prime = transforms.Compose(
            [
                # transforms.RandomResizedCrop(img_size, interpolation=InterpolationMode.BICUBIC),
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply([transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                GaussianBlur(p=0.1),
                Solarization(p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __call__(self, sample):
        x1 = self.transform(sample)
        x2 = self.transform_prime(sample)
        return torch.stack([x1, x2], dim = 0)


def plain_transform(img_size=IMG_SIZE):
    """Single-view transform used for evaluation and for non-VICReg training (cells 21, 22, 44)."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        # transforms.RandomCrop((288, 216)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])


TRAIN_TRANSFORMS = {
    "vicreg_low": VICreg_LowTransform,
    "vicreg_medium": VICreg_MediumTransform,
    "vicreg": VICreg_Transform,
}


def build_train_transform(name, img_size=IMG_SIZE, zoomout_img_size=ZOOMOUT_IMG_SIZE):
    if name == "plain":
        return plain_transform(img_size)
    if name is None or name == "default":
        return None
    return TRAIN_TRANSFORMS[name](img_size=img_size, zoomout_img_size=zoomout_img_size)
