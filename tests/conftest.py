import random

import numpy as np
import pytest
import torch

from sup_pata.data.base import ImbalancedDataset


class TwoViews:
    """Tensor stand-in for the VICReg transforms: returns a stacked pair of views."""

    def __call__(self, x):
        return torch.stack([x, x.flip(-1)], dim=0)


class RandomImageDataset(ImbalancedDataset):
    """Random 3x16x16 images with a long-tailed label distribution, no files needed."""

    counts = (24, 16, 10, 8, 6)
    img_size = 16

    def read_data(self):
        g = torch.Generator().manual_seed(0 if self.data_type == "train" else 1)
        counts = self.counts if self.data_type == "train" else (4,) * len(self.counts)
        for c, n in enumerate(counts):
            self.label += [c] * n
        self.images = torch.rand(len(self.label), 3, self.img_size, self.img_size, generator=g)

    def __getitem__(self, idx):
        image = self.images[idx]
        if self.transform is not None and isinstance(self.transform, TwoViews):
            image = self.transform(image)
        return image, torch.tensor(int(self.label[idx]))


def small_configs(vicreg_training=True, fewshot=True):
    return {
        "data": {"root": "unused", "img_size": 16, "val_split": "test",
                 "datamodule": {"batch_size": 8, "num_workers": 0, "train_num_workers": 0}},
        "fewshot": {"fewshot_learning": fewshot, "N_WAY": 3, "N_SHOT": 2, "N_QUERY": 3,
                    "N_TRAINING_EPISODES": 4, "N_VALIDATION_TASKS": 1},
        "vicreg": {"vicreg_training": vicreg_training, "lambda_supervised": 1, "phi": 0.5},
        "sigma_alignment": 1,
        "smoothing": {"label_smoothing": 0.1},
    }


@pytest.fixture(autouse=True)
def _seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
