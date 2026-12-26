from .base import ImbalancedDataset
from .cifar import CIFAR10LTDataset, IMBALANCECIFAR10, IMBALANCECIFAR100
from .datamodule import DataModule, FewShotDataModule
from .imagenet_lt import ImageNetLTDataset
from .motorbike import MotorDataset
from .naver import Naver2Dataset
from .sampler import TaskSampler
from .transforms import (
    GaussianBlur,
    Solarization,
    VICreg_LowTransform,
    VICreg_MediumTransform,
    VICreg_Transform,
    build_train_transform,
    plain_transform,
)

DATASETS = {
    "cifar10_lt": IMBALANCECIFAR10,
    "cifar100_lt": IMBALANCECIFAR100,
    "cifar10_lt_hf": CIFAR10LTDataset,
    "imagenet_lt": ImageNetLTDataset,
    "motorbike": MotorDataset,
    "naver": Naver2Dataset,
}
