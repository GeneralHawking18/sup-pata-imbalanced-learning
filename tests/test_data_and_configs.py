from pathlib import Path

import numpy as np
import pytest

from sup_pata.config import load_config, model_kwargs, typical_kwargs
from sup_pata.data.cifar import IMBALANCECIFAR10
from sup_pata.data.motorbike import MotorDataset
from sup_pata.models import PATA, PrototypicalNetworks, TypicalModel, resnet32

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))


def test_cifar10_lt_class_counts():
    # same numbers as the notebook output of cell 13
    obj = IMBALANCECIFAR10.__new__(IMBALANCECIFAR10)
    obj.data = np.zeros((50000, 1))
    counts = obj.get_img_num_per_cls(10, "exp", 0.01)
    assert counts == [5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50]


def test_motorbike_folder_layout(tmp_path):
    from PIL import Image

    for split, per_class in [("train", [3, 2, 1, 1, 2]), ("val", [1, 1, 1, 1, 1])]:
        for cls, n in enumerate(per_class, start=1):
            folder = tmp_path / split / str(cls)
            folder.mkdir(parents=True)
            for i in range(n):
                Image.new("RGB", (8, 8)).save(folder / f"{i}.jpg")
    ds = MotorDataset(root=str(tmp_path), data_type="train")
    assert ds.cal_label_freq() == [3, 2, 1, 1, 2]
    assert sorted(set(ds.label)) == [0, 1, 2, 3, 4]
    image, label = ds[0]
    assert label.dtype.is_floating_point is False


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_configs_build_models(path):
    configs = load_config(path, ["trainer.max_epochs=1"])
    assert configs["trainer"]["max_epochs"] == 1
    encoder = resnet32()
    if configs["method"] == "baseline":
        model = TypicalModel(encoder=encoder, num_classes=5, **typical_kwargs(configs))
    else:
        model_class = PATA if configs["method"] == "pata" else PrototypicalNetworks
        model = model_class(encoder=encoder, num_classes=5, **model_kwargs(configs))
    model.configure_optimizers()
