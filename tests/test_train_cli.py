"""End-to-end run of train.run() and the evaluate CLI with the Motorbike configs on a
tiny fake dataset (random JPEGs in the expected folder layout), on CPU."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sup_pata import evaluate as evaluate_cli
from sup_pata.config import load_config
from sup_pata.train import run

CONFIG_DIR = Path(__file__).parent.parent / "configs"


@pytest.fixture(scope="module")
def fake_motorbike(tmp_path_factory):
    root = tmp_path_factory.mktemp("motorbike")
    rng = np.random.default_rng(0)
    for split, n in [("train", 15), ("val", 2), ("test", 2)]:
        for cls in range(1, 6):
            folder = root / split / str(cls)
            folder.mkdir(parents=True)
            for i in range(n):
                pixels = rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"{i}.jpg")
    return root


def _overrides(root, tmp_path):
    return [
        f"data.root={root}", "data.img_size=32", "data.zoomout_img_size=48",
        "data.datamodule.num_workers=0", "data.datamodule.train_num_workers=0", "data.datamodule.batch_size=8",
        "encoder.pretrained=false",
        "trainer.accelerator=cpu", "trainer.max_steps=2", "trainer.limit_val_batches=1",
        "trainer.enable_progress_bar=false", "fewshot.N_TRAINING_EPISODES=2",
        f"logs_dir={tmp_path / 'logs'}", f"checkpoint.dirpath={tmp_path / 'ckpt'}",
    ]


@pytest.mark.parametrize("name", ["motorbike_sup_pata", "motorbike_pata", "motorbike_baseline"])
def test_motorbike_config_runs_end_to_end(name, fake_motorbike, tmp_path):
    path = CONFIG_DIR / f"{name}.yaml"
    overrides = _overrides(fake_motorbike, tmp_path)
    trainer, model, metrics = run(load_config(path, overrides))

    assert trainer.global_step == 2
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert "head_accuracy" not in metrics  # dataset_type: null for Motorbike
    written = json.loads(Path(trainer.logger.log_dir, "test_metrics.json").read_text())
    assert written == metrics

    if name != "motorbike_baseline":
        ckpt = tmp_path / "ckpt" / name / "last.ckpt"
        assert ckpt.exists()
        args = ["--config", str(path), "--ckpt", str(ckpt)]
        for item in overrides:
            args += ["--set", item]
        evaluate_cli.main(args)
