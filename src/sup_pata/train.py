"""Training entry point (notebook cells 4, 42 and 44).

    uv run python -m sup_pata.train --config configs/cifar10_lt_sup_pata.yaml
    uv run python -m sup_pata.train --config configs/cifar10_lt_sup_pata.yaml \
        --set trainer.max_epochs=3 --set fewshot.N_TRAINING_EPISODES=50

After fitting, the script predicts on the test split with the final weights and writes
the metrics of `sup_pata.metrics.evaluate` to `<run dir>/test_metrics.json`, like the
"Evaluate" cell of the notebook.
"""
import argparse
import json
import os
import random

import lightning as L
import numpy as np
import torch
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.callbacks import ModelCheckpoint

from .config import load_config, model_kwargs, typical_kwargs
from .data import DATASETS, DataModule, FewShotDataModule, build_train_transform
from .metrics import evaluate
from .models import PATA, PrototypicalNetworks, TypicalModel, build_encoder

MODELS = {"sup_pata": PrototypicalNetworks, "pata": PATA, "baseline": TypicalModel}


def seed_all(seed):
    # notebook cell 4
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_encoder_from_config(configs):
    enc = configs['encoder']
    return build_encoder(
        enc['name'],
        pretrained = enc.get('pretrained', False),
        weights = enc.get('weights'),
        freeze = enc.get('freeze', False),
        use_norm = enc.get('use_norm', True),
    )


def build_datamodule(configs):
    dataset_class = DATASETS[configs['dataset']['name']]
    dataset_kwargs = dict(configs['dataset'].get('kwargs') or {})
    if configs['vicreg']['vicreg_training']:
        train_transform = build_train_transform(
            configs.get('train_transform', 'vicreg_medium'),
            img_size = configs['data'].get('img_size', 32),
            zoomout_img_size = configs['data'].get('zoomout_img_size', 48),
        )
    else:
        train_transform = build_train_transform('plain', img_size = configs['data'].get('img_size', 32))

    module_class = FewShotDataModule if configs['fewshot']['fewshot_learning'] else DataModule
    return module_class(
        configs,
        dataset_class = dataset_class,
        train_transform = train_transform,
        dataset_kwargs = dataset_kwargs,
    )


def build_model(configs, encoder, num_classes):
    method = configs['method']
    if method == "baseline":
        return TypicalModel(encoder = encoder, num_classes = num_classes, **typical_kwargs(configs))
    return MODELS[method](encoder = encoder, num_classes = num_classes, **model_kwargs(configs))


def build_trainer(configs):
    tb_logger = pl_loggers.TensorBoardLogger(save_dir = configs.get('logs_dir', 'logs'), name = configs.get('name', configs['method']))
    ckpt = configs.get('checkpoint', {})
    checkpoint_callback = ModelCheckpoint(
        dirpath = os.path.join(ckpt.get('dirpath', 'checkpoints'), configs.get('name', configs['method'])),
        filename='{epoch}-{accuracy:.4f}-{val_loss:.4f}',
        save_top_k = ckpt.get('save_top_k', 10),
        verbose = True,
        monitor = "accuracy",
        mode = 'max',
        save_last = True,
    )
    trainer_kwargs = dict(
        accelerator = 'auto',
        devices = 1,
        max_epochs = 20,
        reload_dataloaders_every_n_epochs = 1,
        log_every_n_steps = 1,
    )
    trainer_kwargs.update(configs.get('trainer') or {})
    return L.Trainer(callbacks=[checkpoint_callback], logger = tb_logger, **trainer_kwargs)


def predict_and_evaluate(trainer, model, datamodule, dataset_type):
    datamodule.setup('predict')
    y_pred = trainer.predict(model, dataloaders = datamodule.predict_dataloader(), return_predictions=True)
    y_pred = [p for batch in y_pred for p in batch]
    y_true = [int(y) for y in datamodule.predict_set.label]
    metrics = evaluate(y_pred, y_true, dataset_type = dataset_type)
    return {k: float(v) for k, v in metrics.items()}


def run(configs):
    seed_all(configs.get('seed', 0))
    print("All configurations: ")
    print(json.dumps(configs, indent=4))

    encoder = build_encoder_from_config(configs)
    datamodule = build_datamodule(configs)
    datamodule.setup('fit')
    num_classes = len(datamodule.train_set.cal_label_freq())
    print("Frequence of training dataset: ", datamodule.train_set.cal_label_freq())

    model = build_model(configs, encoder, num_classes)
    trainer = build_trainer(configs)
    trainer.fit(model = model, datamodule = datamodule)

    metrics = None
    if configs.get('evaluate_after_fit', True):
        print("---------------------------------------")
        metrics = predict_and_evaluate(trainer, model, datamodule, configs['dataset'].get('dataset_type'))
        out_dir = trainer.logger.log_dir
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"test metrics written to {os.path.join(out_dir, 'test_metrics.json')}")
    return trainer, model, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML experiment file in configs/")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value, e.g. trainer.max_epochs=3")
    args = parser.parse_args(argv)
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
