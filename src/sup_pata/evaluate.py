"""Evaluate a saved checkpoint on the test split (notebook cell 48).

    uv run python -m sup_pata.evaluate --config configs/cifar10_lt_sup_pata.yaml \
        --ckpt checkpoints/cifar10_lt_sup_pata/last.ckpt
"""
import argparse
import json

import lightning as L

from .config import load_config
from .train import MODELS, build_datamodule, build_encoder_from_config, predict_and_evaluate, seed_all


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    configs = load_config(args.config, args.set)
    seed_all(configs.get('seed', 0))
    encoder = build_encoder_from_config(configs)
    model_class = MODELS[configs['method']]
    # hyperparameters are stored in the checkpoint; only the encoder module is passed in
    model = model_class.load_from_checkpoint(args.ckpt, encoder = encoder, map_location = "cpu")

    datamodule = build_datamodule(configs)
    trainer = L.Trainer(accelerator = (configs.get('trainer') or {}).get('accelerator', 'auto'), devices = 1, logger = False)
    metrics = predict_and_evaluate(trainer, model, datamodule, configs['dataset'].get('dataset_type'))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
