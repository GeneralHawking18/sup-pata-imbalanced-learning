"""Plain-YAML configs.

The YAML files mirror the `configs` dict of the notebook (cells 41 and 42), plus a few
sections for things the notebook set in code: dataset, encoder, transform, optimizer,
trainer and checkpointing. Values can be overridden from the command line with
`--set key.sub=value` (the value is parsed as YAML, so `--set trainer.max_epochs=3`
gives an int).
"""
import copy

import yaml


def load_config(path, overrides=()):
    with open(path) as f:
        configs = yaml.safe_load(f)
    for item in overrides:
        key, _, value = item.partition("=")
        set_by_path(configs, key.strip(), yaml.safe_load(value))
    return configs


def set_by_path(configs, dotted_key, value):
    node = configs
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value
    return configs


def model_kwargs(configs):
    """Keyword arguments for PrototypicalNetworks / PATA, built like notebook cell 44."""
    kwargs = dict(
        sigma_alignment = configs['sigma_alignment'],
        **configs['model'],
        **configs['vicreg'],
        **configs['smoothing'],
    )
    kwargs.update(
        optimizer = copy.deepcopy(configs.get('optimizer')),
        eval_head = configs.get('eval_head', 'aligner'),
        label_mask = configs.get('label_mask', False),
        dataset_type = configs['dataset'].get('dataset_type'),
        vicreg_loss_kwargs = configs.get('vicreg_loss'),
    )
    return kwargs


def typical_kwargs(configs):
    """Keyword arguments for the TypicalModel baseline (notebook cell 44, else-branch)."""
    return dict(
        lambda_supervised = configs['vicreg']['lambda_supervised'],
        vicreg_training = configs['vicreg']['vicreg_training'],
        dataset_type = configs['dataset'].get('dataset_type'),
        **configs['model'],
        **configs['smoothing'],
    )
