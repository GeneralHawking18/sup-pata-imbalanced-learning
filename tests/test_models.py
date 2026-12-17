"""CPU smoke tests: two optimisation steps of PATA, Sup-PATA and the baseline on random tensors."""
import lightning as L
import pytest
import torch

from sup_pata.data.datamodule import DataModule, FewShotDataModule
from sup_pata.models import PATA, PrototypicalNetworks, TypicalModel, resnet32

from conftest import RandomImageDataset, TwoViews, small_configs


def _trainer():
    return L.Trainer(
        accelerator="cpu", devices=1, max_steps=2, limit_val_batches=1, num_sanity_val_steps=0,
        logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
    )


def _fewshot(vicreg=True):
    configs = small_configs(vicreg_training=vicreg)
    dm = FewShotDataModule(configs, train_transform=TwoViews() if vicreg else None, dataset_class=RandomImageDataset)
    dm.setup("fit")
    return configs, dm


def _model_kwargs(configs, **extra):
    kwargs = dict(sigma_alignment=configs["sigma_alignment"], lr=1e-3, **configs["vicreg"], **configs["smoothing"],
                  dataset_type=None, optimizer={"OPTIMIZER": {"TYPE": "Adam"}})
    kwargs.update(extra)
    return kwargs


@pytest.mark.parametrize("model_class", [PrototypicalNetworks, PATA])
@pytest.mark.parametrize("vicreg", [True, False])
def test_two_step_training(model_class, vicreg):
    configs, dm = _fewshot(vicreg)
    model = model_class(resnet32(), num_classes=5, **_model_kwargs(configs))
    before = {k: v.detach().clone() for k, v in model.named_parameters()}

    trainer = _trainer()
    trainer.fit(model, datamodule=dm)
    assert trainer.global_step == 2
    assert torch.isfinite(trainer.callback_metrics["train_loss"])
    changed = [k for k, v in model.named_parameters() if not torch.equal(before[k], v.detach())]
    assert any(k.startswith("encoder.") for k in changed)
    assert any(k.startswith("aligner.") for k in changed)
    if model_class is PATA:
        assert any(k.startswith("cross_attention.") for k in changed)

    preds = trainer.predict(model, dataloaders=torch.utils.data.DataLoader(dm.val_set, batch_size=8))
    assert sum(len(p) for p in preds) == len(dm.val_set)


def test_sup_pata_proto_head_and_label_mask():
    configs, dm = _fewshot(True)
    model = PrototypicalNetworks(resnet32(), num_classes=5, **_model_kwargs(configs, eval_head="proto", label_mask=True))
    trainer = _trainer()
    trainer.fit(model, datamodule=dm)
    assert torch.isfinite(trainer.callback_metrics["train_loss"])


def test_baseline_two_steps():
    configs = small_configs(vicreg_training=True, fewshot=False)
    dm = DataModule(configs, train_transform=TwoViews(), dataset_class=RandomImageDataset)
    model = TypicalModel(resnet32(), num_classes=5, lr=1e-3, vicreg_training=True, dataset_type=None)
    trainer = _trainer()
    trainer.fit(model, datamodule=dm)
    assert trainer.global_step == 2


class _Holder:
    """Minimal stand-in for `trainer.datamodule` used by make_mask."""

    def __init__(self, dm):
        self.datamodule = dm


def _attach(model, dm, cum_alpha):
    # swap in a per-instance subclass whose `trainer` property returns the stub
    holder = _Holder(dm)
    model.__class__ = type("Stub" + type(model).__name__, (type(model),), {"trainer": property(lambda self: holder)})
    model.cum_alpha = cum_alpha


def test_make_mask_variants():
    configs, dm = _fewshot(False)
    sp_labels = torch.tensor([0, 0, 1, 1, 2, 2])
    cls_ids = torch.tensor([4, 1, 3])  # episode label -> dataset label

    model = PrototypicalNetworks(resnet32(), num_classes=5, **_model_kwargs(configs))
    _attach(model, dm, cum_alpha=1.0)
    mask = model.make_mask(sp_labels, cls_ids)
    assert mask.shape == (5, 6 + 5)
    assert (mask == 1).all()  # live notebook version: nothing masked

    model.label_mask = True  # notebook's docstring variant; cum_alpha=1 -> no random drops
    mask = model.make_mask(sp_labels, cls_ids)
    cross = mask[:, :6]
    expected = torch.zeros(5, 6)
    for j, label in enumerate(cls_ids[sp_labels]):
        expected[label, j] = 1
    assert torch.equal(cross, expected)
    assert (mask[:, 6:] == 1).all()


def test_perceiver_gets_no_gradient_from_proto_loss():
    """Documents a property of the notebook code: forward copies the Perceiver output into
    `latent_sp_features.data`, so the prototype loss does not reach the Perceiver weights."""
    configs, dm = _fewshot(False)
    model = PrototypicalNetworks(resnet32(), num_classes=5, **_model_kwargs(configs, sigma_alignment=0))
    _attach(model, dm, cum_alpha=1.0)
    sp, sp_labels, q, q_labels, cls_ids = next(iter(dm.train_dataloader()))
    logits, _, _ = model(q, sp, sp_labels, cls_ids=cls_ids, align=True)
    torch.nn.functional.cross_entropy(logits, q_labels).backward()

    assert model.latent_sp_features.grad is not None
    assert model.perceiver_resampler.layers[0][0].to_q.weight.grad is None
    assert model.perceiver_resampler.latents.grad is None
