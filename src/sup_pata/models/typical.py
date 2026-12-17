"""Baseline: encoder + MLP classifier trained with plain mini-batches (notebook cell 32).

This is the "Baseline" row of the thesis ablation (ResNet-18 + MLP on Motorbike). With
`vicreg_training=True` it adds the VICReg term on two views of each image.

Port notes:
- `test_step` referenced an undefined `yhat` and regression losses; it now mirrors
  `validation_step`.
- `dataset_type` is passed to `evaluate` (None skips head/mid/tail accuracies).
"""
import lightning as L
import torch
from torch import nn

from ..losses import VICregLoss
from ..metrics import evaluate
from .layers import MLP


class TypicalModel(L.LightningModule):
    def __init__(
        self,
        encoder, num_classes, vicreg_training = False,
        lambda_supervised = 0.5, lr = 0.1,
        label_smoothing = 0.1, dataset_type = 'CIFAR-10 LT',
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder"])
        self.dataset_type = dataset_type
        self.lr = lr
        self.lambda_supervised = lambda_supervised
        self.vicreg_training = vicreg_training
        self.label_smoothing = label_smoothing

        self.encoder = encoder
        self.classifier = MLP(
            input_dim = self.encoder.feature_dim,
            hidden_dim = self.encoder.feature_dim // 2,
            output_dim = num_classes
        )

        self.configure_criterion()
        self.validation_step_outputs, self.validation_step_labels = [], []


    def forward(self, x, infer = True):
        features = self.encoder(x)
        if not infer: return features
        logits = self.classifier(features)
        return features, logits


    def configure_criterion(self):
        self.criterion = nn.CrossEntropyLoss(label_smoothing = self.label_smoothing)
        self.val_criterion = nn.CrossEntropyLoss()
        if self.vicreg_training: self.vicreg_loss = VICregLoss()

    def configure_optimizers(self):
        return torch.optim.Adam(params = self.parameters(), lr = self.lr)

    def training_step(self, batch, batch_idx):
        images, targets = batch
        if self.vicreg_training:
            images = images.transpose(1, 0)
            images, images_dash = images
            features_dash = self(images_dash, infer = False)

        features, logits = self(images)


        classification_loss = self.criterion(logits, targets)

        # Calculate losses
        if self.vicreg_training:
            vicreg_loss = self.vicreg_loss(features, features_dash)
            train_loss = vicreg_loss + self.lambda_supervised * classification_loss

        else:
            train_loss = classification_loss

        self.log("train_loss", train_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist = True)
        return train_loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        _, logits = self(x)
        val_loss = self.val_criterion(logits, y)

        self.log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.validation_step_outputs.extend(logits.argmax(dim = 1).detach().cpu().numpy())
        self.validation_step_labels.extend(y.detach().cpu().numpy())
        # self.log("val_loss", val_loss)
        return val_loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        _, logits = self(x, infer = True)
        test_loss = self.val_criterion(logits, y)
        self.log("test_loss", test_loss, on_step=False, on_epoch=True, prog_bar=True)
        return test_loss

    def predict_step(self, batch, batch_idx):
        x, _ = batch
        _, logits = self(x, infer = True)
        preds = logits.argmax(dim=1).detach().cpu().numpy().tolist()
        return preds



    def on_validation_epoch_end(self):
        y_pred, y_true = self.validation_step_outputs, self.validation_step_labels
        metrics_dict = evaluate(y_pred, y_true, dataset_type=self.dataset_type)

        self.log_dict(metrics_dict, on_step=False, on_epoch=True, prog_bar=False)
        self.validation_step_outputs.clear()
        self.validation_step_labels.clear()
