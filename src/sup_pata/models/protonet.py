"""Sup-PATA: Supervised ProtoNet with Perceiver ATtention & Aligner (notebook cell 37).

`PrototypicalNetworks` is the model class from the notebook. It keeps one learned
prototype per class (`latent_sp_features`). In each training episode the support
features of the episode are resampled into those class prototypes by a Perceiver
resampler; query features are classified by negative Euclidean distance to the
prototypes of the episode's classes. On top of that the training loss adds
VICReg on two views (SSL), a linear aligner trained with cross-entropy on the global
class ids, and label smoothing:

    loss = lambda_supervised * CE_ls(proto logits) + phi * VICReg + sigma_alignment * CE(aligner)

Port notes (changes needed to run outside the Kaggle notebook; the algorithm is as in
the notebook):
- `'cuda'` hard-coded in `make_align_criterion`, `on_train_epoch_start` and the gradient
  clipping helper is replaced by the module's device.
- `configure_optimizers` used the notebook-global `model.parameters()` and a hard-coded
  SGD + warm-up config. It uses `self.parameters()`; the optimizer config is a
  constructor argument whose default is the notebook dict. `optimizer={"OPTIMIZER":
  {"TYPE": "Adam"}}` gives the commented-out Adam(lr=self.lr) line that the thesis
  table describes.
- The constructor stored `val_dataloader` on `self.val_dataloader`, which shadows the
  Lightning hook of the same name. The argument is still accepted but no longer stored.
- `test_step` / `predict_step` called `.argmax` on the tuple returned by `forward`;
  they now use the same logits as `validation_step`.
- `eval_head` selects the logits used at evaluation. The notebook's active line is the
  aligner ("aligner", default); the two commented alternatives are exposed as "proto"
  (distance to the learned class prototypes) and "mix".
- `label_mask=True` switches `make_mask` to the support-label masking variant that the
  notebook kept in a docstring (the live version returns an all-ones mask).
- `dataset_type` is passed to `evaluate` (None skips head/mid/tail accuracies).
- `vicreg_loss_kwargs` forwards the config's VICReg weights (defaults are the same).

Things in this code that are worth knowing (kept as in the notebook):
- `forward` copies the Perceiver output into `self.latent_sp_features.data`, so the
  classification loss reaches the latent parameter but not the Perceiver weights
  (see tests/test_models.py::test_perceiver_gets_no_gradient_from_proto_loss).
- `on_after_backward` is a no-op, so adaptive gradient clipping is defined but not
  applied, and `cum_alpha` is only used by the `label_mask=True` variant.
- `make_align_criterion` computes inverse-frequency class weights but returns a plain
  (unweighted) `nn.CrossEntropyLoss()`.
"""
import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..losses import VICregLoss
from ..metrics import evaluate
from ..scheduler import WarmupMultiStepLR
from .attention import PerceiverResampler

DEFAULT_OPTIMIZER = {
    'OPTIMIZER': {
        'TYPE': 'SGD',
        'BASE_LR': 0.1,
        'MOMENTUM': 0.9,
        'WEIGHT_DECAY': 2e-4
        },
    'LR_SCHEDULER': {
        'TYPE': 'warmup',
        'LR_STEP': [8, 10],
        'LR_FACTOR': 0.01,
        'WARM_EPOCH': 5
    },
}


# In the notebook this first definition was immediately shadowed by the second one below.
def adaptive_gradient_clipping_latents(latents, clip_factors):
    with torch.no_grad():
        grad_norms = torch.norm(latents.grad, dim=1).to(latents.device)  # L2 norm of each embedding's gradient
        scaling_factors = clip_factors / grad_norms
        scaling_factors = torch.clamp(scaling_factors, max=1.0).to(latents.device)  # never scale up
        latents.grad.mul_(scaling_factors.unsqueeze(1))  # scale each embedding
"""def adaptive_gradient_clipping(clip_factors):
    def hook(grad):
        # L2 norm of each embedding's gradient
        grad_norms = torch.norm(grad, dim=1)
        scaling_factors = clip_factors / grad_norms
        scaling_factors = torch.clamp(scaling_factors, max=1.0)
        return grad * scaling_factors.unsqueeze(1)  # scale each embedding
    return hook"""

def adaptive_gradient_clipping(fc_layer, clip_factors):
    """
    Per-class gradient clipping of a linear layer's weight rows.

    fc_layer: the linear layer (nn.Linear)
    clip_factors: tensor with one clipping threshold per class
    """
    with torch.no_grad():
        # loop over the class rows of the fc layer
        for i in range(fc_layer.weight.size(0)):  # fc_layer.weight.size(0) is the number of classes
            grad_norm = torch.norm(fc_layer.weight.grad[i])  # L2 norm of the gradient for class i
            if grad_norm > clip_factors[i]:
                # clip if above the threshold
                fc_layer.weight.grad[i] *= clip_factors[i] / grad_norm


class PrototypicalNetworks(L.LightningModule):
    def __init__(self, encoder,
                 val_dataloader = None, num_classes = 10,
                 vicreg_training=False, phi = 0.1,
                 lambda_supervised = 2, sigma_alignment = 1.1, lr = 0.1,
                 label_smoothing = 0.1,
                 optimizer = None, eval_head = "aligner", label_mask = False,
                 dataset_type = 'CIFAR-10 LT', vicreg_loss_kwargs = None,
        ): # , args=None):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder", "val_dataloader"])
        self.lr = lr
        self.encoder = encoder
        # self.val_dataloader = val_dataloader  # port: shadowed the Lightning hook; unused
        self.lambda_supervised = lambda_supervised
        self.optimizer_configs = optimizer if optimizer is not None else DEFAULT_OPTIMIZER
        self.eval_head = eval_head
        self.label_mask = label_mask
        self.dataset_type = dataset_type
        self.vicreg_loss_kwargs = vicreg_loss_kwargs or {}


        self.phi = phi
        self.vicreg_training = vicreg_training
        self.label_smoothing = label_smoothing

        self.perceiver_resampler = PerceiverResampler(dim = self.encoder.feature_dim, depth = 1,
                                                      num_latents = num_classes)
                                                      # num_latents = len(self.trainer.datamodule.train_set.freq))
        # self.self_att = SelfAttentionLayer(dim = self.encoder.feature_dim)
        self.latent_sp_features = nn.Parameter(torch.randn(num_classes, self.encoder.feature_dim))

        # self.proto_proj = nn.Linear(self.encoder.feature_dim, self.encoder.feature_dim)
        # self.sp_proj = nn.Linear(self.encoder.feature_dim, self.encoder.feature_dim)
        # self.query_proj = nn.Linear(self.encoder.feature_dim, self.encoder.feature_dim)


        self.sigma_alignment = sigma_alignment
        if self.sigma_alignment != 0:
            self.aligner = nn.Linear(self.encoder.feature_dim, num_classes)


        # self.args = args
        self.configure_criterion()
        self.validation_step_outputs, self.validation_step_labels = [], []


    def forward_vicreg(self, sp_imgs_dash=None, query_imgs_dash=None):
        z_query_dash = self.encoder(query_imgs_dash)
        z_sp_dash = self.encoder(sp_imgs_dash)
        return z_query_dash, z_sp_dash

    def make_mask(self, sp_labels, cls_ids):
        if self.label_mask:
            return self.make_label_mask(sp_labels, cls_ids)
        num_classes = self.latent_sp_features.shape[0]
        freq = self.trainer.datamodule.train_set.cal_label_freq()
        base_prob = 1 - self.cum_alpha

        true_sp_labels = cls_ids[sp_labels]
        cross_mask = torch.ones(num_classes, sp_labels.shape[0]).to(device = sp_labels.device)
        # cross_mask.scatter_(0, true_sp_labels.unsqueeze(0), 1.0)

        """# random masking of the cross mask
        random_vals_cross = torch.rand_like(cross_mask)
        class_probs = masking_prob[true_sp_labels].unsqueeze(0)
        cross_mask[random_vals_cross < class_probs] = 0
        """
        self_mask = torch.ones(num_classes, num_classes).to(device = sp_labels.device)

        mask = torch.cat([cross_mask, self_mask], dim = 1).to(device = sp_labels.device)
        return mask

    # Port: this variant was kept in a docstring in the notebook. Enabled by label_mask=True.
    # Row k of the cross part is 1 only at support samples whose true class is k (the
    # "support label masking" of the thesis figure), then entries are dropped at random
    # with a probability that grows with class frequency and with training progress
    # (base_prob = 1 - cum_alpha). The last num_classes columns let each latent attend
    # to the other latents. Note: a row can end up all zero late in training, which
    # makes that row's softmax NaN.
    def make_label_mask(self, sp_labels, cls_ids):
        num_classes = self.latent_sp_features.shape[0]
        freq = self.trainer.datamodule.train_set.cal_label_freq()
        base_prob = 1 - self.cum_alpha

        # true (dataset) labels of the support samples
        true_sp_labels = cls_ids[sp_labels].to(sp_labels.device)

        # cross mask of shape (num_classes, n_support): 1 where the sample belongs to the class
        cross_mask = torch.zeros(num_classes, sp_labels.shape[0]).to(device = sp_labels.device)
        cross_mask.scatter_(0, true_sp_labels.unsqueeze(0), 1.0)

        # masking probability per class
        masking_prob = torch.tensor([base_prob * val / freq[0] for val in freq]).to(device = sp_labels.device)

        # random masking of the cross mask
        random_vals_cross = torch.rand_like(cross_mask)
        class_probs = masking_prob[true_sp_labels].unsqueeze(0)
        cross_mask[random_vals_cross < class_probs] = 0

        # self mask of shape (num_classes, num_classes)
        self_mask = torch.ones(num_classes, num_classes).to(device = sp_labels.device)
        # random masking of the self mask
        random_vals_self = torch.rand_like(self_mask)

        self_mask[random_vals_self < masking_prob.unsqueeze(0)] = 0

        # concatenate cross and self masks
        mask = torch.cat([cross_mask, self_mask], dim=1).to(device = sp_labels.device)
        return mask


    def forward(self, query_imgs, sp_imgs = None, sp_labels = None, sp_imgs_dash=None, query_imgs_dash=None, cls_ids = None, align=False):
        z_query = self.encoder(query_imgs)

        if sp_imgs is not None and sp_labels is not None:
            z_sp = self.encoder(sp_imgs)
            # z_sp = self.sp_proj(z_sp) # (50, d)

            mask = self.make_mask(sp_labels, cls_ids)
            latent_sp_features = self.perceiver_resampler(x = z_sp, mask = mask) # (5, d)
            # latent_sp_features.register_hook(adaptive_gradient_clipping(self.clip_factors))
            self.latent_sp_features.data = latent_sp_features.clone()

            z_proto = self.latent_sp_features[cls_ids]
        else:
            z_proto = self.latent_sp_features

        # z_query = self.query_proj(z_query)
        # z_proto = self.proto_proj(z_proto)

        scores = torch.cdist(z_query, z_proto)
        logits = -scores

        if query_imgs_dash is not None and sp_imgs_dash is not None:
            z_query_dash, z_sp_dash = self.forward_vicreg(sp_imgs_dash, query_imgs_dash)
            return logits, z_query, z_query_dash, z_sp, z_sp_dash
        else:
            if align:
                return logits, z_query, z_sp
            else:
                return logits, z_query

    def make_align_criterion(self, T = 1.1):
        freq = self.trainer.datamodule.train_set.cal_label_freq()
        total = sum(freq)
        weight = torch.tensor([total/val for val in freq])
        norm_weight = torch.tensor([val / sum(weight) for val in weight]).to(device = self.device)
        norm_weight /= T
        #norm_weight = norm_weight.softmax(dim = -1).cuda()
        # return nn.CrossEntropyLoss()
        return nn.CrossEntropyLoss()# weight = norm_weight)



    def configure_criterion(self):
        self.criterion = nn.CrossEntropyLoss(label_smoothing = self.label_smoothing)
        self.val_criterion = nn.CrossEntropyLoss()

        if self.vicreg_training:
            self.vicreg_loss = VICregLoss(**self.vicreg_loss_kwargs)

    def configure_optimizers(self):
        configs = self.optimizer_configs
        if configs['OPTIMIZER']['TYPE'].lower() == 'adam':
            return torch.optim.Adam(params=self.parameters(), lr=self.lr)
        optimizer = torch.optim.SGD(
            self.parameters(),
            lr=configs['OPTIMIZER']['BASE_LR'],
            momentum=configs['OPTIMIZER']['MOMENTUM'],
            weight_decay=configs['OPTIMIZER']['WEIGHT_DECAY']
        )

        # Learning rate scheduler
        scheduler = WarmupMultiStepLR(
            optimizer,
            warmup_epochs=configs['LR_SCHEDULER']['WARM_EPOCH'],
            milestones=configs['LR_SCHEDULER']['LR_STEP'],
            gamma=configs['LR_SCHEDULER']['LR_FACTOR']
        )

        return [optimizer], [{"scheduler": scheduler, "interval": "epoch"}] #
        # return torch.optim.Adam(params=self.parameters(), lr=self.lr)

    """@property
    def num_training_steps(self) -> int:
        if self.trainer.max_steps != -1:
            return self.trainer.max_steps

        limit_batches = self.trainer.limit_train_batches
        batches = len(self.trainer.datamodule.train_dataloader())

        batches = min(batches, limit_batches) if isinstance(limit_batches, int) else int(limit_batches * batches)

        num_devices = max(1, self.trainer.num_gpus, self.trainer.num_processes)
        print(num_devices)

        if self.trainer.tpu_cores:
            num_devices = max(num_devices, self.trainer.tpu_cores)


        effective_accum = self.trainer.accumulate_grad_batches * num_devices
        return (batches // effective_accum) * self.trainer.max_epochs"""

    """def training_step(self, batch, batch_idx):
        self.cum_alpha = 1 - ((self.global_step + 1)/ self.trainer.num_training_batches * self.trainer.max_epochs) ** 2
        sp_imgs, sp_labels, query_imgs, query_labels, cls_ids = batch
        if self.vicreg_training:
            query_imgs, query_imgs_dash = query_imgs
            sp_imgs, sp_imgs_dash = sp_imgs
            logits, features_query, features_query_dash, features_sp, features_sp_dash = self(
                query_imgs, sp_imgs, sp_labels, sp_imgs_dash, query_imgs_dash, cls_ids = cls_ids,
            )
        else:
            logits, features_query, features_sp = self(query_imgs, sp_imgs, sp_labels, cls_ids = cls_ids, align = True)

        classification_loss = self.criterion(logits, query_labels)

        if self.vicreg_training: # and features_query is not None:
            sp_vicreg_loss = self.vicreg_loss(features_sp, features_sp_dash)
            query_vicreg_loss = self.vicreg_loss(features_query, features_query_dash)
            vicreg_loss = (sp_vicreg_loss + query_vicreg_loss) / 2
            train_loss = self.phi * vicreg_loss + self.lambda_supervised * classification_loss # + 0.1 * align_loss
        else:
            train_loss = classification_loss # + 0.1 * align_loss

        if self.sigma_alignment != 0:
            true_sp_labels = cls_ids[sp_labels]
            true_query_labels = cls_ids[query_labels]
            align_query_logits = self.aligner(features_query)
            align_sp_logits = self.aligner(features_sp)
            align_loss = self.align_criterion(align_query_logits, true_query_labels) + self.align_criterion(align_sp_logits, true_sp_labels)
            train_loss += align_loss * self.cum_alpha #self.sigma_alignment

        self.log("train_loss", train_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)

        return train_loss"""

    def training_step(self, batch, batch_idx):
        # self.cum_alpha = 1 - (self.global_step/ (self.trainer.num_training_batches * self.trainer.max_epochs)) ** 2
        sp_imgs, sp_labels, query_imgs, query_labels, cls_ids = batch
        if self.vicreg_training:
            query_imgs, query_imgs_dash = query_imgs
            sp_imgs, sp_imgs_dash = sp_imgs
            logits, features_query, features_query_dash, features_sp, features_sp_dash = self(
                query_imgs, sp_imgs, sp_labels, sp_imgs_dash, query_imgs_dash, cls_ids = cls_ids,
            )
        else:
            logits, features_query, features_sp = self(query_imgs, sp_imgs, sp_labels, cls_ids = cls_ids, align = True)

        cls_loss = self.criterion(logits, query_labels)
        train_loss = cls_loss * self.lambda_supervised # self.cum_alpha

        if self.vicreg_training: # and features_query is not None:
            sp_vicreg_loss = self.vicreg_loss(features_sp, features_sp_dash)
            query_vicreg_loss = self.vicreg_loss(features_query, features_query_dash)
            vicreg_loss = (sp_vicreg_loss + query_vicreg_loss) / 2
            train_loss += self.phi * vicreg_loss
            # train_loss = self.phi * vicreg_loss + self.lambda_supervised * classification_loss # + 0.1 * align_los



        if self.sigma_alignment != 0:
            true_sp_labels = cls_ids[sp_labels]
            true_query_labels = cls_ids[query_labels]
            align_query_logits = self.aligner(features_query)
            # print(align_query_logits.shape)
            align_sp_logits = self.aligner(features_sp)
            # print(align_sp_logits.shape)
            align_loss = self.align_criterion(align_query_logits, true_query_labels) + self.align_criterion(align_sp_logits, true_sp_labels)
            # align_loss = self.align_criterion(align_sp_logits, true_sp_labels)
            train_loss +=  align_loss * self.sigma_alignment # * (1 - self.cum_alpha) # self.cum_alpha #


        self.log("train_loss", train_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return train_loss


    def on_after_backward(self):
        # adaptive_gradient_clipping(self.latent_sp_features, self.clip_factors)
        # adaptive_gradient_clipping(self.aligner, self.clip_factors)
        pass


    """def validation_step(self, batch, batch_idx):
        sp_imgs, sp_labels, query_imgs, query_labels, cls_ids = batch


        if self.vicreg_training:
            query_imgs, query_imgs_dash = query_imgs
            sp_imgs, sp_imgs_dash = sp_imgs

        logits = self(query_imgs, align = False)
        classification_loss = self.criterion(logits, query_labels)
        val_loss = classification_loss

        self.log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.validation_step_outputs.extend(logits.argmax(dim=1).detach().cpu().numpy())
        self.validation_step_labels.extend(query_labels.detach().cpu().numpy())
        return val_loss"""


    def eval_logits(self, query_imgs):
        logits, features_query = self(query_imgs)
        query_logits = self.aligner(features_query)

        if self.eval_head == "mix":
            final_logits = 0.5 * F.softmax(logits, dim = -1) + 0.5 * F.softmax(query_logits, dim = -1)
        elif self.eval_head == "proto":
            final_logits = logits
        else:
            final_logits = query_logits
        return final_logits

    def validation_step(self, batch, batch_idx):
        query_imgs, query_labels = batch
        final_logits = self.eval_logits(query_imgs)

        val_loss = self.val_criterion(final_logits, query_labels)

        self.validation_step_outputs.extend(final_logits.argmax(dim=1).detach().cpu().numpy())
        self.validation_step_labels.extend(query_labels.detach().cpu().numpy())
        self.log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True)
        return val_loss

    def test_step(self, batch, batch_idx):
        query_imgs, query_labels = batch
        # sp_imgs, sp_labels, _, _, cls_ids = self.trainer.datamodule.first_val_batch
        logits = self.eval_logits(query_imgs)
        test_loss = self.val_criterion(logits, query_labels)
        self.log("test_loss", test_loss, on_step=False, on_epoch=True, prog_bar=True)
        return test_loss

    def predict_step(self, batch, batch_idx):
        query_imgs, query_labels = batch
        # sp_imgs, sp_labels, _, _, cls_ids = self.trainer.datamodule.first_val_batch
        logits = self.eval_logits(query_imgs)
        preds = logits.argmax(dim=1).detach().cpu().numpy().tolist()
        return preds


    def on_train_epoch_start(self):
        def cum_alpha(epoch, max_epochs):
            # shifted sigmoid
            x = (epoch / max_epochs) * 12 - 6  # maps training progress to [-6, 6]
            return float(1 / (1 + np.exp(-x)))


        self.cum_alpha = 1- cum_alpha(self.current_epoch, self.trainer.max_epochs) #  1 - ((self.current_epoch + 1)/ self.trainer.max_epochs)
        self.clip_factors = torch.tensor([self.cum_alpha]*5 + [1 - self.cum_alpha]*5).to(self.device)

    def on_fit_start(self):
        if self.sigma_alignment != 0:
            self.align_criterion = self.make_align_criterion()

    def on_validation_epoch_end(self):
        y_pred, y_true = self.validation_step_outputs, self.validation_step_labels
        metrics_dict = evaluate(y_pred, y_true, dataset_type=self.dataset_type)


        self.log_dict(metrics_dict, on_step=False, on_epoch=True, prog_bar=False)
        self.validation_step_outputs.clear()
        self.validation_step_labels.clear()
