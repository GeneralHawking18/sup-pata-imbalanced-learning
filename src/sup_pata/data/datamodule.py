"""Lightning data modules (notebook cells 21 and 22).

Port notes (changes needed to run outside the Kaggle notebook):
- Both classes subclassed `L.LightningModule` in the notebook; they are
  `L.LightningDataModule` here.
- `DataModule.setup` used the notebook-global `dataset_class`; it now uses the
  constructor argument, like `FewShotDataModule` already did.
- Worker counts were hard-coded (2 / 12 / 4) with `persistent_workers=True`. They come
  from `configs['data']['datamodule']['num_workers']` (default: the notebook values) and
  `persistent_workers` is only set when there are workers.
- `img_size` was a notebook global; it is read from `configs['data']['img_size']`.
- `dataset_kwargs` lets a config pass extra constructor arguments to the dataset
  (for example `imbalance_ratio` or `label_path`).
- The validation split name is `configs['data']['val_split']`; the notebook always
  validated on 'test', which stays the default.
"""
from __future__ import annotations

from typing import Optional

import lightning as L
from torch.utils.data import DataLoader

from .sampler import TaskSampler
from .transforms import IMG_SIZE, plain_transform


def _loader_kwargs(num_workers):
    return {"num_workers": num_workers, "persistent_workers": num_workers > 0}


class DataModule(L.LightningDataModule):
    def __init__(self, configs,  train_transform = None, dataset_class = None, dataset_kwargs = None):
        super().__init__()
        self.configs = configs
        self.root = configs['data']['root']
        self.train_transform = train_transform
        self.dataset_class = dataset_class
        self.dataset_kwargs = dataset_kwargs or {}
        self.val_split = configs['data'].get('val_split', 'test')
        self.num_workers = configs['data']['datamodule'].get('num_workers', 2)
        img_size = configs['data'].get('img_size', IMG_SIZE)

        self.test_transform = plain_transform(img_size)

    def setup(self, stage: Optional[str] = None):
        dataset_class = self.dataset_class
        if (stage == 'fit' or stage is None) and getattr(self, "train_set", None) is None:
            self.train_set = dataset_class(root = self.root, data_type = "train", transform = self.train_transform, **self.dataset_kwargs)
            self.val_set = dataset_class(root = self.root, data_type = self.val_split, transform = self.test_transform, **self.dataset_kwargs)

        if stage == "test" or stage is None:
            self.test_set = dataset_class(root = self.root, data_type = 'test', transform = self.test_transform, **self.dataset_kwargs)

        if stage == 'predict' or stage is None:
            self.predict_set = dataset_class(root = self.root, data_type = 'test', transform = self.test_transform, **self.dataset_kwargs)

    def train_dataloader(self):
        return DataLoader(
            dataset  = self.train_set,
            batch_size = self.configs['data']['datamodule']['batch_size'],
            shuffle = True,
            **_loader_kwargs(self.num_workers),
        )

    def val_dataloader(self):
        return DataLoader(dataset = self.val_set, batch_size = self.configs['data']['datamodule']['batch_size'], **_loader_kwargs(self.num_workers))

    def test_dataloader(self):
        return DataLoader(dataset = self.test_set, batch_size = self.configs['data']['datamodule']['batch_size'], **_loader_kwargs(self.num_workers))

    def predict_dataloader(self):
        return DataLoader(dataset = self.predict_set, batch_size = self.configs['data']['datamodule']['batch_size'], **_loader_kwargs(self.num_workers))


class FewShotDataModule(L.LightningDataModule):
    def __init__(self, configs,  train_transform = None, dataset_class = None, dataset_kwargs = None):
        super().__init__()
        self.configs = configs
        self.root = configs['data']['root']

        self.train_transform = train_transform
        img_size = configs['data'].get('img_size', IMG_SIZE)

        self.test_transform = plain_transform(img_size)

        self.dataset_class = dataset_class
        self.dataset_kwargs = dataset_kwargs or {}
        self.val_split = configs['data'].get('val_split', 'test')
        self.train_workers = configs['data']['datamodule'].get('train_num_workers', 12)
        self.eval_workers = configs['data']['datamodule'].get('num_workers', 4)


        self.first_val_batch = None
    def setup(self, stage: Optional[str] = None):
        if stage == 'fit' or stage is None:
            # Port note: Lightning calls setup('fit') itself; build the sets only once so the
            # random long-tail subset (IMBALANCECIFAR10) is not re-drawn.
            if getattr(self, "train_set", None) is None:
                self.train_set = self.dataset_class(root = self.root, data_type = 'train', transform = self.train_transform, **self.dataset_kwargs)
                # notebook: self.train_set.get_labels = lambda: self.train_set.label  (now a dataset method)
                self.train_sampler = TaskSampler(
                    dataset = self.train_set,
                    n_way = self.configs['fewshot']['N_WAY'],
                    n_shot = self.configs["fewshot"]['N_SHOT'],
                    n_query = self.configs["fewshot"]["N_QUERY"],
                    n_tasks = self.configs["fewshot"]["N_TRAINING_EPISODES"],
                    vicreg_training = self.configs['vicreg']['vicreg_training'],
                )

                self.val_set = self.dataset_class(root = self.root, data_type = self.val_split, transform = self.test_transform, **self.dataset_kwargs)

            # self.get_first_val_batch()

        if stage == "test" or stage is None:
            self.test_set = self.dataset_class(root = self.root, data_type = 'test', transform = self.test_transform, **self.dataset_kwargs)

        if stage == 'predict' or stage is None:
            self.predict_set = self.dataset_class(root = self.root, data_type = 'test', transform = self.test_transform, **self.dataset_kwargs)


    def train_dataloader(self):
        return DataLoader(
            dataset = self.train_set,
            batch_sampler = self.train_sampler,
            collate_fn = self.train_sampler.episodic_collate_fn,
            **_loader_kwargs(self.train_workers),

        )

    def val_dataloader(self):
        return DataLoader(dataset = self.val_set, batch_size = self.configs['data']['datamodule']['batch_size'] , **_loader_kwargs(self.eval_workers))

    def test_dataloader(self):
        return DataLoader(dataset = self.test_set, batch_size = self.configs['data']['datamodule']['batch_size'] , **_loader_kwargs(self.eval_workers))

    def predict_dataloader(self):
        return DataLoader(dataset = self.predict_set, batch_size = self.configs['data']['datamodule']['batch_size'], **_loader_kwargs(self.eval_workers))

    def get_first_val_batch(self):
        if self.first_val_batch is None:
            self.first_val_batch = next(iter(self.val_dataloader()))

            if self.configs['vicreg']['vicreg_training']:
                sp_imgs, sp_labels, query_imgs, query_labels, cls_ids = self.first_val_batch
                self.first_val_batch = sp_imgs[0], sp_labels, query_imgs[0], query_labels, cls_ids
