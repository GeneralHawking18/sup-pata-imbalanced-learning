"""Base dataset for imbalanced image data (notebook cell 6)."""
from collections import Counter

import torch
from PIL import Image
from torch.utils.data import Dataset


class ImbalancedDataset(Dataset):
    def __init__(self, root= "./", data_type='train', label_type = "int", transform=None):
        super().__init__()
        self.root = root
        self.data_type = data_type
        self.label_type = label_type
        self.transform = transform

        self.img_dir = []
        self.label = []
        self.read_data()

        self.freq = None
        self.cal_label_freq()



    def read_data(self):
        pass


    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        img_dir, label = self.img_dir[idx], self.label[idx]
        image = Image.open(img_dir).convert("RGB")
        if self.transform:
            image = self.transform(image)

        if self.label_type == "int":
            label = torch.tensor(int(label))
        else:
            label = torch.tensor([float(label)])
        return image, label

    def cal_label_freq(self):
        if self.freq is None:
            label_counter = Counter(self.label)
            # print(label_counter.items())

            # Sort the label_counter by key (label)
            sorted_label_counter = dict(sorted(label_counter.items()))

            # Extract the frequencies based on the sorted keys
            self.freq = [count for _, count in sorted_label_counter.items()]

        return self.freq

    # Port note: the notebook attached this as `train_set.get_labels = lambda: ...` inside
    # FewShotDataModule.setup. A lambda attribute cannot be pickled by DataLoader workers
    # on macOS/Windows (spawn), so it is a method here.
    def get_labels(self):
        return self.label
