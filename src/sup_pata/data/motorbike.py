"""Motorbike classification dataset loader (notebook cell 9).

The dataset itself is not distributed with this repository (it was collected by
another BKAI team). Expected layout under `root`:

    root/
      train/1/*.jpg  train/2/*.jpg  ...  train/5/*.jpg
      val/1/*.jpg    ...
      test/1/*.jpg   ...

Folder names are the 1-based class ids; they are mapped to labels 0..4.
"""
import os

from .base import ImbalancedDataset


class MotorDataset(ImbalancedDataset):
    def read_data(self):
        self.data_path = os.path.join(self.root, self.data_type)
        # class sub-folders of data_type
        labels = os.listdir(self.data_path)  # ['1', '2', '3', '4', '5']
        # labels.remove("4")
        # labels.remove("5")
        for label in labels:
            label_path = os.path.join(self.data_path, label)
            if os.path.isdir(label_path):  # only folders
                for img_name in os.listdir(label_path):
                    if img_name.endswith('.jpg'):  # only image files
                        img_dir = os.path.join(label_path, img_name)
                        self.img_dir.append(img_dir)
                        self.label.append(int(label) - 1)
