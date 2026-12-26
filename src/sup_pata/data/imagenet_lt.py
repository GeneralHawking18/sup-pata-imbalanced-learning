"""ImageNet-LT loader (notebook cell 16).

`root` points at the ILSVRC2012 `CLS-LOC` image folder and `label_path` at the folder
holding the ImageNet-LT split files `ImageNet_LT_{train,val,test}.txt` (Liu et al., 2019).
"""
import os
from collections import Counter

from .base import ImbalancedDataset


class ImageNetLTDataset(ImbalancedDataset):
    def __init__(self, root="./", label_path='./data/imagenet_lt', data_type='train', label_type="int", transform=None):
        self.label_path = label_path
        super().__init__(root, data_type, label_type, transform)


    def read_data(self):
        label_file_path =  f"{self.label_path}/ImageNet_LT_{self.data_type}.txt"

        with open(label_file_path, 'r') as file:
            lines = file.readlines()
            for line in lines:
                img_path, label = line.strip().split(' ')

                if self.data_type == "test":
                    elements = img_path.split("/")
                    img_path = "/".join(elements[:1] + elements[2:])
                self.img_dir.append(os.path.join(self.root, img_path))
                self.label.append(int(label))  # Convert label to integer if needed

    def cal_label_freq(self):
        if self.freq is None:
            label_counter = Counter(self.label)
            # Sort the label_counter by key (label)
            sorted_label_counter = dict(sorted(label_counter.items()))
            # Extract the frequencies based on the sorted keys
            self.freq = [count for _, count in sorted_label_counter.items()]
        return self.freq
