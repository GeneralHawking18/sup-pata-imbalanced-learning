"""NAVER image-quality dataset loader, classification view (notebook cell 18).

The NAVER dataset belongs to NAVER Corporation and is not distributed here. This
loader rounds the mean opinion score (MOS, 0..4) to an integer class. The thesis
regression experiments (CLIP + LDS/FDS) are not part of this code base.

Expected layout under `root`:

    root/
      annotations/distributions_sets.csv   # columns: image_name, MOS, set (train/val/test)
      images/<image_name>
"""
import pandas as pd

from .base import ImbalancedDataset


class Naver2Dataset(ImbalancedDataset):
    def read_data(self):
        # read the annotation csv
        self.df = pd.read_csv(f"{self.root}/annotations/distributions_sets.csv")
        self.df = self.df[self.df['set'] == self.data_type]
        # round MOS to the nearest integer level
        self.df['MOS'] = self.df['MOS'].round()

        # full image paths and labels
        for _, row in self.df.iterrows():
            img_path = f"{self.root}/images/{row['image_name']}"
            self.img_dir.append(img_path)
            self.label.append(int(row['MOS']))
