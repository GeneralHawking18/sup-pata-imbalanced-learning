"""Long-tailed CIFAR datasets (notebook cells 12 and 14).

IMBALANCECIFAR10/100 build the usual exponential long-tail subset of the CIFAR train
split (Cao et al., LDAM-DRW). With imbalance_ratio=0.01 CIFAR-10 keeps
[5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50] images per class. The test split
stays balanced.
"""
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image

from .base import ImbalancedDataset
from .transforms import IMG_SIZE


class IMBALANCECIFAR10(torchvision.datasets.CIFAR10):
    cls_num = 10

    def __init__(self, data_type = 'train', imbalance_ratio = 0.01, root='./data', imb_type='exp', transform = None, label_type = 'int', img_size = IMG_SIZE, download = True):
        train = True if data_type == "train" else False
        super().__init__(root, train, transform=None, target_transform=None, download=download)
        self.freq = None
        self.train = train
        if self.train:
            img_num_list = self.get_img_num_per_cls(self.cls_num, imb_type, imbalance_ratio)
            self.gen_imbalanced_data(img_num_list)
            if transform:
                self.transform = transform
            else:
                self.transform = transforms.Compose([
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                ])
        else:
            """self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])"""

            self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            # transforms.RandomCrop((288, 216)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

        self.label = self.targets

        print("{} Mode: Contain {} images".format(data_type, len(self.data)))

    def _get_class_dict(self):
        class_dict = dict()
        for i, anno in enumerate(self.get_annotations()):
            cat_id = anno["category_id"]
            if not cat_id in class_dict:
                class_dict[cat_id] = []
            class_dict[cat_id].append(i)
        return class_dict

    def get_img_num_per_cls(self, cls_num, imb_type, imb_factor):
        img_max = len(self.data) / cls_num
        img_num_per_cls = []
        if imb_type == 'exp':
            for cls_idx in range(cls_num):
                num = img_max * (imb_factor**(cls_idx / (cls_num - 1.0)))
                img_num_per_cls.append(int(num))
        elif imb_type == 'step':
            for cls_idx in range(cls_num // 2):
                img_num_per_cls.append(int(img_max))
            for cls_idx in range(cls_num // 2):
                img_num_per_cls.append(int(img_max * imb_factor))
        else:
            img_num_per_cls.extend([int(img_max)] * cls_num)
        return img_num_per_cls

    def gen_imbalanced_data(self, img_num_per_cls):
        new_data = []
        new_targets = []
        targets_np = np.array(self.targets, dtype=np.int64)
        classes = np.unique(targets_np)

        self.num_per_cls_dict = dict()
        for the_class, the_img_num in zip(classes, img_num_per_cls):
            self.num_per_cls_dict[the_class] = the_img_num
            idx = np.where(targets_np == the_class)[0]
            np.random.shuffle(idx)
            selec_idx = idx[:the_img_num]
            new_data.append(self.data[selec_idx, ...])
            new_targets.extend([the_class, ] * the_img_num)
        new_data = np.vstack(new_data)
        self.data = new_data
        self.targets = new_targets

    def __getitem__(self, index):
        img, label = self.data[index], self.label[index]

        # doing this so that it is consistent with all other datasets
        # to return a PIL Image
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            label = self.target_transform(label)
        label = torch.tensor(int(label))
        return img, label # , index

    def __len__(self):
        return len(self.label)

    def get_num_classes(self):
        return self.cls_num

    def get_annotations(self):
        annos = []
        for label in self.label:
            annos.append({'category_id': int(label)})
        return annos

    def get_cls_num_list(self):
        cls_num_list = []
        for i in range(self.cls_num):
            cls_num_list.append(self.num_per_cls_dict[i])
        return cls_num_list

    def cal_label_freq(self):
        if self.freq is None:
            # Port note: on the (balanced) test split num_per_cls_dict is never built,
            # so fall back to counting labels there.
            if hasattr(self, "num_per_cls_dict"):
                self.freq = self.get_cls_num_list()
            else:
                self.freq = np.bincount(np.asarray(self.label), minlength=self.cls_num).tolist()

        return self.freq

    # see ImbalancedDataset.get_labels
    def get_labels(self):
        return self.label

class IMBALANCECIFAR100(IMBALANCECIFAR10):
    cls_num = 100
    base_folder = 'cifar-100-python'
    url = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
    filename = "cifar-100-python.tar.gz"
    tgz_md5 = 'eb9058c3a382ffc7106e4002c42a8d85'
    train_list = [
        ['train', '16019d7e3df5f24257cddd939b257f8d'],
    ]

    test_list = [
        ['test', 'f0ef6b0ae62326f3e7ffdfab6717acfc'],
    ]
    meta = {
        'filename': 'meta',
        'key': 'fine_label_names',
        'md5': '7973b15100ade9c7d40fb424638fde48',
    }


class CIFAR10LTDataset(ImbalancedDataset):
    """CIFAR-10-LT (r=100) from the Hugging Face hub copy `tomas-gajarsky/cifar10-lt`.

    Needs the optional `datasets` package (`uv sync --extra hf`).
    """
    def __init__(self, root="./", label_path='./', data_type='train', label_type="int", transform=None):
        super().__init__(root, data_type, label_type, transform)

    def read_data(self):
        from datasets import load_dataset

        dataset = load_dataset(
            "tomas-gajarsky/cifar10-lt",
            revision="refs/convert/parquet",
            data_dir="r-100",
            #cache_dir = "./datasets"
        )[self.data_type]
        self.imgs, self.label = zip(*[(sample['img'], sample['label']) for sample in dataset])

    def __getitem__(self, idx):
        image, label = self.imgs[idx], self.label[idx]
        if self.transform:
            images = self.transform(image)
        else:
            images = image

        if self.label_type == "int":
            label = torch.tensor(int(label))
        else:
            label = torch.tensor([float(label)])

        return images, label
