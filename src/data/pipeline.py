import os
from typing import List, Literal

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.v2 import Compose

import data.data_utils as transforms


def get_files(path: str, model_type: Literal["autoencoder", "segmentor"]):
    """
    Get all file paths in the given directory and its subdirectories.
    """
    file_paths = []
    for root, dirs, files in os.walk(path):
        for file in files:
            sample = dict()
            if file.startswith("window"):
                sample["image"] = os.path.join(root, file)
                sample["label"] = os.path.join(root, file.replace("window", "label"))
                if model_type == "segmentor":
                    sample["mls_label"] = os.path.join(root, file.replace("window", "midline_label"))

                file_paths.append(sample)

    return file_paths


class BrainDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = dict(self.samples[idx])

        if self.transform is not None:
            item = self.transform(item)

        return item


def get_loader(
        data_dir: str | List[str], test_mode: bool, n_classes: int, to_one_hot_y: bool, roi_x, roi_y, batch_size, num_workers,
        model_type: Literal["autoencoder", "segmentor"], with_label=True,
    ) -> DataLoader:

    if isinstance(data_dir, str):
        data_dir = [data_dir]
    samples_paths = []
    for dir in data_dir:
        samples_paths.extend(get_files(dir, model_type=model_type))

    if with_label:
        if model_type == "autoencoder":
            keys = ["image", "label"]
            resize_mode = "constant"
        else: # "segmentor"
            keys = ["image", "label", "mls_label"]
            resize_mode = "flex"
    else:
        keys = ["image"]
        resize_mode = "constant"

    if test_mode:
        transform = Compose(
            [
                transforms.LoadImaged(keys=keys, n_classes=n_classes, to_one_hot_y=to_one_hot_y),
                transforms.WindowClipd(keys="image", window_min=-50, window_max=150),
                transforms.SpatialSquareAutoPadd(keys=keys, safe_margin=0),
                transforms.SpatialResize(keys=keys, spatial_size=(roi_x, roi_y), mode=resize_mode),
                transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=False),
                transforms.ToTensord(keys=keys),
            ]
        )
    else:
        transform = Compose(
            [
                transforms.LoadImaged(keys=keys, n_classes=n_classes, to_one_hot_y=to_one_hot_y),
                transforms.WindowClipd(keys="image", window_min=-50, window_max=150),
                transforms.SpatialSquareAutoPadd(keys=keys, safe_margin=0),
                transforms.SpatialResize(keys=keys, spatial_size=(roi_x, roi_y), mode=resize_mode),
                transforms.SpatialPadd(keys=keys, margin=20),
                transforms.RandSpatialCropd(keys=keys, roi_size=(roi_x, roi_y), random_center=True, random_size=False),
                transforms.RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
                # transforms.RandFlipd(keys=keys, prob=1.0, spatial_axis=1),
                transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=False),
                transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.5, channel_wise=False),
                transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5, channel_wise=False),
                transforms.RandGaussianNoised(keys="image", mean=0.0, std=0.1, prob=0.5, channel_wise=False),
                transforms.ToTensord(keys=keys),
            ]
        )

    if test_mode:
        dataset = BrainDataset(samples_paths, transform=transform)
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, 
            num_workers=num_workers, pin_memory=False, prefetch_factor=1, persistent_workers=True
        )
    else:
        dataset = BrainDataset(samples_paths, transform=transform)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False,
            prefetch_factor=1,
            persistent_workers=True
        )

    return loader


def test():
    import matplotlib.pyplot as plt

    path = "./dataset/auto_dataset/valid"

    test_loader = get_loader(path, test_mode=True, n_classes=4, to_one_hot_y=False, roi_x=256, roi_y=256, batch_size=4, num_workers=1, with_label=True)

    for i, batch in enumerate(test_loader):
        print(f"Batch {i}:")
        print(f"batch len: {len(batch['image'])}")

        # Display the slices of the image and label
        # image: (5, W, H)
        # label: (W, H)
        for image, label in zip(batch["image"], batch["label"]):
            
            print(f"Image shape: {image.shape}")
            print(f"Label shape: {label.shape}")
            print(f"Image min: {image.min()}, max: {image.max()}")
            fig, axes = plt.subplots(
                2, 5,
                figsize=(20, 8)
            )

            # Plot the 5 CT slices
            for j in range(5):
                axes[0, j].imshow(image[j], cmap="gray")
                axes[0, j].set_title(f"Slice {j + 1}")
                axes[0, j].axis("off")

            # Hide all axes in the second row
            for j in range(5):
                axes[1, j].axis("off")

            # Put label under the middle slice (3rd column)
            axes[1, 2].imshow(label, cmap="gray")
            axes[1, 2].set_title("Label / Segmentation")
            axes[1, 2].axis("off")

            plt.tight_layout()
            plt.show()

        # Remove this if you want to visualize every batch
        if i == 0:
            break


if __name__ == "__main__":
    test()
