import os
from typing import List, Literal

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.v2 import Compose

import data.data_utils as transforms
from data.data_utils import load_nifti
from preprocess.crop import largest_component_crop_ct, largest_component_crop_ct_and_label
from preprocess.patch import extract_z_windows


def get_files(path: str, model_type: Literal["autoencoder", "segmentor"], only_preop=False):
    """
    Get all file paths in the given directory and its subdirectories.
    """
    file_paths = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if only_preop and root.find("post") != -1:
                continue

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
        model_type: Literal["autoencoder", "segmentor"], with_label=True, only_preop=False
    ) -> DataLoader:

    if isinstance(data_dir, str):
        data_dir = [data_dir]
    samples_paths = []
    for dir in data_dir:
        samples_paths.extend(get_files(dir, model_type=model_type, only_preop=only_preop))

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


def get_inference_loader(ct_path: str, roi_x, roi_y, batch_size: int = 8, num_workers: int = 0, with_label: bool = False, label_path: str = None, ml_label_path: str = None):

    # Load CT
    ct, affine, header = load_nifti(ct_path)
    if with_label:
        if label_path is None or ml_label_path is None:
            raise ValueError("Label path and MLS label path must be provided when with_label is True.")
        label, _, _ = load_nifti(label_path)
        ml, _, _ = load_nifti(ml_label_path)

    # Crop brain region
    if not with_label:
        cropped_ct, new_affine = largest_component_crop_ct(ct, affine, safe_margin=0)
    else:
        cropped_ct, cropped_labels, new_affine, crop_box = largest_component_crop_ct_and_label( # type: ignore
            ct,
            affine,
            (label, ml),
            hu_up_threshold=100,
            safe_margin=0
        )
        cropped_label, cropped_ml = cropped_labels

    # Extract 2.5D windows
    z_space = header.get_zooms()[2]
    if not with_label:
        windows, center_indices = extract_z_windows(
            cropped_ct, z_space, target_z_spacing=4.8, window_size=5
        )
    else:
        windows, labels, midline_labels, center_indices = extract_z_windows(
            cropped_ct, z_space, target_z_spacing=4.8, window_size=5,
            label=cropped_label, ml=cropped_ml
        )
    files = []
    for i in range(windows.shape[0]):
        sample = dict()
        sample["image"] = np.transpose(windows[i], (2, 0, 1))
        sample["id"] = center_indices[i]
        if with_label:
            sample["label"] = np.transpose(labels[i], (2, 0, 1))
            sample["mls_label"] = np.transpose(midline_labels[i], (2, 0, 1))
        files.append(sample)

    if not with_label:
        keys = ["image"]
    else:
        keys = ["image", "label", "mls_label"]

    inference_transform = Compose(
        [
            transforms.WindowClipd(keys="image", window_min=-50, window_max=150),
            transforms.SpatialSquarePadd(keys=keys, safe_margin=0,),
            transforms.SpatialResize(keys=keys, spatial_size=(roi_x, roi_y), mode="constant",),
            transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=False,),
            transforms.ToTensord(keys=keys),
        ]
    )

    # Dataset
    dataset = BrainDataset(
        files,
        transform=inference_transform,
    )

    # DataLoader
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
    )

    metadata = {
        "original_shape": ct.shape,
        "cropped_shape": cropped_ct.shape,
        "cropped_ct": cropped_ct,
        "original_affine": affine,
        "cropped_affine": new_affine,
        "center_indices": center_indices,
        "z_spacing": z_space,
    }

    return loader, metadata


def test():
    import matplotlib.pyplot as plt

    path = "./dataset/seg_dataset/valid"

    train_loader = get_loader(path, False, 5, model_type="segmentor",
                                  to_one_hot_y=True, roi_x=256, roi_y=256, batch_size=4, num_workers=1, with_label=True, only_preop=True)

    return

    for idx, batch_data in enumerate(train_loader):
        data, target, mls_target = batch_data["image"], batch_data["label"], batch_data["mls_label"]

        # Display the slices of the image and label
        # image: (5, W, H)
        # label: (W, H)
        for image, label, mls_label in zip(data, target, mls_target):
            
            print(f"Image shape: {image.shape}")
            print(f"Label shape: {label.shape}")
            print(f"MLS Label shape: {mls_label.shape}")
            print(f"Image min: {image.min()}, max: {image.max()}")
            print(f"Label unique values: {np.unique(label)}")
            print(f"MLS Label unique values: {np.unique(mls_label)}")

            fig, axes = plt.subplots(
                3, 5,
                figsize=(20, 8)
            )

            # Plot the 5 CT slices
            for j in range(5):
                axes[0, j].imshow(image[j], cmap="gray")
                axes[0, j].set_title(f"Slice {j + 1}")
                axes[0, j].axis("off")

                axes[1, j].imshow(label[j], cmap="gray")
                axes[1, j].set_title(["Background", "Brain", "Hem", "V", "Air"][j])
                axes[1, j].axis("off")

            axes[2, 1].imshow(mls_label[0], cmap="gray")
            axes[2, 2].imshow(mls_label[1], cmap="gray")

            # Hide all axes in the second row
            for j in range(5):
                axes[1, j].axis("off")
            
            plt.tight_layout()
            plt.show()

        # Remove this if you want to visualize every batch
        # if idx == 0:
        #     break


if __name__ == "__main__":
    test()
