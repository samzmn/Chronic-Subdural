from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def segmentation_visualization(
    data,
    target,
    sample_index: int = 0,
    center_slice_idx: int = 2,
    from_pipeline=False,
):
    """
    Visualize 5-class segmentation prediction.

    Classes:
        0 = Background -> black
        1 = Brain      -> yellow
        2 = Hematoma   -> red
        3 = Ventricle  -> blue
        4 = Air        -> white
    """

    # CT image
    #
    # For 2.5D input:
    # data shape = [B, C, H, W]
    # center_slice_idx selects the central CT slice.
    if from_pipeline:
        image = data[center_slice_idx]
        target = np.argmax(target, axis=0)
    else:
        image = data[..., center_slice_idx]
    image = np.clip(image, -100, 150)

    gt = target

    # Fixed segmentation colormap
    #
    # IMPORTANT:
    # The order MUST correspond to the class IDs.
    segmentation_colors = [
        "black",     # 0 - Background
        "yellow",    # 1 - Brain
        "red",       # 2 - Hematoma
        "blue",      # 3 - Ventricle
        "white",     # 4 - Air
    ]

    segmentation_cmap = ListedColormap(
        segmentation_colors
    )

    # Visualization
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    print(image.shape)
    print(gt.shape)

    # CT
    axes[0].imshow(
        image,
        cmap="gray",
    )

    axes[0].set_title(
        "CT Slice"
    )

    # Ground Truth
    axes[1].imshow(
        gt,
        cmap=segmentation_cmap,
        vmin=0,
        vmax=4,
        interpolation="nearest",
    )

    axes[1].set_title(
        "Ground Truth"
    )

    # Remove axes
    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Segmentation"
    )

    fig.tight_layout()

    plt.show()

    plt.close(fig)


def load_nifti(path: str):
    nifti = nib.load(path)
    return nifti.get_fdata()

def main():
    dataset_dir = Path("./dataset/seg_dataset/valid")

    
    for sample in dataset_dir.iterdir():
        i = 0
        for item in sample.iterdir():
            if not "window" in item.name:
                continue
            i += 1
            img = load_nifti(item)
            label = load_nifti(item.parent / str(item.name).replace("window", "label"))
            mls_label = load_nifti(item.parent / str(item.name).replace("window", "midline_label"))
            print(img.shape)
            print(label.shape)

            segmentation_visualization(img, label, label)

            if i > 5:
                break

def test_pipeline():
    from data.pipeline import get_loader
    valid_loader = get_loader("./dataset/seg_dataset/valid", True, 5, model_type="segmentor",
                                  to_one_hot_y=True, roi_x=256, roi_y=256, batch_size=1, num_workers=1, with_label=True)

    for i, batch_data in enumerate(valid_loader):
        data, target, mls_target = batch_data["image"], batch_data["label"], batch_data["mls_label"]

        segmentation_visualization(data[0], target[0], from_pipeline=True)
    
if __name__ == "__main__":
    # main()
    test_pipeline()
