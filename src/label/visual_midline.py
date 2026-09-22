from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def visualize_midline_label(
    ct_path,
    label_path,
    channel_axis=-1,
    alpha=0.6,
    figsize=(8, 8),
):
    """
    Visualize a 2-channel binary midline NIfTI label overlaid on brain CT.

    Parameters
    ----------
    ct_path : str
        Path to brain.nii.gz

    label_path : str
        Path to midline_label.nii.gz

    channel_axis : int
        Axis containing the two label channels.
        Usually -1 if label shape is (X, Y, Z, 2).

    alpha : float
        Transparency of the label overlay.

    figsize : tuple
        Matplotlib figure size.
    """

    # ------------------------------------------------------------
    # Load
    # ------------------------------------------------------------
    ct_nii = nib.load(ct_path)
    label_nii = nib.load(label_path)

    ct = ct_nii.get_fdata()
    label = label_nii.get_fdata()

    print("CT shape:", ct.shape)
    print("Label shape:", label.shape)

    # ------------------------------------------------------------
    # Move channel axis to the last dimension
    # ------------------------------------------------------------
    if label.ndim != 4:
        raise ValueError(
            f"Expected a 4D label with two channels, got shape {label.shape}"
        )

    if channel_axis != -1:
        label = np.moveaxis(label, channel_axis, -1)

    if label.shape[-1] != 2:
        raise ValueError(
            f"Expected exactly 2 label channels, got {label.shape[-1]}"
        )

    # ------------------------------------------------------------
    # Check spatial dimensions
    # ------------------------------------------------------------
    if ct.shape != label.shape[:3]:
        raise ValueError(
            f"Spatial dimension mismatch:\n"
            f"CT:    {ct.shape}\n"
            f"Label: {label.shape[:3]}"
        )

    # Convert binary labels to bool
    label0 = label[..., 0] > 0.5
    label1 = label[..., 1] > 0.5

    n_slices = ct.shape[2]

    # ------------------------------------------------------------
    # Initial slice
    # ------------------------------------------------------------
    slice_idx = n_slices // 2

    # CT window
    # Adjust if your preprocessing uses a different window.
    window_min = -50
    window_max = 100

    ct_display = np.clip(
        ct,
        window_min,
        window_max
    )

    # ------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)
    plt.subplots_adjust(bottom=0.15)

    def update(slice_idx):
        slice_idx = int(slice_idx)

        ax.clear()

        # --------------------------------------------------------
        # CT
        # --------------------------------------------------------
        ax.imshow(
            ct_display[:, :, slice_idx].T,
            cmap="gray",
            origin="lower",
            vmin=window_min,
            vmax=window_max,
        )

        # --------------------------------------------------------
        # Channel 0
        # --------------------------------------------------------
        mask0 = label0[:, :, slice_idx].T

        if mask0.any():
            overlay0 = np.ma.masked_where(
                ~mask0,
                np.ones_like(mask0, dtype=float)
            )

            ax.imshow(
                overlay0,
                cmap="Reds",
                alpha=alpha,
                origin="lower",
                interpolation="none",
            )

        # --------------------------------------------------------
        # Channel 1
        # --------------------------------------------------------
        mask1 = label1[:, :, slice_idx].T

        if mask1.any():
            overlay1 = np.ma.masked_where(
                ~mask1,
                np.ones_like(mask1, dtype=float)
            )

            ax.imshow(
                overlay1,
                cmap="Blues",
                alpha=alpha,
                origin="lower",
                interpolation="none",
            )

        ax.set_title(
            f"Axial slice {slice_idx + 1}/{n_slices}"
            f"\nChannel 0: {mask0.sum()} px | "
            f"Channel 1: {mask1.sum()} px"
        )

        ax.axis("off")

        fig.canvas.draw_idle()

    # Initial display
    update(slice_idx)

    # ------------------------------------------------------------
    # Slider
    # ------------------------------------------------------------
    slider_ax = fig.add_axes([0.15, 0.05, 0.7, 0.03])

    slider = Slider(
        slider_ax,
        "Slice",
        0,
        n_slices - 1,
        valinit=slice_idx,
        valstep=1,
    )

    slider.on_changed(update)

    plt.show()


def visualize_dataset(dataset_dir:str):
    dataset_path = Path(dataset_dir)

    for patient_id in dataset_path.iterdir():
        if patient_id.is_file():
            continue

        for case in patient_id.iterdir():
            brain_path = case / "brain.nii.gz"
            label_path = case / "midline_label.nii.gz"

            print("\nVisualizing Case: ", brain_path.parent)
            visualize_midline_label(brain_path, label_path, alpha=1.0)


if __name__ == "__main__":
    visualize_midline_label(
        "./dataset/test_labeling/3850442 Non Op/pre/brain.nii.gz",
        "./dataset/test_labeling/3850442 Non Op/pre/midline_label.nii.gz",
        alpha=1.0,
    )

    visualize_dataset("./dataset/nifti-1")
