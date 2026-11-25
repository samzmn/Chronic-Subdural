from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.colors import ListedColormap


def visualize_label(
    ct_path,
    label_path,
    window_min=-50,
    window_max=100,
    opacity=0.55,
    figsize=(8, 8),
):
    """
    Visualize a single-channel integer segmentation label overlaid
    on an axial CT slice.

    Expected:
        CT    : (X, Y, Z)
        Label : (X, Y, Z)

    Label values should be integer class IDs:
        0 = background
        1 = class 1
        2 = class 2
        ...
    """
    global alpha
    alpha = opacity
    # ============================================================
    # Load NIfTI files
    # ============================================================
    print(f"\nVisualizing Case: {Path(ct_path).parent}")

    ct_nii = nib.load(ct_path)
    ct_nii = nib.as_closest_canonical(ct_nii)
    label_nii = nib.load(label_path)
    label_nii = nib.as_closest_canonical(label_nii)
    ct = ct_nii.get_fdata()
    label = label_nii.get_fdata()

    print("CT shape   :", ct.shape)
    print("Label shape:", label.shape)

    # ============================================================
    # Validate dimensions
    # ============================================================
    if ct.ndim != 3:
        raise ValueError(
            f"Expected CT to be 3D, got shape {ct.shape}"
        )

    if label.ndim != 3:
        raise ValueError(
            f"Expected label to be 3D, got shape {label.shape}"
        )

    if ct.shape != label.shape:
        raise ValueError(
            f"CT and label spatial dimensions do not match:\n"
            f"CT    : {ct.shape}\n"
            f"Label : {label.shape}"
        )

    # ============================================================
    # Convert label to integer
    # ============================================================
    label = np.rint(label).astype(np.int32)

    classes = np.unique(label)

    print("\nClasses present:", classes)
    # Number of classes
    n_classes = int(label.max()) + 1
    print("Number of possible classes:", n_classes)

    # ============================================================
    # Create colors
    #
    # Class 0 is transparent/background.
    # Classes 1...N get different colors.
    # ============================================================
    base_colors = [
        "yellow",
        "red",
        "deepskyblue",
        "cyan",
        "purple",
        "white",
        "green",
        "pink",
        
        "lime",
        "magenta",
        "orange",
        "purple",
        
    ]

    # Repeat colors if there are more than 10 classes
    colors = ["black"]

    for i in range(1, n_classes):
        colors.append(base_colors[(i - 1) % len(base_colors)])

    cmap = ListedColormap(colors)

    # ============================================================
    # CT window
    # ============================================================
    ct_display = np.clip(
        ct,
        window_min,
        window_max
    )

    n_slices = ct.shape[2]

    # ============================================================
    # Initial slice
    # ============================================================
    global slice_idx
    slice_idx = n_slices // 2

    # ============================================================
    # Figure
    # ============================================================
    fig, ax = plt.subplots(figsize=figsize)

    plt.subplots_adjust(
        bottom=0.18,
        right=0.82
    )

    # ============================================================
    # Legend axis
    # ============================================================
    legend_ax = fig.add_axes(
        [0.84, 0.20, 0.14, 0.60]
    )

    # ============================================================
    # Update function
    # ============================================================
    def update(idx):
        global slice_idx
        slice_idx = int(idx)

        ax.clear()
        legend_ax.clear()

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
        # Segmentation
        # --------------------------------------------------------
        label_slice = label[:, :, slice_idx].T

        # Mask background
        segmentation_mask = np.ma.masked_where(
            label_slice == 0,
            label_slice
        )

        ax.imshow(
            segmentation_mask,
            cmap=cmap,
            vmin=0,
            vmax=n_classes - 1,
            alpha=alpha,
            origin="lower",
            interpolation="none",
        )

        # --------------------------------------------------------
        # Determine classes on this slice
        # --------------------------------------------------------
        slice_classes = np.unique(label_slice)

        slice_classes = slice_classes[
            slice_classes != 0
        ]

        # --------------------------------------------------------
        # Title
        # --------------------------------------------------------
        ax.set_title(
            f"Axial slice {slice_idx + 1}/{n_slices}"
            f"\nClasses: "
            f"{slice_classes.tolist() if len(slice_classes) else 'None'}"
        )

        ax.axis("off")

        # --------------------------------------------------------
        # Legend
        # --------------------------------------------------------
        legend_ax.axis("off")

        if len(slice_classes) > 0:

            for row, class_id in enumerate(slice_classes):

                class_id = int(class_id)

                # Number of pixels
                pixel_count = np.sum(
                    label_slice == class_id
                )

                y = 1.0 - row * 0.12

                legend_ax.add_patch(
                    plt.Rectangle(
                        (0.0, y - 0.035),
                        0.18,
                        0.07,
                        color=colors[class_id],
                        alpha=1.0,
                    )
                )

                legend_ax.text(
                    0.23,
                    y,
                    f"Class {class_id}\n"
                    f"{pixel_count:,} px",
                    transform=legend_ax.transAxes,
                    va="center",
                    fontsize=9,
                )

        fig.canvas.draw_idle()

    # ============================================================
    # Initial display
    # ============================================================
    update(slice_idx)

    # ============================================================
    # Slice slider
    # ============================================================
    slider_ax = fig.add_axes(
        [0.15, 0.06, 0.60, 0.035]
    )

    slider = Slider(
        slider_ax,
        "Slice",
        0,
        n_slices - 1,
        valinit=slice_idx,
        valstep=1,
    )

    slider.on_changed(update)

    slider_alpha_ax = fig.add_axes(
        [0.15, 0.02, 0.60, 0.035]
    )

    slider_alpha = Slider(
        slider_alpha_ax,
        "Opacity",
        0,
        100,
        valinit=alpha * 100,
        valstep=1,
    )

    def update_alpha(a):
        global alpha
        alpha = a / 100
        update(slice_idx)

    slider_alpha.on_changed(update_alpha)
    
    plt.show()


def visualize_dataset(dataset_dir:str):
    dataset_path = Path(dataset_dir)

    for patient_id in dataset_path.iterdir():
        if patient_id.is_file():
            continue

        for case in patient_id.iterdir():
            brain_path = case / "brain.nii.gz"
            label_path = case / "label.nii.gz"

            visualize_label(brain_path, label_path, opacity=0.1)

if __name__ == "__main__":
    # visualize_label(
    #     "./dataset/test_labeling/3865559/post1/brain.nii.gz",
    #     "./dataset/test_labeling/3865559/post1/label.nii.gz",
    #     alpha=0.1,
    # )

    visualize_dataset("./dataset/nifti-3")
