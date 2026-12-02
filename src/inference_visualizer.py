from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons
from matplotlib.colors import ListedColormap

from postprocess.mls import calculate_midline_shift_two_lines
from data.data_utils import load_nifti

BASE_COLORS = [
    "black",  # 0 - transparent/background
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

def visualize_3d(
    ct: np.typing.NDArray,
    label: np.typing.NDArray,
    mid_line_label: np.typing.NDArray,
    affine: np.typing.NDArray,
    opacity: float=0.6,
    figsize=(8, 8),
    verbose=False,
    title="",
):
    global alpha_label
    global alpha_ml_label
    global alpha_mls
    alpha_label = opacity
    alpha_ml_label = opacity / 3
    alpha_mls = 1.

    if verbose:
        print("CT shape: ", ct.shape, " Label shape: ", label.shape, " midline label shape: ", mid_line_label.shape)

    # Validate dimensions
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
    if mid_line_label.shape[-1] != 2:
        raise ValueError(
            f"Expected exactly 2 label channels, got {label.shape[-1]}"
        )
    if ct.shape != mid_line_label.shape[:3]:
        raise ValueError(
            f"Spatial dimension mismatch:\n"
            f"CT:    {ct.shape}\n"
            f"Label: {label.shape[:3]}"
        )

    window_min=-50
    window_max=100
    ct_display = np.clip(
        ct,
        window_min,
        window_max
    )
    
    # Convert label to integer
    label = np.rint(label).astype(np.int32)
    
    # Convert binary labels to bool
    ml_label0 = mid_line_label[..., 0] > 0.5
    ml_label1 = mid_line_label[..., 1] > 0.5

    classes = np.unique(label)
    n_classes = int(label.max()) + 1
    if verbose:
        print("\nClasses present:", classes, "Number of possible classes:", n_classes)
    n_slices = ct.shape[2]
    global slice_idx
    slice_idx = n_slices // 2
    cmap = ListedColormap(BASE_COLORS[:n_classes])

    # Figure
    fig, ax = plt.subplots(figsize=figsize)
    plt.subplots_adjust(
        bottom=0.18,
        right=0.82
    )

    legend_ax = fig.add_axes(
        [0.84, 0.20, 0.14, 0.60]
    )
    
    ax.axis("off")
    legend_ax.axis("off")

    show_labels = [False, True, True, True, True, True] # Background, Brain, Hematom, Lateral-Ventricles, Air, midlines-shift
    def update(idx):
        global slice_idx
        slice_idx = int(idx)

        ax.clear()
        legend_ax.clear()

        # CT
        ax.imshow(
            ct_display[:, :, slice_idx].T,
            cmap="gray",
            origin="lower",
            vmin=window_min,
            vmax=window_max,
        )

        # Segmentation
        label_slice = label[:, :, slice_idx].T
        segmentation_mask = np.ma.masked_where(label_slice == 0, label_slice)  # Mask background
        for i in range(1, 5):
            if not show_labels[i]:
                segmentation_mask = np.ma.masked_where(segmentation_mask == i, segmentation_mask)

        ax.imshow(
            segmentation_mask,
            cmap=cmap,
            vmin=0,
            vmax=n_classes - 1,
            alpha=alpha_label,
            origin="lower",
            interpolation="none",
        )

        for row, class_id in enumerate(classes):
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
                    color=BASE_COLORS[class_id],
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

        # Channel 0
        mask0 = ml_label0[:, :, slice_idx].T
        if mask0.any():
            overlay0 = np.ma.masked_where(
                ~mask0,
                np.ones_like(mask0, dtype=float)
            )
            ax.imshow(
                overlay0,
                cmap=ListedColormap(["red"]),
                alpha=alpha_ml_label,
                origin="lower",
                interpolation="none",
            )

        # Channel 1
        mask1 = ml_label1[:, :, slice_idx].T
        if mask1.any():
            overlay1 = np.ma.masked_where(
                ~mask1,
                np.ones_like(mask1, dtype=float)
            )
            ax.imshow(
                overlay1,
                cmap=ListedColormap(["deepskyblue"]),
                alpha=alpha_ml_label,
                origin="lower",
                interpolation="none",
            )

        # Mid Line shift
        mls = calculate_midline_shift_two_lines(mask0, mask1, affine)
        if mls is not None and show_labels[5]:
            # Draw fitted skull line
            c1 = mls["skull_centroid"]
            d1 = mls["skull_direction"]
        
            t = np.linspace(-900, 900, 2)
        
            skull_line = c1 + np.outer(t, d1)

            if skull_line[1, 1] == skull_line[0, 1]:
                y0, y1 = 0, mask0.shape[0]
                x0 = skull_line[0, 1]
                x1 = skull_line[1, 1]
            else:
                a = (skull_line[1, 0] - skull_line[0, 0]) / (skull_line[1, 1] - skull_line[0, 1])
                b = skull_line[0, 0] - a * skull_line[0, 1]
                y0 = 0
                x0 = (y0 - b) / a
                y1 = mask0.shape[0]
                x1 = (y1 - b) / a

            skull_line = np.array([[y0, x0], [y1, x1]])
        
            ax.plot(
                skull_line[:, 1],
                skull_line[:, 0],
                color="red",
                linewidth=2.5,
                label="Fitted skull midline",
                alpha=alpha_mls,
            )
        
            # Draw fitted ventricular line
            c2 = mls["vent_centroid"]
            d2 = mls["vent_direction"]
        
            vent_line = c2 + np.outer(t, d2)

            if vent_line[1, 1] == vent_line[0, 1]:
                y0, y1 = 0, mask0.shape[0]
                x0 = vent_line[0, 1]
                x1 = vent_line[1, 1]
            else:
                a = (vent_line[1, 0] - vent_line[0, 0]) / (vent_line[1, 1] - vent_line[0, 1])
                b = vent_line[0, 0] - a * vent_line[0, 1]
                y0 = 0
                x0 = (y0 - b) / a
                y1 = mask0.shape[0]
                x1 = (y1 - b) / a

            vent_line = np.array([[y0, x0], [y1, x1]])
        
            ax.plot(
                vent_line[:, 1],
                vent_line[:, 0],
                color="cyan",
                linewidth=2.5,
                label="Fitted ventricular midline",
                alpha=alpha_mls,
            )
        
            # Draw perpendicular MLS measurement
            p1 = mls["projection"]
            p2 = mls["vent_point"]
        
            ax.plot(
                [p1[1], p2[1]],
                [p1[0], p2[0]],
                color="yellow",
                linewidth=3,
                label="Midline shift",
                alpha=alpha_mls,
            )

            # Measurement endpoints
            ax.scatter(
                p1[1],
                p1[0],
                s=50,
                c="lime",
                zorder=5,
                alpha=alpha_mls,
            )
        
            ax.scatter(
                p2[1],
                p2[0],
                s=50,
                c="yellow",
                zorder=5,
                alpha=alpha_mls,
            )
        
            # Text
            ax.text(
                10,
                20,
                f"MLS = {mls['distance_mm']:.2f} mm",
                color="yellow",
                fontsize=14,
                bbox=dict(
                    facecolor="black",
                    alpha=0.7
                ),
                alpha=alpha_mls,
            )

        ax.set_title(f"{title}\nAxial slice {slice_idx + 1}/{n_slices}")

        ax.axis("off")
        legend_ax.axis("off")

        fig.canvas.draw_idle()

    # Initial display
    # ============================================================
    update(slice_idx)

    # Slice slider
    # ============================================================
    slider_ax = fig.add_axes(
        [0.2, 0.12, 0.50, 0.035]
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

    # label opacity slider
    slider_label_alpha_ax = fig.add_axes(
        [0.2, 0.09, 0.50, 0.035]
    )

    slider_label_alpha = Slider(
        slider_label_alpha_ax,
        "Label Opacity",
        0,
        100,
        valinit=alpha_label * 100,
        valstep=1,
    )

    def update_label_alpha(a):
        global alpha_label
        alpha_label = a / 100
        update(slice_idx)

    slider_label_alpha.on_changed(update_label_alpha)

    # midline label opacity slider
    slider_ml_label_alpha_ax = fig.add_axes(
        [0.2, 0.06, 0.50, 0.035]
    )

    slider_ml_label_alpha = Slider(
        slider_ml_label_alpha_ax,
        "midline labels Opacity",
        0,
        100,
        valinit=alpha_ml_label * 100,
        valstep=1,
    )

    def update_ml_label_alpha(a):
        global alpha_ml_label
        alpha_ml_label = a / 100
        update(slice_idx)

    slider_ml_label_alpha.on_changed(update_ml_label_alpha)

    # midline lines opacity slider
    slider_mls_alpha_ax = fig.add_axes(
        [0.2, 0.03, 0.50, 0.035]
    )

    slider_mls_alpha = Slider(
        slider_mls_alpha_ax,
        "midline shift Opacity",
        0,
        100,
        valinit=alpha_mls * 100,
        valstep=1,
    )

    def update_mls_alpha(a):
        global alpha_mls
        alpha_mls = a / 100
        update(slice_idx)

    slider_mls_alpha.on_changed(update_mls_alpha)

    # Label Checkboxs
    label_cb_ax = fig.add_axes(
        [0.8, 0.03, 0.19, 0.12]
    )
    label_cb = CheckButtons(
        label_cb_ax,
        ["Brain", "Hematom", "Lateral-Ventricles", "Air", "Midline-Shift"],
        [True, True, True, True, True]
    )
    def update_label(label: str):
        status = label_cb.get_status()
        for i in range(1, len(show_labels)):
            show_labels[i] = status[i - 1]
        update(slice_idx)
    label_cb.on_clicked(update_label)

    plt.show()

def main(
    ct_path: str,
    label_path: str,
    mid_line_label_path: str,
    opacity: float=0.6,
    figsize=(8, 8),
):
    # Load
    ct, affine, _ = load_nifti(ct_path)
    label, _, _ = load_nifti(label_path)
    mid_line_label, _, _ = load_nifti(mid_line_label_path)

    visualize_3d(
        ct, label, mid_line_label, affine, opacity, figsize, verbose=True,
        title=f"Patient {Path(ct_path).parent.name}"
    )


def test():
    main(
        "dataset/test/cropped_ct.nii.gz",
        "dataset/test/label_out.nii.gz",
        "dataset/test/midline_label.nii.gz",
        opacity=0.5,
    )
    

if __name__ == "__main__":
    test()
