from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA


def fit_line_pca(points):
    """
    Fit a 2D line using PCA.

    Parameters
    ----------
    points : (N,2) array
        [row, col] coordinates.

    Returns
    -------
    centroid : (2,)
    direction : (2,)
        Unit vector.
    """
    pca = PCA(n_components=2)
    pca.fit(points)

    centroid = pca.mean_
    direction = pca.components_[0]
    direction /= np.linalg.norm(direction)

    return centroid, direction

def voxel_size_xy(affine):
    """
    Returns row and column spacing in mm.
    """
    sx = np.linalg.norm(affine[:3, 0])
    sy = np.linalg.norm(affine[:3, 1])

    return sx, sy

def calculate_midline_shift_two_lines(mask, affine, ct, z):
    """
    Calculate midline shift by fitting both skull and ventricular
    midline masks to straight lines.

    Label convention:
        0 = background
        1 = skull midline
        2 = ventricular midline

    Parameters
    ----------
    mask : np.ndarray
        3D label mask, shape (H, W, D)

    affine : np.ndarray
        NIfTI affine matrix.

    ct : np.ndarray
        3D CT volume, shape (H, W, D)

    z : int
        Axial slice index.

    Returns
    -------
    result : dict
        Contains fitted lines, shift, measurement points, etc.
        Returns None if both lines cannot be fitted.
    """
    print(mask.shape)
    # label_slice = np.zeros((mask.shape[0], mask.shape[1]))
    # label_slice = np.where(mask[:, :, z, 0] == 0., mask[:, :, z, 0], 0.) + np.where(mask[:, :, z, 1] == 1., mask[:, :, z, 1], 0.)

    # # label_slice = label_slice[:, :, z]
    # print(label_slice.shape)
    # ct_slice = ct[:, :, z]

    # Extract points
    skull_mask = mask[:, :, z, 0]
    vent_mask = mask[:, :, z, 1]
    skull_points = np.argwhere(skull_mask == 1.)
    vent_points = np.argwhere(vent_mask == 1.)

    if len(skull_points) <= 2 or len(vent_points) <= 2:
        print("no mls", len(skull_points), len(vent_points))
        return None
    else:
        print("mls", len(skull_points), len(vent_points))

    # Fit skull midline using PCA
    skull_centroid , skull_direction = fit_line_pca(skull_points)
    
    # Fit ventricular midline using PCA
    vent_centroid, vent_direction = fit_line_pca(vent_points)

    # Make the two directions point in the same direction
    if np.dot(skull_direction, vent_direction) < 0:
        vent_direction *= -1

    # Unit normal to skull midline
    normal = np.array([
        -skull_direction[1],
        skull_direction[0]
    ])

    normal /= np.linalg.norm(normal)

    # --------------------------------------------------
    # Signed distance between the two fitted lines
    #
    # We measure the ventricular line relative to the
    # skull line along the normal of the skull line.
    # --------------------------------------------------

    signed_shift_pixels = np.dot(
        vent_centroid - skull_centroid,
        normal
    )

    # Convert pixel distance to physical distance
    row_spacing, col_spacing = voxel_size_xy(affine)

    # Normal vector is expressed in image-array coordinates.
    # Convert its row/column components into mm.
    normal_mm = np.array([
        normal[0] * row_spacing,
        normal[1] * col_spacing
    ])

    mm_per_normal_pixel = np.linalg.norm(normal_mm)

    signed_shift_mm = (
        signed_shift_pixels * mm_per_normal_pixel
    )

    shift_mm = abs(signed_shift_mm)

    # Projection of ventricular centroid onto skull line
    projection = (
        vent_centroid
        - signed_shift_pixels * normal
    )

    return {
        # Raw points
        "skull_points": skull_points,
        "vent_points": vent_points,

        # Skull fitted line
        "skull_centroid": skull_centroid,
        "skull_direction": skull_direction,

        # Ventricular fitted line
        "vent_centroid": vent_centroid,
        "vent_direction": vent_direction,

        # Normal to skull line
        "normal": normal,

        # Measurement
        "signed_shift_pixels": signed_shift_pixels,
        "signed_shift_mm": signed_shift_mm,
        "distance_mm": shift_mm,

        # Endpoints of measurement line
        "projection": projection,
        "vent_point": vent_centroid
    }

def visualize_midline_label(
    ct_path,
    label_path,
    channel_axis=-1,
    opacity=0.6,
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
    global alpha
    alpha = opacity

    # ------------------------------------------------------------
    # Load
    # ------------------------------------------------------------
    ct_nii = nib.load(ct_path)
    label_nii = nib.load(label_path)
    ct_nii = nib.as_closest_canonical(ct_nii)
    label_nii = nib.as_closest_canonical(label_nii)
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
    global slice_idx
    slice_idx = n_slices // 2

    # CT window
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

    def update(idx):
        global slice_idx
        slice_idx = int(idx)

        # ------------------------------------------------------------
        # Mid Line shift
        # ------------------------------------------------------------
        mls = calculate_midline_shift_two_lines(label, label_nii.affine, ct, slice_idx)
        
        ax.clear()

        # --------------------------------------------------------
        # CT
        # --------------------------------------------------------
        ax.imshow(
            ct_display[:, :, slice_idx],
            cmap="gray",
            origin="lower",
            vmin=window_min,
            vmax=window_max,
        )

        # --------------------------------------------------------
        # Channel 0
        # --------------------------------------------------------
        mask0 = label0[:, :, slice_idx]

        if mask0.any():
            overlay0 = np.ma.masked_where(
                ~mask0,
                np.ones_like(mask0, dtype=float)
            )

            ax.imshow(
                overlay0,
                cmap=ListedColormap(["red"]),
                alpha=alpha,
                origin="lower",
                interpolation="none",
            )

        # --------------------------------------------------------
        # Channel 1
        # --------------------------------------------------------
        mask1 = label1[:, :, slice_idx]

        if mask1.any():
            overlay1 = np.ma.masked_where(
                ~mask1,
                np.ones_like(mask1, dtype=float)
            )

            ax.imshow(
                overlay1,
                cmap=ListedColormap(["deepskyblue"]),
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

        if mls is not None:
            # Draw fitted skull line
            c1 = mls["skull_centroid"]
            d1 = mls["skull_direction"]
        
            t = np.linspace(-250, 250, 2)
        
            skull_line = c1 + np.outer(t, d1)
        
            ax.plot(
                skull_line[:, 1],
                skull_line[:, 0],
                color="red",
                linewidth=2.5,
                label="Fitted skull midline",
            )
        
            # Draw fitted ventricular line
            c2 = mls["vent_centroid"]
            d2 = mls["vent_direction"]
        
            vent_line = c2 + np.outer(t, d2)
        
            ax.plot(
                vent_line[:, 1],
                vent_line[:, 0],
                color="cyan",
                linewidth=2.5,
                label="Fitted ventricular midline"
            )
        
            # Draw perpendicular MLS measurement
            p1 = mls["projection"]
            p2 = mls["vent_point"]
        
            ax.plot(
                [p1[1], p2[1]],
                [p1[0], p2[0]],
                color="yellow",
                linewidth=3,
                label="Midline shift"
            )

            # Measurement endpoints
            ax.scatter(
                p1[1],
                p1[0],
                s=50,
                c="lime",
                zorder=5
            )
        
            ax.scatter(
                p2[1],
                p2[0],
                s=50,
                c="yellow",
                zorder=5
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
                )
            )
        
            # ax.legend(
            #     loc="upper right",
            #     fontsize=9
            # )
            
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
            label_path = case / "midline_label.nii.gz"

            print("\nVisualizing Case: ", brain_path.parent)
            visualize_midline_label(brain_path, label_path, opacity=1.0)


if __name__ == "__main__":
    # visualize_midline_label(
    #     "./dataset/test_labeling/3850442 Non Op/pre/brain.nii.gz",
    #     "./dataset/test_labeling/3850442 Non Op/pre/midline_label.nii.gz",
    #     alpha=1.0,
    # )

    visualize_dataset("./dataset/nifti-3")
