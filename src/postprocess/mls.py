import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def keep_ml_with_ventricle_presented_axial_slices(ml_mask: np.typing.NDArray[np.int_], seg_mask: np.typing.NDArray[np.int_], v_label: int = 3):
    """
    keep ml labels only in axial slices where ventricle is presented in segmentation mask

    Parameters
    ----------
    ml_mask : np.ndarray
        3D midline label, shape (H, W, D) and where 0 is background, 1 is midline label
    
    seg_mask : np.ndarray
        3D segmentation label, shape (H, W, D) and where 0 is background, 1 is brain tissue, 2 is hematoma, 3 is ventricle, 4 is air

    v_label : int
        label value for ventricle in segmentation mask, default is 3

    Returns
    -------
    np.ndarray
        3D midline label, shape (H, W, D) and where 0 is background, 1 is midline label, but only in axial slices where ventricle is presented in segmentation mask
    """
    ml_mask = ml_mask.copy()
    axial_slices_with_ventricle = np.any(seg_mask == v_label, axis=(0, 1))
    ml_mask[..., ~axial_slices_with_ventricle] = 0
    return ml_mask


def load_nifti_image(path, dtype=np.float32):
    """
    Load a NIfTI image and return the data and affine matrix.
    
    Parameters
    ----------
    path : str or Path
        Path to the NIfTI file.

    dtype: data type for the returned image data. Default is np.float32.
        
    Returns
    -------
    data : ndarray
        The image data.

    affine : ndarray
        The affine transformation matrix.    
    """

    img = nib.load(str(path))
    img = nib.as_closest_canonical(img)
    return img.get_fdata().astype(dtype), img.affine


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


def parallel_distance_from_centroids(c1, d1, c2):
    """
    Perpendicular distance from line2 centroid to line1.

    c1 : centroid of line1
    d1 : direction of line1 (unit vector)
    c2 : centroid of line2

    Returns
    -------
    distance_pixels
    """

    # normal vector
    n = np.array([-d1[1], d1[0]])
    n /= np.linalg.norm(n)

    return abs(np.dot(c2 - c1, n))


def voxel_size_xy(affine):
    """
    Returns row and column spacing in mm.
    """
    sx = np.linalg.norm(affine[:3, 0])
    sy = np.linalg.norm(affine[:3, 1])

    return sx, sy


def calculate_midline_shift_one_line(mask, affine, ct, z):
    """
    Parameters
    ----------
    mask : 3D label array (H,W,D)
        0 background
        1 skull midline
        2 ventricular midline

    affine : nifti affine

    ct : CT image

    z : axial slice

    Returns
    -------
    dict or None
    """

    label_slice = mask[:, :, z]
    ct_slice = ct[:, :, z]

    skull = np.argwhere(label_slice == 1)
    vent = np.argwhere(label_slice == 2)

    if len(skull) < 2 or len(vent) < 2:
        return None

    # Fit skull midline
    centroid, direction = fit_line_pca(skull)

    # Unit normal
    normal = np.array([-direction[1], direction[0]])
    normal /= np.linalg.norm(normal)

    # Signed perpendicular distances of ALL ventricular voxels
    signed_distances = (vent - centroid) @ normal

    # Median displacement
    median_signed = np.median(signed_distances)

    # Choose ventricular voxel nearest the median
    idx = np.argmin(np.abs(signed_distances - median_signed))

    vent_point = vent[idx]

    # Projection onto skull midline
    skull_projection = vent_point - signed_distances[idx] * normal

    # Convert pixels -> mm
    row_spacing, col_spacing = voxel_size_xy(affine)

    normal_mm = np.array([
        normal[0] * row_spacing,
        normal[1] * col_spacing
    ])

    mm_per_pixel_along_normal = np.linalg.norm(normal_mm)

    shift_mm = median_signed * mm_per_pixel_along_normal

    return {
        "ct": ct_slice,
        "labels": label_slice,

        "skull_points": skull,
        "vent_points": vent,

        "centroid": centroid,
        "direction": direction,

        "projection": skull_projection,
        "vent_point": vent_point,

        "distance_mm": abs(shift_mm),
        "signed_distance_mm": shift_mm
    }


def calculate_midline_shift_two_lines(sml_mask, vml_mask, affine, idx = None):
    """
    Calculate midline shift by fitting both skull and ventricular
    midline masks to straight lines.

    Parameters
    ----------
    sml_mask : np.ndarray
        3D or 2D skull midline label, shape (H, W, D)
        
    vml_mask : np.ndarray
        3D or 2D ventricular midline label, shape (H, W, D)

    affine : np.ndarray
        NIfTI affine matrix.

    z : int
        Axial slice index.

    Returns
    -------
    result : dict
        Contains fitted lines, shift, measurement points, etc.
        Returns None if both lines cannot be fitted.
    """
    if idx is not None:
        sml_slice = sml_mask[:, :, idx]
        vml_slice = vml_mask[:, :, idx]
    else:
        sml_slice = sml_mask
        vml_slice = vml_mask

    # Extract points
    skull_points = np.argwhere(sml_slice == 1)
    vent_points = np.argwhere(vml_slice == 1)

    if len(skull_points) < 2 or len(vent_points) < 2:
        return None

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


def plot_midline_shift_sml_vdots(result):

    plt.figure(figsize=(8,8))

    plt.imshow(
        result["ct"],
        cmap="gray",
        origin="lower",
        vmin=-100,
        vmax=100
    )

    # show masks
    s = result["skull_points"]
    v = result["vent_points"]

    plt.scatter(s[:,1], s[:,0],
                s=8, c='red', alpha=0.8, label='Skull midline')

    plt.scatter(v[:,1], v[:,0],
                s=8, c='cyan', alpha=0.8, label='Ventricular midline')

    # Draw skull midline
    c = result["centroid"]
    d = result["direction"]

    t = np.linspace(-400, 400, 2)

    pts = c + np.outer(t, d)

    plt.plot(
        pts[:,1],
        pts[:,0],
        color="red",
        linewidth=2
    )

    # Draw perpendicular MLS measurement

    p1 = result["projection"]
    p2 = result["vent_point"]

    plt.plot(
        [p1[1], p2[1]],
        [p1[0], p2[0]],
        color="yellow",
        linewidth=3,
        label="Midline shift"
    )

    plt.scatter(
        p1[1],
        p1[0],
        color="lime",
        s=40
    )

    plt.scatter(
        p2[1],
        p2[0],
        color="yellow",
        s=40
    )

    plt.text(
        10,
        20,
        f"MLS = {result['distance_mm']:.2f} mm",
        fontsize=13,
        color="yellow",
        bbox=dict(facecolor="black", alpha=0.7)
    )

    plt.legend()
    plt.axis("equal")
    plt.tight_layout()
    plt.show()


def plot_midline_shift_two_lines(result, ct):

    plt.figure(figsize=(8, 8))

    # CT
    plt.imshow(
        ct,
        cmap="gray",
        origin="lower",
        vmin=-100,
        vmax=100
    )

    # Raw annotation/model pixels
    skull = result["skull_points"]
    vent = result["vent_points"]

    plt.scatter(
        skull[:, 1],
        skull[:, 0],
        s=6,
        c="red",
        alpha=0.7,
        label="Skull midline mask"
    )

    plt.scatter(
        vent[:, 1],
        vent[:, 0],
        s=6,
        c="cyan",
        alpha=0.7,
        label="Ventricular midline mask"
    )

    # Draw fitted skull line
    c1 = result["skull_centroid"]
    d1 = result["skull_direction"]

    t = np.linspace(-500, 500, 2)

    skull_line = c1 + np.outer(t, d1)

    plt.plot(
        skull_line[:, 1],
        skull_line[:, 0],
        color="red",
        linewidth=2.5,
        label="Fitted skull midline"
    )

    # Draw fitted ventricular line
    c2 = result["vent_centroid"]
    d2 = result["vent_direction"]

    vent_line = c2 + np.outer(t, d2)

    plt.plot(
        vent_line[:, 1],
        vent_line[:, 0],
        color="cyan",
        linewidth=2.5,
        label="Fitted ventricular midline"
    )

    # Draw perpendicular MLS measurement
    p1 = result["projection"]
    p2 = result["vent_point"]

    plt.plot(
        [p1[1], p2[1]],
        [p1[0], p2[0]],
        color="yellow",
        linewidth=3,
        label="Midline shift"
    )

    # Measurement endpoints
    plt.scatter(
        p1[1],
        p1[0],
        s=50,
        c="lime",
        zorder=5
    )

    plt.scatter(
        p2[1],
        p2[0],
        s=50,
        c="yellow",
        zorder=5
    )

    # Text
    plt.text(
        10,
        20,
        f"MLS = {result['distance_mm']:.2f} mm",
        color="yellow",
        fontsize=14,
        bbox=dict(
            facecolor="black",
            alpha=0.7
        )
    )

    plt.title(f"Axial slice {result.get('slice', '')}")

    plt.legend(
        loc="upper right",
        fontsize=9
    )

    plt.axis("equal")
    plt.tight_layout()
    plt.show()


def main(img_path, mask_path):
    img, img_affine = load_nifti_image(img_path, np.float32)
    mask, mask_affine = load_nifti_image(mask_path, np.uint8)
    print(mask.shape, img.shape)
    sml_mask = np.where(mask[..., 0] == 1, 1, 0).squeeze()
    vml_mask = np.where(mask[..., 1] == 1, 1, 0).squeeze()
    print(np.nonzero(sml_mask))
    print(np.nonzero(vml_mask))
    print(sml_mask.shape)

    for z in range(mask.shape[2]):

        result = calculate_midline_shift_two_lines(sml_mask, vml_mask, mask_affine, z)
        if result is not None:
            print(f"Slice {z}: MLS = {result['distance_mm']:.2f} mm")
            plot_midline_shift_two_lines(result, ct=img[..., z])
            

if __name__ == "__main__":
    main(img_path="./dataset/test/brain.nii.gz", mask_path="./dataset/test/midline_label.nii.gz")
