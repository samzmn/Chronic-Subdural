import os
import numpy as np
import nibabel as nib


def extract_z_windows(
    ct: np.ndarray,
    z_spacing: float,
    target_z_spacing: float,
    window_size: int = 5,
    get_auto_encoder_label: bool = False,
    label: np.ndarray | None = None,
    midline_label: np.ndarray | None = None,
):
    """
    Extract 2.5D axial CT windows with approximately uniform physical
    spacing between the input slices used in each window.
    Boundary slices are handled by edge replication (index clamping).

    Parameters
    ----------
    ct : np.ndarray
        3D CT volume with shape (H, W, Z).

    z_spacing : float
        Actual slice spacing of the CT volume in mm.

    target_z_spacing : float
        Desired physical distance between adjacent slices in the window.
        For example, with z_spacing=1.2 and target_z_spacing=4.8:

            round(4.8 / 1.2) = 4

        so a 5-slice window centered at n is:

            [n-8, n-4, n, n+4, n+8]

    window_size : int, default=5
        Number of axial slices in each window.
        Must be an odd number.

    label : np.ndarray | None, default=None
        Optional 3D label volume with the same spatial dimensions as ct.
        The label corresponding to the center slice is returned.

        If None, the center CT slice itself is used as the target.
        This is useful for autoencoder training.

    Returns
    -------
    windows : np.ndarray
        Array of shape:

            (N, H, W, window_size)

        where N is the number of valid center slices.

    labels, midline_label : np.ndarray
        If label is provided:

            (N, H, W)

        containing the center label slice for each window.

        If label is None:

            (N, H, W)

        containing the center CT slice for each window.

    center_indices : np.ndarray
        Z-axis index of the center/label slice for every extracted patch.

    """

    # Validate inputs
    if ct.ndim != 3:
        raise ValueError(
            f"ct must be a 3D NumPy array (H, W, Z), got shape {ct.shape}"
        )

    if window_size % 2 == 0:
        raise ValueError("window_size must be an odd number.")

    if z_spacing <= 0:
        raise ValueError("z_spacing must be > 0.")

    if target_z_spacing <= 0:
        raise ValueError("target_z_spacing must be > 0.")

    if label is not None:
        if label.ndim != 3:
            raise ValueError(
                f"label must be a 3D NumPy array, got shape {label.shape}"
            )

        if label.shape != ct.shape:
            raise ValueError(
                f"label shape {label.shape} must match CT shape {ct.shape}"
            )

        if midline_label is None:
            raise ValueError(
                f"label and midline_label both should be None or provided"
            )

    if midline_label is not None:
        if midline_label.ndim != 4:
            raise ValueError(
                f"label must be a 4D NumPy array, got shape {midline_label.shape}"
            )

        if midline_label.shape[-1] != 2:
            raise ValueError(
                f"midline_label shape {midline_label.shape} must contain n_class in last dimention"
            )

    # Calculate index spacing
    index_step = int(round(target_z_spacing / z_spacing))

    # Make sure the step is at least 1
    index_step = max(1, index_step)

    # Number of slices on each side of the center
    half_window = window_size // 2

    # Example:
    # window_size = 5
    # index_step = 4
    #
    # offsets = [-8, -4, 0, 4, 8]
    offsets = np.arange(
        -half_window,
        half_window + 1
    ) * index_step

    z_size = ct.shape[2]

    windows = []
    labels = []
    midline_labels = []
    center_indices = []

    # Every slice can be a center
    # exactly once
    for center_z in range(z_size):

        indices = center_z + offsets

        # Reject windows extending outside CT
        # if indices[0] < 0 or indices[-1] >= z_size:
        #     continue

        indices = indices.astype(int)

        # Edge replication / index clamping
        indices = np.clip(
            indices,
            0,
            z_size - 1
        ).astype(np.int64)

        # Extract the window
        window = ct[:, :, indices]

        # Convert:
        #     (H, W, window_size)
        #
        # to:
        #     (window_size, H, W)
        # window = np.moveaxis(window, -1, 0)

        windows.append(window)

        # Select corresponding target
        if label is None and get_auto_encoder_label:
            # Center CT slice
            target = ct[:, :, center_z]
            labels.append(target)
        else:
            if label is not None:
                # Center label slice
                target = label[:, :, center_z]
                labels.append(target)
            if midline_label is not None:
                midline_target = midline_label[:, :, center_z, :]
                midline_labels.append(midline_target)

        center_indices.append(center_z)

    # Convert collections to arrays
    if len(windows) == 0:
        windows = np.empty(
            (0, window_size, ct.shape[0], ct.shape[1]),
            dtype=ct.dtype
        )

        labels = np.empty(
            (0, ct.shape[0], ct.shape[1]),
            dtype=ct.dtype if label is None else label.dtype
        )

        if midline_label is not None:
            midline_labels = np.empty(
                (0, ct.shape[0], ct.shape[1], 2),
                dtype=ct.dtype if midline_label is None else midline_label.dtype
            )

        center_indices = np.empty(0, dtype=np.int64)

    else:
        windows = np.stack(windows, axis=0)
        if label is not None or get_auto_encoder_label:
            labels = np.stack(labels, axis=0)
        if midline_label is not None:
            midline_labels = np.stack(midline_labels, axis=0)
        center_indices = np.asarray(center_indices, dtype=np.int64)

    if not get_auto_encoder_label and label is None and midline_label is None:
        return windows, center_indices
    elif midline_label is None:
        return windows, labels, center_indices
    else:
        return windows, labels, midline_labels, center_indices


def test():
    ct_path = "./outputs/crop_outs/patient_001_ct_cropped.nii.gz"
    label_path = "./outputs/crop_outs/patient_001_label_cropped.nii.gz"
    out = "./outputs/windowed_patchs/1/"
    os.makedirs(out, exist_ok=True)

    # 1. Load CT and label
    ct_img = nib.load(ct_path)
    label_img = nib.load(label_path)

    ct_img = nib.as_closest_canonical(ct_img)
    label_img = nib.as_closest_canonical(label_img)

    ct_data = ct_img.get_fdata() # type: ignore
    label_data = label_img.get_fdata() # type: ignore
    z_space = ct_img.header.get_zooms()[2]

    windows, labels, center_indices = extract_z_windows(ct_data, z_space, target_z_spacing=4.8, window_size=5, label=None)

    print(ct_data.shape)
    print(center_indices)
    print(windows.shape)
    print(labels.shape)

    for i in range(windows.shape[0]):
        window = windows[i]
        label = labels[i]
        center_z = center_indices[i]

        window_img = nib.Nifti1Image(window, ct_img.affine, header=ct_img.header.copy())
        label_img = nib.Nifti1Image(label, label_img.affine, header=label_img.header.copy())

        nib.save(window_img, f"{out}/window_{i}_center_{center_z}.nii.gz")
        nib.save(label_img, f"{out}/label_{i}_center_{center_z}.nii.gz")


if __name__ == "__main__":
    test()
