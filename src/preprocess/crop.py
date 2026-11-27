from typing import Tuple, Any, Union, Sequence
from numpy.typing import NDArray
import numpy as np
import nibabel as nib
from scipy import ndimage


def simple_crop_ct_and_label(
    ct_data: NDArray,
    affine: NDArray,
    label_data: NDArray | None=None,
    hu_down_threshold: int=0,
    hu_up_threshold: int=100,
    safe_margin: int=20
):
    """
    Crop background padding from a CT and apply the exact same crop
    to its segmentation label.

    The crop is determined ONLY from the CT.

    Parameters
    ----------
    ct_path : str
        Path to CT NIfTI file.

    label_path : str
        Path to label NIfTI file.

    hu_threshold : float
        Voxels above this HU value are excluded from determining
        the crop region.

    safe_margin : int
        Number of voxels added around the detected bounding box
        in X, Y, and Z directions.

    Returns
    -------
    cropped_ct : nibabel.Nifti1Image
        Cropped CT.

    cropped_label : nibabel.Nifti1Image
        Cropped label.

    crop_box : tuple
        (x_min, x_max, y_min, y_max, z_min, z_max)
        where maximum indices are exclusive.
    """
    # 2. Check dimensions
    if label_data is not None:
        if ct_data.shape != label_data.shape:
            raise ValueError(
                f"CT and label have different shapes: "
                f"{ct_data.shape} vs {label_data.shape}"
            )

    # 3. Create crop mask from CT ONLY
    #
    # Keep:
    #   non-zero voxels
    #   AND voxels <= HU threshold
    #
    # This prevents very high-density objects such as the bed
    # from determining the bounding box.
    crop_mask = (
        (ct_data != 0) &
        (ct_data >= hu_down_threshold) &
        (ct_data <= hu_up_threshold)
    )

    # 4. Check that a valid region exists
    if not np.any(crop_mask):
        raise ValueError(
            "No valid voxels found for cropping. "
            "Check the CT image and HU threshold."
        )

    # 5. Find bounding box
    coords = np.where(crop_mask)

    x_min = coords[0].min()
    x_max = coords[0].max()

    y_min = coords[1].min()
    y_max = coords[1].max()

    z_min = coords[2].min()
    z_max = coords[2].max()

    # 6. Add safety margin
    x_min = max(0, x_min - safe_margin)
    x_max = min(ct_data.shape[0], x_max + safe_margin + 1)

    y_min = max(0, y_min - safe_margin)
    y_max = min(ct_data.shape[1], y_max + safe_margin + 1)

    z_min = max(0, z_min - safe_margin)
    z_max = min(ct_data.shape[2], z_max + safe_margin + 1)

    # 7. Crop CT
    cropped_ct_data = ct_data[
        x_min:x_max,
        y_min:y_max,
        z_min:z_max
    ]

    # 8. Crop LABEL using EXACT same coordinates
    if label_data is not None:
        cropped_label_data = label_data[
            x_min:x_max,
            y_min:y_max,
            z_min:z_max
        ]

    # 9. Update affine
    #
    # The new image starts at voxel:
    # (x_min, y_min, z_min)
    #
    # We therefore need to update the translation component
    # of the affine.
    old_affine = affine.copy()

    voxel_offset = np.array([
        x_min,
        y_min,
        z_min,
        1
    ])

    new_origin = old_affine @ voxel_offset

    new_affine = old_affine.copy()
    new_affine[:3, 3] = new_origin[:3]

    crop_box = (
        x_min, x_max,
        y_min, y_max,
        z_min, z_max
    )

    if label_data is not None:
        return cropped_ct_data, cropped_label_data, new_affine, crop_box
    else:
        return cropped_ct_data, new_affine, crop_box


def largest_component_crop_ct_and_label(
    brain: np.ndarray,
    affine: np.ndarray,
    labels: Sequence[np.ndarray] | None = None,
    hu_down_threshold: int=0,
    hu_up_threshold: int=100,
    safe_margin: int=0,
) -> Union[Tuple[NDArray, NDArray, NDArray, Tuple[Any, Any, Any, Any, Any, Any]], Tuple[NDArray, NDArray, Tuple[Any, Any, Any, Any, Any, Any]]]:
    """
    Crop a brain CT and its corresponding label using the largest
    connected patient/head region.

    Parameters
    ----------
    brain : np.ndarray
        Brain CT data.

    affine : np.ndarray
        Affine transformation matrix.

    label : np.ndarray, optional
        Segmentation label data.

    hu_threshold : float
        Voxels above this HU value are excluded from the mask used
        to identify the patient/head region.

    safe_margin : int
        Number of voxels added around the detected bounding box
        in each direction.

    Returns
    -------
    cropped_ct : nib.Nifti1Image
        Cropped CT.

    cropped_label : nib.Nifti1Image
        Cropped segmentation label.

    crop_box : tuple
        (x_min, x_max, y_min, y_max, z_min, z_max)
        with maximum indices being exclusive.

    """

    
    # 2. Validate dimensions
    if labels is not None:
        if brain.shape != labels[0].shape:
            raise ValueError(
                f"CT and label shapes do not match:\n"
                f"CT:    {brain.shape}\n"
                f"Label: {labels[0].shape}"
            )

    if brain.ndim != 3:
        raise ValueError(
            f"Expected a 3D CT, got shape {brain.shape}"
        )

    # Create initial patient mask
    #
    # Keep voxels that:
    #
    #   - are not zero
    #   - are <= HU threshold
    #
    # This removes very high-density structures such as the
    # CT table/bed from consideration.

    patient_mask = (
        (brain != 0) &
        (brain >= hu_down_threshold) &
        (brain <= hu_up_threshold)
    )

    if not np.any(patient_mask):
        raise ValueError(
            "No voxels remain after HU thresholding. "
            "Check hu_threshold."
        )

    # 3D connected-component analysis
    #
    # Use 26-connectivity:
    #
    #       [all surrounding voxels]
    #
    # This is appropriate for anatomical structures because
    # diagonally touching voxels are considered connected.

    structure = ndimage.generate_binary_structure(
        rank=3,
        connectivity=3
    )

    labeled_mask, num_components = ndimage.label(
        patient_mask,
        structure=structure
    ) # type: ignore

    if num_components == 0:
        raise ValueError(
            "No connected components found."
        )

    # Find the largest connected component
    component_sizes = np.bincount(
        labeled_mask.ravel()
    )

    # Component 0 is background, so ignore it
    component_sizes[0] = 0

    largest_component = np.argmax(component_sizes)

    # Create mask containing ONLY the largest component
    head_mask = (
        labeled_mask == largest_component
    )

    # Find bounding box of largest component
    coords = np.where(head_mask)

    x_min = coords[0].min()
    x_max = coords[0].max()

    y_min = coords[1].min()
    y_max = coords[1].max()

    z_min = coords[2].min()
    z_max = coords[2].max()

    # Add safety margin
    x_min = max(
        0,
        x_min - safe_margin
    )

    x_max = min(
        brain.shape[0],
        x_max + safe_margin + 1
    )

    y_min = max(
        0,
        y_min - safe_margin
    )

    y_max = min(
        brain.shape[1],
        y_max + safe_margin + 1
    )

    z_min = max(
        0,
        z_min - safe_margin
    )

    z_max = min(
        brain.shape[2],
        z_max + safe_margin + 1
    )

    # Crop CT
    cropped_brain = brain[
        x_min:x_max,
        y_min:y_max,
        z_min:z_max
    ]

    # Crop label using EXACT same coordinates
    #
    # IMPORTANT:
    # The label is NEVER used to determine the crop.
    cropped_labels = []
    if labels is not None:
        for label in labels:
            cropped_label = label[
                x_min:x_max,
                y_min:y_max,
                z_min:z_max
            ]
            cropped_labels.append(cropped_label)

    # Update affine
    #
    # The voxel at:
    #
    #     (x_min, y_min, z_min)
    #
    # in the original image becomes voxel (0,0,0)
    # in the cropped image.
    #
    # Therefore, calculate its physical coordinate.
    old_affine = affine.copy()

    old_voxel = np.array([
        x_min,
        y_min,
        z_min,
        1
    ])

    new_origin = old_affine @ old_voxel

    new_affine = old_affine.copy()

    new_affine[:3, 3] = new_origin[:3]

    # Crop information
    crop_box = (
        x_min, x_max,
        y_min, y_max,
        z_min, z_max
    )

    if labels is not None:
        return (
            cropped_brain,
            cropped_labels,
            new_affine,
            crop_box
        )
    else:
        return cropped_brain, new_affine, crop_box


def largest_component_crop_ct(
    brain: np.ndarray,
    affine: np.ndarray,
    hu_down_threshold: int=0,
    hu_up_threshold: int=100,
    safe_margin: int=5,
) -> Union[Tuple[NDArray, NDArray, NDArray, Tuple[Any, Any, Any, Any, Any, Any]], Tuple[NDArray, NDArray, Tuple[Any, Any, Any, Any, Any, Any]]]:
    """
    Crop a brain CT and its corresponding label using the largest
    connected patient/head region.

    Parameters
    ----------
    brain : np.ndarray
        Brain CT data.

    affine : np.ndarray
        Affine transformation matrix.

    label : np.ndarray, optional
        Segmentation label data.

    hu_threshold : float
        Voxels above this HU value are excluded from the mask used
        to identify the patient/head region.

    safe_margin : int
        Number of voxels added around the detected bounding box
        in each direction.

    Returns
    -------
    cropped_ct : nib.Nifti1Image
        Cropped CT.

    cropped_label : nib.Nifti1Image
        Cropped segmentation label.

    crop_box : tuple
        (x_min, x_max, y_min, y_max, z_min, z_max)
        with maximum indices being exclusive.

    """
    if brain.ndim != 3:
        raise ValueError(
            f"Expected a 3D CT, got shape {brain.shape}"
        )

    patient_mask = (
        (brain != 0) &
        (brain >= hu_down_threshold) &
        (brain <= hu_up_threshold)
    )

    if not np.any(patient_mask):
        raise ValueError(
            "No voxels remain after HU thresholding. "
            "Check hu_threshold."
        )

    structure = ndimage.generate_binary_structure(
        rank=3,
        connectivity=3
    )

    labeled_mask, num_components = ndimage.label(
        patient_mask,
        structure=structure
    ) # type: ignore

    if num_components == 0:
        raise ValueError(
            "No connected components found."
        )

    # Find the largest connected component
    component_sizes = np.bincount(
        labeled_mask.ravel()
    )

    # Component 0 is background, so ignore it
    component_sizes[0] = 0

    largest_component = np.argmax(component_sizes)

    # Create mask containing ONLY the largest component
    head_mask = (
        labeled_mask == largest_component
    )

    # Find bounding box of largest component
    coords = np.where(head_mask)

    x_min = coords[0].min()
    x_max = coords[0].max()

    y_min = coords[1].min()
    y_max = coords[1].max()

    z_min = coords[2].min()
    z_max = coords[2].max()

    # Add safety margin
    x_min = max(
        0,
        x_min - safe_margin
    )

    x_max = min(
        brain.shape[0],
        x_max + safe_margin + 1
    )

    y_min = max(
        0,
        y_min - safe_margin
    )

    y_max = min(
        brain.shape[1],
        y_max + safe_margin + 1
    )

    z_min = max(
        0,
        z_min - safe_margin
    )

    z_max = min(
        brain.shape[2],
        z_max + safe_margin + 1
    )

    # Crop CT
    cropped_brain = brain[
        x_min:x_max,
        y_min:y_max,
        z_min:z_max
    ]

    # Update affine
    #
    # The voxel at:
    #
    #     (x_min, y_min, z_min)
    #
    # in the original image becomes voxel (0,0,0)
    # in the cropped image.
    #
    # Therefore, calculate its physical coordinate.
    old_affine = affine.copy()

    old_voxel = np.array([
        x_min,
        y_min,
        z_min,
        1
    ])

    new_origin = old_affine @ old_voxel

    new_affine = old_affine.copy()

    new_affine[:3, 3] = new_origin[:3]
    
    return cropped_brain, new_affine


def main():
    ct_path = "./dataset/test/brain.nii.gz"
    label_path = "./dataset/test/Segmentation-label.nii.gz"

    # 1. Load CT and label
    ct_img = nib.load(ct_path)
    label_img = nib.load(label_path)

    ct_data = ct_img.get_fdata() # type: ignore
    label_data = label_img.get_fdata() # type: ignore
    
    cropped_ct, cropped_label, new_affine, crop_box = largest_component_crop_ct_and_label( # type: ignore
        ct_data,
        ct_img.affine, # type: ignore
        label_data,
        hu_up_threshold=100,
        safe_margin=0
    )

    print("Original shape:", nib.load(ct_path).shape) # type: ignore
    print("Cropped shape:", cropped_ct.shape)
    print("Crop box:", crop_box)

    cropped_ct = nib.Nifti1Image(
        cropped_ct,
        new_affine,
        header=ct_img.header.copy()
    )

    cropped_label = nib.Nifti1Image(
        cropped_label,
        new_affine,
        header=label_img.header.copy()
    )

    # Preserve label datatype
    cropped_label.set_data_dtype(
        label_img.get_data_dtype() # type: ignore
    )
    
    nib.save(cropped_ct, "./outputs/crop_outs/patient_001_ct_cropped.nii.gz")
    nib.save(cropped_label, "./outputs/crop_outs/patient_001_label_cropped.nii.gz")

def test():
    ct_path = "./dataset/nifti-1/4692575/post2/brain.nii.gz"
    label_path = "./dataset/nifti-1/4692575/post2/label.nii.gz"

    # 1. Load CT and label
    ct_img = nib.load(ct_path)
    label_img = nib.load(label_path)

    ct_data = ct_img.get_fdata() # type: ignore
    label_data = label_img.get_fdata() # type: ignore

    print("BEFORE CROP")
    print(
        "dtype:", label_data.dtype,
        "unique:", np.unique(label_data, return_counts=True)
    )
    
    cropped_ct, cropped_label, new_affine, crop_box = largest_component_crop_ct_and_label( # type: ignore
        ct_data,
        ct_img.affine, # type: ignore
        [label_data],
        hu_up_threshold=100,
        safe_margin=0
    )

    print("After crop")
    print(
        "dtype:", cropped_label[0].dtype,
        "unique:", np.unique(cropped_label[0], return_counts=True)
    )

    print("Original shape:", nib.load(ct_path).shape) # type: ignore
    print("Cropped shape:", cropped_ct.shape)
    print("Crop box:", crop_box)

    cropped_ct = nib.Nifti1Image(
        cropped_ct,
        new_affine,
        header=ct_img.header.copy()
    )

    cropped_label = nib.Nifti1Image(
        cropped_label[0],
        new_affine,
        # dtype=np.int64
    )

    nib.save(cropped_ct, "./outputs/crop_outs/4692575_post2_ct_cropped.nii.gz")
    nib.save(cropped_label, "./outputs/crop_outs/4692575_post2_label_cropped.nii.gz")

    label_img = nib.load("./outputs/crop_outs/4692575_post2_label_cropped.nii.gz")
    label_img = label_img.get_fdata()
    print(
        "dtype:", label_img.dtype,
        "unique:", np.unique(label_img, return_counts=True)
    )


if __name__ == "__main__":
    # main()
    test()
