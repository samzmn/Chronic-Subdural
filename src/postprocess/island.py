
from pathlib import Path

from scipy import ndimage
import nibabel as nib
import numpy as np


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


def keep_largest_island(
    img: np.typing.NDArray,
    from_slice: bool = False,
    axis: int = 0,
    connectivity: int = 1,
) -> np.typing.NDArray:
    """
    Keep the largest connected component from a binary 3D segmentation mask.

    Parameters
    ----------
    img : np.ndarray
        3D segmentation mask with shape [width, height, depth].
        0 = background, 1 = foreground.

    from_slice : bool
        If True, keep largest components independently from each 2D slice.
        Otherwise, perform connected-component analysis in 3D.

    axis : int
        Axis along which 2D slices are extracted (used when from_slice=True).

    connectivity : int
        Connectivity definition:
            1 = 6-connected in 3D / 4-connected in 2D
            2 = 18-connected in 3D / 8-connected in 2D
            3 = 26-connected in 3D (ignored for 2D)

    Returns
    -------
    np.ndarray
        Segmentation mask with largest component kept.
    """
    if img.ndim != 3:
        raise ValueError(f"Expected a 3D image, got shape {img.shape}")

    if connectivity not in (1, 2, 3):
        raise ValueError("connectivity must be 1, 2, or 3")

    if from_slice and axis not in (0, 1, 2, -1, -2, -3):
        raise ValueError("axis must be one of 0, 1, 2, -1, -2, -3")

    result = np.zeros_like(img)

    if from_slice:
        axis = axis % 3

        structure = ndimage.generate_binary_structure(
            rank=2,
            connectivity=min(connectivity, 2),
        )

        for i in range(img.shape[axis]):
            slice_img = np.take(img, i, axis=axis) > 0

            labeled, num_features = ndimage.label(
                slice_img,
                structure=structure,
            )

            if num_features == 0:
                continue

            component_sizes = np.bincount(labeled.ravel())
            component_sizes[0] = 0

            largest_label = component_sizes.argmax()

            index = [slice(None)] * 3
            index[axis] = i

            result[tuple(index)] = (labeled == largest_label).astype(img.dtype)

    else:
        structure = ndimage.generate_binary_structure(
            rank=3,
            connectivity=connectivity,
        )

        labeled, num_features = ndimage.label(
            img > 0,
            structure=structure,
        )

        if num_features == 0:
            return result

        component_sizes = np.bincount(labeled.ravel())
        component_sizes[0] = 0

        largest_label = component_sizes.argmax()

        result = (labeled == largest_label).astype(img.dtype)

    return result


def remove_small_islands(
    img: np.typing.NDArray,
    min_size: int,
    from_slice: bool = False,
    axis: int = 0,
    connectivity: int = 1,
) -> np.typing.NDArray:
    """
    Remove small connected components from a binary 3D segmentation mask.

    Parameters
    ----------
    img : np.ndarray
        3D segmentation mask with shape [width, height, depth].
        0 = background, 1 = foreground.

    min_size : int
        Minimum number of voxels/pixels required to keep a component.
        Components with size < min_size are removed.

    from_slice : bool
        If True, remove small components independently from each 2D slice.
        Otherwise, perform connected-component analysis in 3D.

    axis : int
        Axis along which 2D slices are extracted (used when from_slice=True).

    connectivity : int
        Connectivity definition:
            1 = 6-connected in 3D / 4-connected in 2D
            2 = 18-connected in 3D / 8-connected in 2D
            3 = 26-connected in 3D (ignored for 2D)

    Returns
    -------
    np.ndarray
        Segmentation mask with small components removed.
    """
    if img.ndim != 3:
        raise ValueError(f"Expected a 3D image, got shape {img.shape}")

    if min_size < 1:
        raise ValueError("min_size must be >= 1")

    if from_slice and axis not in (0, 1, 2, -1, -2, -3):
        raise ValueError("axis must be one of 0, 1, 2, -1, -2, -3")

    result = (img > 0).astype(img.dtype, copy=True)

    if from_slice:
        axis = axis % 3
        structure = ndimage.generate_binary_structure(2, min(connectivity, 2))

        for i in range(result.shape[axis]):
            slice_img = np.take(result, i, axis=axis)

            labeled, num_features = ndimage.label(
                slice_img,
                structure=structure,
            )

            if num_features == 0:
                continue

            component_sizes = np.bincount(labeled.ravel())
            keep = component_sizes >= min_size
            keep[0] = False

            cleaned_slice = keep[labeled].astype(result.dtype)

            index = [slice(None)] * 3
            index[axis] = i
            result[tuple(index)] = cleaned_slice

    else:
        structure = ndimage.generate_binary_structure(3, connectivity)

        labeled, num_features = ndimage.label(
            result,
            structure=structure,
        )

        if num_features == 0:
            return result

        component_sizes = np.bincount(labeled.ravel())
        keep = component_sizes >= min_size
        keep[0] = False

        result = keep[labeled].astype(img.dtype)

    return result


def test():
    # Load a sample NIfTI image
    img_path = Path("./dataset/test/midline_label_0.nii.gz")
    img, affine = load_nifti_image(img_path)

    # Remove small islands from the image
    min_size = 100  # Minimum size of connected components to keep
    cleaned_img = remove_small_islands(img, min_size, from_slice=False, connectivity=1)

    cleaned_img = keep_largest_island(cleaned_img, from_slice=False, connectivity=1)

    # Save the cleaned image
    cleaned_img_nifti = nib.Nifti1Image(cleaned_img, affine)
    cleaned_img_path = Path("./dataset/test/cleaned_midline_label_0.nii.gz")
    nib.save(cleaned_img_nifti, cleaned_img_path)


if __name__ == "__main__":
    test()
