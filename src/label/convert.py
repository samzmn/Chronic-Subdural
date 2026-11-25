from pathlib import Path
import numpy as np
import SimpleITK as sitk
import nibabel as nib
import re


# Configuration
SEGMENT_NAMES = {
    "strip": "strip",
    "brain": "brain",
    "hem": "hem",
    "v": "v",
    "s ml": "s ml",
    "v ml": "v ml",
    "air": "air",
}


# Utility functions

def normalize_name(name):
    """
    Normalize Slicer segment names so small differences in
    capitalization/spacing do not break the conversion.
    """
    name = str(name).strip().lower()

    # normalize whitespace
    name = re.sub(r"\s+", " ", name)

    return SEGMENT_NAMES.get(name, name)


def get_segment_metadata(seg_image):
    """
    Extract Slicer segment metadata.

    Returns:
        dict:
            {
                segment_id: {
                    "name": ...,
                    "label_value": ...,
                    "layer": ...
                }
            }
    """

    metadata = {}

    keys = seg_image.GetMetaDataKeys()

    segment_indices = set()

    for key in keys:
        match = re.match(r"Segment(\d+)_Name", key)
        if match:
            segment_indices.add(int(match.group(1)))

    for idx in sorted(segment_indices):

        name_key = f"Segment{idx}_Name"

        name = seg_image.GetMetaData(name_key)

        label_value = 1
        layer = 0

        label_key = f"Segment{idx}_LabelValue"
        layer_key = f"Segment{idx}_Layer"

        if label_key in keys:
            try:
                label_value = int(seg_image.GetMetaData(label_key))
            except ValueError:
                pass

        if layer_key in keys:
            try:
                layer = int(seg_image.GetMetaData(layer_key))
            except ValueError:
                pass

        metadata[idx] = {
            "name": normalize_name(name),
            "original_name": name,
            "label_value": label_value,
            "layer": layer,
        }

    return metadata


def find_ct_file(folder, segmentation_file):
    """
    Find a NIfTI CT file in the same folder as the segmentation.
    """

    candidates = []

    for pattern in ["*.nii.gz", "*.nii"]:
        candidates.extend(folder.glob(pattern))

    # Remove anything that might itself be an output
    candidates = [
        p for p in candidates
        if p.name not in {
            "label.nii.gz",
            "midline_label.nii.gz",
        }
    ]

    if not candidates:
        return None

    # Prefer filenames containing brain
    ct_candidates = [
        p for p in candidates
        if "brain" in p.name.lower()
    ]

    if ct_candidates:
        return ct_candidates[0]

    # Otherwise assume there is only one NIfTI
    if len(candidates) == 1:
        return candidates[0]

    print(f"WARNING: Multiple NIfTI files found in {folder}")
    print("Candidates:")

    for p in candidates:
        print(f"    {p}")

    return candidates[0]


# Read Slicer segmentation

def load_slicer_segmentation(seg_path, verbose:bool = False):
    """
    Read a Slicer .seg.nrrd.

    Returns:
        image
        numpy array
        metadata
    """

    seg_image = sitk.ReadImage(str(seg_path))

    metadata = get_segment_metadata(seg_image)

    array = sitk.GetArrayFromImage(seg_image)

    if verbose:
        print("\nSegmentation:")
        print(f"  file       : {seg_path}")
        print(f"  dimensions : {seg_image.GetSize()}")
        print(f"  array shape: {array.shape}")

        print("\nSegments found:")

        for idx, info in metadata.items():
            print(
                f"  Segment {idx}: "
                f"{info['original_name']} | "
                f"label={info['label_value']} | "
                f"layer={info['layer']}"
            )

    return seg_image, array, metadata


# Extract individual segments

def extract_segments(seg_array, metadata):
    """
    Extract binary masks for each segment.

    Supports:
        3D labelmap
        4D Slicer segmentation representation

    Returns:
        dictionary:
            {
                "brain": binary numpy array,
                "hematom": binary numpy array,
                ...
            }
    """

    segment_masks = {}

    # Case 1: 3D labelmap
    if seg_array.ndim == 3:

        for idx, info in metadata.items():

            name = info["name"]
            label_value = info["label_value"]

            mask = seg_array == label_value

            segment_masks[name] = mask

    # Case 2: 4D image
    #
    # SimpleITK/GetArrayFromImage typically gives:
    #
    #     [component, z, y, x]
    #

    elif seg_array.ndim == 4:

        for idx, info in metadata.items():

            name = info["name"]
            label_value = info["label_value"]
            layer = info["layer"]

            # Slicer layers normally correspond to the first
            # dimension of the 4D representation.
            if layer >= seg_array.shape[0]:
                print(
                    f"WARNING: Layer {layer} for segment "
                    f"{name} is outside array dimensions."
                )
                continue

            layer_array = seg_array[..., layer]

            mask = layer_array == label_value

            # If the stored representation is binary rather
            # than label-valued, accept nonzero voxels.
            # if label_value == 1:
            #     mask = layer_array > 0

            segment_masks[name] = mask
            # if name in segment_masks:
            #     # Useful if the same segment name occurs twice.
            #     segment_masks[name] |= mask
            # else:
            #     segment_masks[name] = mask

    else:
        raise ValueError(
            f"Unsupported segmentation dimensions: "
            f"{seg_array.shape}"
        )

    return segment_masks


# Geometry matching

def resample_segmentation_to_ct(
    seg_image,
    ct_image,
):
    """
    Resample segmentation to exactly the CT geometry.

    Nearest-neighbor interpolation is mandatory for labels.
    """

    same_geometry = (
        seg_image.GetSize() == ct_image.GetSize()
        and np.allclose(
            np.array(seg_image.GetSpacing()),
            np.array(ct_image.GetSpacing()),
            atol=1e-5,
        )
        and np.allclose(
            np.array(seg_image.GetOrigin()),
            np.array(ct_image.GetOrigin()),
            atol=1e-4,
        )
        and np.allclose(
            np.array(seg_image.GetDirection()),
            np.array(ct_image.GetDirection()),
            atol=1e-5,
        )
    )

    if same_geometry:
        return seg_image

    print("  Segmentation geometry differs from CT.")
    print("  Resampling segmentation to CT geometry...")

    resampled = sitk.Resample(
        seg_image,
        ct_image,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        seg_image.GetPixelID(),
    )

    return resampled


# Main conversion

def convert_segmentation(
    seg_path,
    ct_path,
    output_label_path,
    output_midline_path,
    verbose=False,
):
    """
    Convert one Slicer segmentation to:

    1. label.nii.gz
       background = 0
       brain      = 1
       hematoma   = 2
       ventricles = 3
       air        = 4

    2. midline_label.nii.gz
       channel 0:
           skull midline      = 1
           background         = 0

       channel 1:
           ventricular midline = 1
           background          = 0
    """

    if verbose:
        print("\n" + "=" * 70)
        print(f"Processing: {seg_path}")
        print("=" * 70)

    # Read CT
    ct_image = sitk.ReadImage(str(ct_path))

    if verbose:
        print(f"CT size: {ct_image.GetSize()}")

    # Read segmentation
    seg_image, seg_array, metadata = load_slicer_segmentation(seg_path, verbose)

    # Geometry

    if (
        seg_image.GetSize() != ct_image.GetSize()
        or not np.allclose(
            seg_image.GetSpacing(),
            ct_image.GetSpacing(),
            atol=1e-5,
        )
        or not np.allclose(
            seg_image.GetOrigin(),
            ct_image.GetOrigin(),
            atol=1e-4,
        )
        or not np.allclose(
            seg_image.GetDirection(),
            ct_image.GetDirection(),
            atol=1e-5,
        )
    ):

        seg_image = resample_segmentation_to_ct(
            seg_image,
            ct_image,
        )

        seg_array = sitk.GetArrayFromImage(seg_image)

    # Extract individual structures

    masks = extract_segments(
        seg_array,
        metadata,
    )

    if verbose:
        print("\nExtracted segments:")
        for name, mask in masks.items():
            print(
                f"  {name:25s}: "
                f"{mask.sum():,} voxels"
            )

    # Verify expected structures

    required = [
        "brain",
        "hem",
        "v",
        "s ml",
        "v ml",
        "air",
    ]

    for name in required:

        if name not in masks:

            print(
                f"WARNING: Segment '{name}' "
                f"was not found."
            )

            # Create empty mask rather than crashing
            masks[name] = np.zeros(
                ct_image.GetSize()[::-1],
                dtype=bool,
            )

    # ========================================================
    # LABEL 1
    #
    # background = 0
    # brain      = 1
    # hematoma   = 2
    # ventricles = 3
    # air        = 4
    # ========================================================

    ct_size = ct_image.GetSize()
    shape_zyx = ct_size[::-1]

    label = np.zeros(
        shape_zyx,
        dtype=np.uint8,
    )

    # Order is important if structures overlap.
    #
    # We explicitly assign the desired semantic labels.
    #

    label[masks["brain"]] = 1
    label[masks["hem"]] = 2
    label[masks["v"]] = 3
    label[masks["air"]] = 4

    # --------------------------------------------------------
    # Check overlaps between semantic labels
    # --------------------------------------------------------

    overlap_brain_hematoma = (
        masks["brain"] & masks["hem"]
    ).sum()

    overlap_brain_ventricles = (
        masks["brain"] & masks["v"]
    ).sum()

    overlap_hematoma_ventricles = (
        masks["hem"] & masks["v"]
    ).sum()

    if verbose and overlap_brain_hematoma:
        print(
            f"WARNING: brain/hematoma overlap: "
            f"{overlap_brain_hematoma:,}"
        )

    if verbose and overlap_brain_ventricles:
        print(
            f"WARNING: brain/ventricles overlap: "
            f"{overlap_brain_ventricles:,}"
        )

    if verbose and overlap_hematoma_ventricles:
        print(
            f"WARNING: hematoma/ventricles overlap: "
            f"{overlap_hematoma_ventricles:,}"
        )

    # Save first label
    label_img = sitk.GetImageFromArray(label)

    label_img.CopyInformation(ct_image)

    label_img = sitk.Cast(
        label_img,
        sitk.sitkUInt8,
    )

    sitk.WriteImage(
        label_img,
        str(output_label_path),
        useCompression=True,
    )

    if verbose:
        print(f"\nSaved:")
        print(f"  {output_label_path}")

    # ========================================================
    # LABEL 2
    #
    # This is a TWO-CHANNEL NIfTI.
    #
    # channel 0:
    #     skull midline = 1
    #
    # channel 1:
    #     ventricular midline = 1
    #
    # They can overlap because they are separate channels.
    # ========================================================

    midline = np.zeros(
        (2,) + shape_zyx,
        dtype=np.uint8,
    )

    midline[0][masks["s ml"]] = 1
    midline[1][masks["v ml"]] = 1

    # --------------------------------------------------------
    # SimpleITK vector image
    #
    # NIfTI vector images are somewhat inconsistently handled
    # across software, so use nibabel for the final 4D NIfTI.
    # --------------------------------------------------------

    # Convert CT geometry into an affine.
    #
    # SimpleITK uses:
    #     physical = origin + direction * index * spacing
    #
    # Nibabel expects an affine mapping voxel indices to
    # RAS physical coordinates.
    #

    spacing = np.array(ct_image.GetSpacing())
    origin = np.array(ct_image.GetOrigin())
    direction = np.array(
        ct_image.GetDirection()
    ).reshape(3, 3)

    affine = np.eye(4)

    affine[:3, :3] = direction @ np.diag(spacing)
    affine[:3, 3] = origin

    # Our numpy arrays are Z,Y,X.
    #
    # Nibabel expects X,Y,Z.
    #
    # midline:
    #     (2, Z, Y, X)
    #
    # ->  (X, Y, Z, 2)
    #

    midline_xyzc = np.transpose(
        midline,
        (3, 2, 1, 0),
    )

    # --------------------------------------------------------
    # Important:
    #
    # SimpleITK's physical coordinate system and nibabel's
    # NIfTI convention differ in handedness.
    #
    # Use the CT NIfTI affine directly when possible.
    # --------------------------------------------------------

    ct_nifti = nib.load(str(ct_path))

    ct_affine = ct_nifti.affine

    midline_nifti = nib.Nifti1Image(
        midline_xyzc,
        ct_affine,
        header=ct_nifti.header.copy(),
    )

    # Set datatype explicitly
    midline_nifti.set_data_dtype(np.uint8)

    nib.save(
        midline_nifti,
        str(output_midline_path),
    )

    if verbose:
        print(
            f"  {output_midline_path}"
        )

        print("\nConversion complete.")


# ============================================================
# Dataset-wide processing
# ============================================================

def process_dataset(
    dataset_root,
    segmentation_filename="Segmentation.seg.nrrd",
    label_filename="label.nii.gz",
    midline_filename="midline_label.nii.gz",
    verbose=False,
):
    """
    Recursively search the entire dataset.

    Every directory containing Segmentation.seg.nrrd
    is treated as one CT case.
    """

    dataset_root = Path(dataset_root)

    segmentation_files = list(
        dataset_root.rglob(segmentation_filename)
    )

    print(
        f"Found {len(segmentation_files)} "
        f"segmentation files."
    )

    if not segmentation_files:
        print("No segmentation files found.")
        return

    successful = 0
    failed = 0

    for seg_path in segmentation_files:

        folder = seg_path.parent

        print("\n")
        # print("#" * 80)
        print(f"CASE: {folder}")
        # print("#" * 80)

        # Find CT
        ct_path = find_ct_file(
            folder,
            seg_path,
        )

        if ct_path is None:

            print(
                f"ERROR: No NIfTI CT found in {folder}"
            )

            failed += 1
            continue

        if verbose:
            print(f"CT: {ct_path.name}")

        # Output paths
        output_label_path = (
            folder / label_filename
        )

        output_midline_path = (
            folder / midline_filename
        )

        # Convert
        try:
            
            convert_segmentation(
                seg_path=seg_path,
                ct_path=ct_path,
                output_label_path=output_label_path,
                output_midline_path=output_midline_path,
                verbose=verbose
            )

            successful += 1

        except Exception as e:

            print(
                f"\nERROR processing {seg_path}"
            )

            print(
                f"{type(e).__name__}: {e}"
            )

            failed += 1

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("DATASET CONVERSION SUMMARY")
    print("=" * 80)

    print(f"Total cases : {len(segmentation_files)}")
    print(f"Successful  : {successful}")
    print(f"Failed      : {failed}")


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":

    dataset_root = r"./dataset/nifti-1"
    dataset_root = r"./dataset/nifti-2"
    dataset_root = r"./dataset/nifti-3"
    dataset_root = r"./dataset/nifti-4"
    dataset_root = r"./dataset/nifti-5"
    dataset_root = r"./dataset/nifti-6"
    # dataset_root = r"./dataset/nifti-nl"

    process_dataset(
        dataset_root=dataset_root,
        segmentation_filename="Segmentation.seg.nrrd",
        label_filename="label.nii.gz",
        midline_filename="midline_label.nii.gz",
        verbose=False
    )
