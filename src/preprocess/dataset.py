import os
from pathlib import Path
from typing import Tuple

import nibabel as nib
from numpy.typing import NDArray

from crop import largest_component_crop_ct_and_label
from split import split_train_test_valid
from patch import extract_z_windows


def load_nifti(path: str) -> Tuple[nib.Nifti1Image, NDArray, NDArray]:
    nifti = nib.load(path)
    nifti: nib.Nifti1Image = nib.as_closest_canonical(nifti)
    return nifti, nifti.get_fdata(), nifti.affine

def create_autoencoder_dataset(dataset_dir: str, out_dir: str):
    """
    Create a dataset suitable for training an autoencoder from the given raw dataset containing patients nifti files.
    patients raw nifti files are stored in the following structure:
    dataset_dir/
        patient_1/
            modality_1/
                brain.nii.gz
            modality_2/
                brain.nii.gz
        .
        .
        .
        
    Parameters
    ----------
    dataset_dir : str
        Path to the dataset directory containing patient subdirectories.
        
    out_dir : str
        Path to the output directory where the autoencoder dataset will be created along with the cropped dataset and the split dataset.
        
    Returns
    -------
    None
    """
    raw_dataset_dir = Path(dataset_dir)
    # Create output directories
    autoencoder_dir = Path(out_dir) / "auto_dataset"
    autoencoder_dir.mkdir(parents=True, exist_ok=True)
    cropped_dir = Path(out_dir) / "auto_cropped_dataset"
    cropped_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = Path(out_dir) / "auto_split_dataset"
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    for patient_id in raw_dataset_dir.iterdir():
        for modality_dir in patient_id.iterdir():
            for item in modality_dir.iterdir():
                if os.path.exists(str(cropped_dir / patient_id.name / modality_dir.name / f"cropped_{item.name}")):
                    continue
                if item.is_file() and "brain.nii.gz" in str(item.name).lower():
                    brain_ct, brain_ct_data, brain_ct_affine = load_nifti(item)
                    cropped_ct, new_affine, crop_box = largest_component_crop_ct_and_label(
                        brain_ct_data,
                        brain_ct_affine,
                        label=None,
                        hu_up_threshold=100,
                        safe_margin=0
                    )
                    cropped_ct = nib.Nifti1Image(
                        cropped_ct,
                        new_affine,
                        header=brain_ct.header.copy(),
                        dtype=brain_ct.get_data_dtype()
                    )

                    (cropped_dir / patient_id.name / modality_dir.name).mkdir(parents=True)
                    nib.save(cropped_ct, str(cropped_dir / patient_id.name / modality_dir.name / f"cropped_{item.name}"))
                    print("cropped & saved: ", str(cropped_dir / patient_id.name / modality_dir.name / f"cropped_{item.name}"))

    split_train_test_valid(str(cropped_dir), str(splits_dir), autoencoder_ds=True,
                           train_ratio=0.85, test_ratio=0.1, valid_ratio=0.05)

    for split in splits_dir.iterdir():
        (autoencoder_dir / split.name).mkdir(parents=True, exist_ok=True)
        for item in split.iterdir():
            brain_ct, brain_ct_data, brain_ct_affine = load_nifti(item)
            z_space = brain_ct.header.get_zooms()[2]
            windows, labels, center_indices = extract_z_windows(brain_ct_data, z_space, target_z_spacing=4.8, window_size=5, label=None)
            item_name = str(item.name).strip().split("_")
            for i in range(windows.shape[0]):
                window = windows[i]
                label = labels[i]
                center_z = center_indices[i]
        
                window_img = nib.Nifti1Image(window, brain_ct_affine, header=brain_ct.header.copy())
                label_img = nib.Nifti1Image(label, brain_ct.affine, header=brain_ct.header.copy())

                (autoencoder_dir / split.name / f"{item_name[0]}_{item_name[1]}").mkdir(parents=True, exist_ok=True)
                nib.save(window_img, f"{str(autoencoder_dir / split.name)}/{item_name[0]}_{item_name[1]}/window_{i}_center_{center_z}.nii.gz")
                nib.save(label_img, f"{str(autoencoder_dir / split.name)}/{item_name[0]}_{item_name[1]}/label_{i}_center_{center_z}.nii.gz")
            print(f"patched and saved: {split.name}/{item_name[0]}_{item_name[1]}")


def main():
    create_autoencoder_dataset("./dataset/nifti", out_dir="./dataset")


if __name__ == "__main__":
    main()
