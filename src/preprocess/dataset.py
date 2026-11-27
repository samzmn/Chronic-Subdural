import os
from pathlib import Path
from typing import Tuple, List

import nibabel as nib
import numpy as np
from numpy.typing import NDArray

from crop import largest_component_crop_ct_and_label
from split import split_from_paths
from patch import extract_z_windows


def load_nifti(path: str) -> Tuple[nib.Nifti1Image, NDArray, NDArray]:
    nifti = nib.load(path)
    nifti: nib.Nifti1Image = nib.as_closest_canonical(nifti)
    return nifti, nifti.get_fdata(), nifti.affine

def create_autoencoder_dataset(dataset_dir: str | List[str], out_dir: str):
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
    dataset_dir : str | List[str]
        Path to the dataset directory(ies) containing patient subdirectories.
        
    out_dir : str
        Path to the output directory where the autoencoder dataset will be created along with the cropped dataset and the split dataset.
        
    Returns
    -------
    None
    """
    if isinstance(dataset_dir, str):
        raw_dataset_dirs = [dataset_dir]
    else:
        raw_dataset_dirs = dataset_dir
        
    # Create output directories
    autoencoder_dir = Path(out_dir) / "auto_dataset"
    autoencoder_dir.mkdir(parents=True, exist_ok=True)
    cropped_dir = Path(out_dir) / "cropped"
    cropped_dir.mkdir(parents=True, exist_ok=True)

    for raw_dataset_dir in raw_dataset_dirs:
        raw_dataset_dir = Path(raw_dataset_dir)
        for patient_id in raw_dataset_dir.iterdir():
            if not patient_id.is_dir():
                continue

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

    # split_train_test_valid(str(cropped_dir), str(splits_dir), autoencoder_ds=True,
    #                        train_ratio=0.85, test_ratio=0.1, valid_ratio=0.05)
    train_set, test_set, valid_set = split_from_paths(str(cropped_dir), 0.9, 0.05, 0.05)

    for key, data_set in {"train": train_set, "test": test_set, "valid": valid_set}.items():
        (autoencoder_dir / key).mkdir(parents=True, exist_ok=True)
        for patient_path in data_set:
            for modality_path in Path(patient_path).iterdir():
                for item in modality_path.iterdir():
                    if item.is_file():
                        brain_ct, brain_ct_data, brain_ct_affine = load_nifti(item)
                        z_space = brain_ct.header.get_zooms()[2]
                        windows, labels, center_indices = extract_z_windows(brain_ct_data, z_space, target_z_spacing=4.8, window_size=5, label=None, get_auto_encoder_label=True)

                        for i in range(windows.shape[0]):
                            window = windows[i]
                            label = labels[i]
                            center_z = center_indices[i]
                    
                            window_img = nib.Nifti1Image(window, brain_ct_affine, header=brain_ct.header.copy())
                            label_img = nib.Nifti1Image(label, brain_ct.affine, header=brain_ct.header.copy())

                            patient_id = str(patient_path.name).strip().split(" ")[0]
                            modality_id = str(modality_path.name).strip().split(" ")[0]
                            (autoencoder_dir / key / f"{patient_id}_{modality_id}").mkdir(parents=True, exist_ok=True)
                            nib.save(window_img, f"{str(autoencoder_dir / key)}/{patient_id}_{modality_id}/window_{i}_center_{center_z}.nii.gz")
                            nib.save(label_img, f"{str(autoencoder_dir / key)}/{patient_id}_{modality_id}/label_{i}_center_{center_z}.nii.gz")

                        print(f"patched and saved: {key}/{patient_id}_{modality_id}")


def create_segmentor_dataset(dataset_dir: str | List[str], out_dir: str, train_ratio=0.9, valid_ratio=0.05, test_ratio=0.05):
    """
    Create a dataset suitable for training the segmentor from the given raw dataset containing patients nifti files and their corresponding labels.
    patients raw nifti files are stored in the following structure:
    dataset_dir/
        patient_1/
            modality_1/
                brain.nii.gz
                label.nii.gz
                midline_label.nii.gz
            modality_2/
                brain.nii.gz
                label.nii.gz
                midline_label.nii.gz
        .
        .
        .
        
    Parameters
    ----------
    dataset_dir : str | List[str]
        Path(s) to the dataset directory containing patient subdirectories.
        
    out_dir : str
        Path to the output directory where the autoencoder dataset will be created along with the cropped dataset and the split dataset.
        
    Returns
    -------
    None
    """
    sum_ratio = train_ratio + valid_ratio + test_ratio
    train_ratio = train_ratio / sum_ratio
    valid_ratio = valid_ratio / sum_ratio
    test_ratio = test_ratio / sum_ratio

    if isinstance(dataset_dir, str):
        raw_dataset_dirs = [dataset_dir]
    else:
        raw_dataset_dirs = dataset_dir
        
    # Create output directories
    final_dir = Path(out_dir) / "seg_dataset"
    final_dir.mkdir(parents=True, exist_ok=True)
    cropped_dir = Path(out_dir) / "cropped"
    cropped_dir.mkdir(parents=True, exist_ok=True)

    for raw_dataset_dir in raw_dataset_dirs:
        raw_dataset_dir = Path(raw_dataset_dir)
        for patient_id in raw_dataset_dir.iterdir():
            if not patient_id.is_dir():
                continue

            for modality_dir in patient_id.iterdir():
                if not os.path.exists(modality_dir / "label.nii.gz"):
                    print("label doesn't exists for ", str(modality_dir.resolve()))
                    continue
                if os.path.exists(str(cropped_dir / patient_id.name / modality_dir.name / f"cropped_brain.nii.gz")):
                    continue
                
                brain_path = modality_dir / "brain.nii.gz"
                label_path = modality_dir / "label.nii.gz"
                ml_label_path = modality_dir / "midline_label.nii.gz"

                brain_ct, brain_ct_data, brain_ct_affine = load_nifti(brain_path)
                label, label_data, _ = load_nifti(label_path)
                ml_label, ml_label_data, _ = load_nifti(ml_label_path)

                cropped_ct, cropped_labels, new_affine, crop_box = largest_component_crop_ct_and_label(
                    brain_ct_data,
                    brain_ct_affine,
                    labels=(label_data, ml_label_data),
                    hu_up_threshold=100,
                    safe_margin=0
                )

                cropped_ct = nib.Nifti1Image(
                    cropped_ct,
                    new_affine,
                    header=brain_ct.header.copy(),
                    dtype=brain_ct.get_data_dtype()
                )

                cropped_label = nib.Nifti1Image(
                    cropped_labels[0],
                    new_affine,
                )

                cropped_ml_label = nib.Nifti1Image(
                    cropped_labels[1],
                    new_affine,
                )

                (cropped_dir / patient_id.name / modality_dir.name).mkdir(parents=True)
                nib.save(cropped_ct, str(cropped_dir / patient_id.name / modality_dir.name / f"cropped_brain.nii.gz"))
                nib.save(cropped_label, str(cropped_dir / patient_id.name / modality_dir.name / f"cropped_label.nii.gz"))
                nib.save(cropped_ml_label, str(cropped_dir / patient_id.name / modality_dir.name / f"cropped_midline_label.nii.gz"))

                print("cropped & saved in: ", str(cropped_dir / patient_id.name / modality_dir.name))

    train_set, test_set, valid_set = split_from_paths(str(cropped_dir), train_ratio, test_ratio, valid_ratio, seed=None)

    for key, data_set in {"train": train_set, "test": test_set, "valid": valid_set}.items():
        (final_dir / key).mkdir(parents=True, exist_ok=True)
        for patient_path in data_set:
            for modality_path in Path(patient_path).iterdir():

                brain_path = modality_path / "cropped_brain.nii.gz"
                label_path = modality_path / "cropped_label.nii.gz"
                ml_label_path = modality_path / "cropped_midline_label.nii.gz"

                brain_ct, brain_ct_data, brain_ct_affine = load_nifti(brain_path)
                label_nifti, label_data, _ = load_nifti(label_path)
                ml_label_nifti, ml_label_data, _ = load_nifti(ml_label_path)

                z_space = brain_ct.header.get_zooms()[2]
                windows, labels, ml_labels, center_indices = extract_z_windows(
                    brain_ct_data, z_space, target_z_spacing=4.8, window_size=5, label=label_data, midline_label=ml_label_data
                )

                for i in range(windows.shape[0]):
                    window = windows[i]
                    label = labels[i]
                    ml_label = ml_labels[i]
                    center_z = center_indices[i]
            
                    window_img = nib.Nifti1Image(window, brain_ct_affine, header=brain_ct.header.copy())
                    label_img = nib.Nifti1Image(label, brain_ct_affine)
                    ml_label_img = nib.Nifti1Image(ml_label, brain_ct_affine)

                    patient_id = str(patient_path.name).strip().split(" ")[0]
                    modality_id = str(modality_path.name).strip().split(" ")[0]
                    (final_dir / key / f"{patient_id}_{modality_id}").mkdir(parents=True, exist_ok=True)
                    nib.save(window_img, f"{str(final_dir / key)}/{patient_id}_{modality_id}/window_{i}_center_{center_z}.nii.gz")
                    nib.save(label_img, f"{str(final_dir / key)}/{patient_id}_{modality_id}/label_{i}_center_{center_z}.nii.gz")
                    nib.save(ml_label_img, f"{str(final_dir / key)}/{patient_id}_{modality_id}/midline_label_{i}_center_{center_z}.nii.gz")

                print(f"patched and saved: {key}/{patient_id}_{modality_id}")


def get_dataset_status(path: str):
    data_path = Path(path)
    for sample in data_path.iterdir():
        pass


def main():
    # create_autoencoder_dataset("./dataset/nifti-3", out_dir="./dataset")
    # create_autoencoder_dataset(["./dataset/nifti-1", "./dataset/nifti-2", "./dataset/nifti-3"], out_dir="./dataset")
    create_segmentor_dataset(
        [
            "./dataset/nifti-1", 
            "./dataset/nifti-2", 
            "./dataset/nifti-3", 
            "./dataset/nifti-4", 
            "./dataset/nifti-5",
            "./dataset/nifti-6",
            "./dataset/nifti-nl"
        ], 
        out_dir="./dataset"
    )


if __name__ == "__main__":
    main()
