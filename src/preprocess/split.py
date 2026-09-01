import os
from pathlib import Path
import shutil
import random


def split_train_test_valid(
        dataset_dir: str, 
        out_dir: str, 
        autoencoder_ds: bool, 
        train_ratio: float=0.8, 
        test_ratio: float=0.1, 
        valid_ratio: float=0.1, 
        seed=None,
    ) -> None:
    """
    Split the dataset into train, test, and validation sets.

    Parameters
    ----------
    dataset_dir : str
        Path to the dataset directory containing patient subdirectories.

    out_dir : str
        Path to the output directory where train, test, and valid directories will be created.

    train_ratio : float
        Ratio of the dataset to be used for training.

    test_ratio : float
        Ratio of the dataset to be used for testing.

    valid_ratio : float
        Ratio of the dataset to be used for validation.

    Returns
    -------
    None
    """
    # Ensure the ratios sum to 1
    assert train_ratio + test_ratio + valid_ratio == 1.0, "Ratios must sum to 1."

    # Create output directories
    train_dir = Path(out_dir) / "train"
    test_dir = Path(out_dir) / "test"
    valid_dir = Path(out_dir) / "valid"

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)

    # List all patient directories
    samples = []
    patient_dirs = [d for d in Path(dataset_dir).iterdir() if d.is_dir()]
    total_patients = len(patient_dirs)
    print(f"Total patients found: {total_patients}")

    for patient_dir in patient_dirs:
        modality_dirs = [d for d in patient_dir.iterdir() if d.is_dir()]
        samples.extend(modality_dirs)

    total_samples = len(samples)
    print(f"Total modality samples found: {total_samples}")

    # Shuffle the patient directories for randomness
    random.seed(seed)
    random.shuffle(samples)

    # Calculate split indices
    train_end = int(total_samples * train_ratio)
    test_end = train_end + int(total_samples * test_ratio)

    # Split the patient directories
    train_samples = samples[:train_end]
    test_samples = samples[train_end:test_end]
    valid_samples = samples[test_end:]
    print(f"Train samples: {len(train_samples)}, Test samples: {len(test_samples)}, Valid samples: {len(valid_samples)}")

    # Function to copy patient's modalities directories to the respective split directory
    def copy_modalities(samples, target_dir):
        for sample in samples:
            patient_id = str(sample.parent.name).strip().split(" ")[0]
            modality_id = str(sample.name).strip().split(" ")[0]
            for item in sample.iterdir():
                if item.is_file() and "brain.nii.gz" in str(item.name).lower():
                    shutil.copy2(item, target_dir / f"{patient_id}_{modality_id}_{item.name}")

    # Copy patients to their respective directories
    if autoencoder_ds:
        copy_modalities(train_samples, train_dir)
        copy_modalities(test_samples, test_dir)
        copy_modalities(valid_samples, valid_dir)


def test():
    dataset_dir = "./dataset/nifti"
    out_dir = "./dataset/splits"
    # shutil.rmtree(out_dir)
    split_train_test_valid(dataset_dir, out_dir, train_ratio=0.85, test_ratio=0.1, valid_ratio=0.05)


if __name__ == "__main__":
    test()
