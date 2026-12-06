from pathlib import Path
from datetime import datetime
import pandas as pd
import nibabel as nib
import numpy as np
import tqdm

def analize_label_voxel_volumes(dataset_dir: Path, out_dir: Path):
    from postprocess.mls import calculate_midline_shift_two_lines, plot_midline_shift_two_lines, keep_ml_with_ventricle_presented_axial_slices
    from postprocess.island import keep_largest_island, remove_small_islands

    out_csv_file = out_dir / "analized.csv"
    records = []
    for patient_dir in tqdm.tqdm(sorted(dataset_dir.iterdir())):
        if not patient_dir.is_dir():
            continue
        patient_id = patient_dir.name

        for scan_dir in sorted(patient_dir.iterdir()):
            if not scan_dir.is_dir():
                continue
            for file in scan_dir.iterdir():
                if not file.is_file():
                    continue
                elif "brain" in file.name:
                    continue
                elif "midline" in file.name:
                    ml_label_file = file
                else:
                    label_file = file
            label_nii = nib.load(label_file)
            ml_nii = nib.load(ml_label_file)
            label, affine = label_nii.get_fdata(), label_nii.affine
            ml = ml_nii.get_fdata()

            voxel_volume_mm3 = np.prod(label_nii.header.get_zooms()[:3]) / 1000

            # Calculate volumes for each label
            classes = {
                "Background": 0,
                "Brain": 1,
                "Hematom": 2,
                "LatralVentricles": 3,
                "Air": 4,
            }
            patient_dict = {
                "PatientID": patient_id,
                "ScanID": scan_dir.name,
            }
            for class_name, class_id in classes.items():
                volume = np.sum(
                    label == class_id
                ) * voxel_volume_mm3
                patient_dict[class_name] = volume

            patient_dict["HemBrainRatio"] = patient_dict["Hematom"] / patient_dict["Brain"] 
            patient_dict["VenBrainRatio"] = patient_dict["LatralVentricles"] / patient_dict["Brain"] 

            # Calculate midline shift
            sml_pred = keep_largest_island(ml[..., 0], connectivity=1)
            vml_pred = keep_largest_island(ml[..., 1], connectivity=1)
        
            sml_pred = keep_ml_with_ventricle_presented_axial_slices(sml_pred, label)
            vml_pred = keep_ml_with_ventricle_presented_axial_slices(vml_pred, label)

            mls = []
            for z in range(label.shape[2]):
                result = calculate_midline_shift_two_lines(sml_pred, vml_pred, affine, z)
                if result is not None:
                    mls.append(result['distance_mm'])
        
            if len(mls):
                mls = np.asarray(mls, dtype=np.float64)
                mls = mls[np.isfinite(mls)]

                if mls.size:
                    lower, upper = np.percentile(mls, (3, 97))
                    mls = mls[(mls >= lower) & (mls <= upper)]

                patient_dict["MeanMidlineShift"] = (
                    np.mean(mls) if mls.size else 0.
                )

            records.append(patient_dict)

    # Create DataFrame
    df = pd.DataFrame(records)
    if len(df) == 0:
        print("No brain.nii.gz files were found.")
        exit()
    # Sort for easier viewing
    df = df.sort_values(
        by=["PatientID", "ScanID"]
    ).reset_index(drop=True)

    # Save all scans
    df.to_csv(out_csv_file, index=False)


def create_csv_file(dataset_dir = Path(r"./dataset/nifti"), output_dir = Path(r"./dataset")):

    all_scans_csv = output_dir / "all_scans.csv"
    unlabeled_csv = output_dir / "unlabeled_scans.csv"
    
    # Scan Dataset
    records = []
    n_patients = 0

    for patient_dir in sorted(dataset_dir.iterdir()):

        if not patient_dir.is_dir():
            continue

        n_patients += 1

        patient_id = patient_dir.name

        for scan_dir in sorted(patient_dir.iterdir()):

            if not scan_dir.is_dir():
                continue

            brain_file = scan_dir / "brain.nii.gz"

            brain_exists = brain_file.exists()

            seg_file = scan_dir / "Segmentation.seg.nrrd"

            labeled = seg_file.exists()

            records.append({
                "PatientID": patient_id,
                "ScanID": scan_dir.name,
                "exported": brain_exists,
                "Labeled": labeled,
                "Status": "Labeled" if labeled else "Not",
                # "SegmentationPath": str(seg_file.resolve()) if labeled else "",
                "LastChecked": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })

    # Create DataFrame
    df = pd.DataFrame(records)

    if len(df) == 0:
        print("No brain.nii.gz files were found.")
        exit()

    # Sort for easier viewing
    df = df.sort_values(
        by=["PatientID", "ScanID"]
    ).reset_index(drop=True)

    # Save all scans
    df.to_csv(all_scans_csv, index=False)

    # Save only unlabeled scans
    unlabeled_df = df[df["Labeled"] == False].copy()
    unlabeled_df.to_csv(unlabeled_csv, index=False)

    # Statistics
    total = len(df)
    labeled = int(df["Labeled"].sum())
    unlabeled = total - labeled
    progress = 100 * labeled / total

    exported = int(df["exported"].sum())
    unexported = total - exported
    export_progress = 100 * exported / total

    print("=" * 50)
    print("Dataset Summary")
    print(f"Name                       {dataset_dir.name}")
    print(f"Total patients             {n_patients}")
    print(f"Total scans                {total}")
    print("=" * 50)
    print(f"exported dicoms            {exported}")
    print(f"unxported dicoms           {unexported}")
    print(f"exporting progress         {export_progress:.2f}%")
    print("=" * 50)
    print(f"Labeled scans              {labeled}")
    print(f"Unlabeled scans            {unlabeled}")
    print(f"Labeling Progress          {progress:.2f}%")
    print("=" * 50)
    print(f"Saved:")
    print(f"  {all_scans_csv}")
    print(f"  {unlabeled_csv}")
    print()
    return labeled, unlabeled, n_patients


if __name__ == "__main__":

    labeled1, unlabeled1, n_patients1 = create_csv_file(Path("./dataset/nifti-1"), Path("./dataset/nifti-1"))
    labeled2, unlabeled2, n_patients2 = create_csv_file(Path("./dataset/nifti-2"), Path("./dataset/nifti-2"))
    labeled3, unlabeled3, n_patients3 = create_csv_file(Path("./dataset/nifti-3"), Path("./dataset/nifti-3"))
    labeled4, unlabeled4, n_patients4 = create_csv_file(Path("./dataset/nifti-4"), Path("./dataset/nifti-4"))
    labeled5, unlabeled5, n_patients5 = create_csv_file(Path("./dataset/nifti-5"), Path("./dataset/nifti-5"))
    labeled6, unlabeled6, n_patients6 = create_csv_file(Path("./dataset/nifti-6"), Path("./dataset/nifti-6"))
    labeled_nl, unlabeled_nl, n_patients_nl = create_csv_file(Path("./dataset/nifti-nl"), Path("./dataset/nifti-nl"))

    total_labeled = labeled1 + labeled2 + labeled3 + labeled4 + labeled5 + labeled6 + labeled_nl
    total_unlabeled = unlabeled1 + unlabeled2 + unlabeled3 + unlabeled4 + unlabeled5 + unlabeled6 + unlabeled_nl
    total_n_patients = n_patients1 + n_patients2 + n_patients3 + n_patients4 + n_patients5 + n_patients6 + n_patients_nl
    print("Total patients: ", total_n_patients)
    print("Total modalities: ", total_labeled + total_unlabeled)
    print("Tolal labeled: ", total_labeled)
    print("Tolal unlabeled: ", total_unlabeled)
