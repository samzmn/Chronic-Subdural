import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import nibabel as nib
from PIL import Image

from data.pipeline import get_inference_loader
from network.model import SwinResidualUNetDeepSegmentor
from postprocess.mls import calculate_midline_shift_two_lines, plot_midline_shift_two_lines, keep_ml_with_ventricle_presented_axial_slices
from postprocess.island import keep_largest_island, remove_small_islands
from utils.utils import AverageMeter
from inference_visualizer import visualize_3d


@torch.inference_mode()
def predict_volume(model: torch.nn.Module, loader: torch.utils.data.DataLoader, device, resize_shape):
    model.eval()

    predictions = []
    probability_maps = []
    mls_predictions = []
    mls_probability_maps = []

    for batch in loader:
        images = batch["image"].to(device)
        
        pad_width = np.array(batch["pad_width"])
        pad_width = np.transpose(pad_width, (2, 0, 1))
        pad_width = pad_width[0]

        logits, mls_logits = model(images)

        # Predictions
        pred = torch.argmax(logits, dim=1, keepdim=False)
        mls_pred = (mls_logits > 0.).float()

        # Probability maps
        probs = torch.softmax(logits, dim=1)
        mls_probs = torch.sigmoid(mls_logits)

        # Resize segmentation predictions and probabilities
        w, h = resize_shape
        target_wh = max(w, h)
        preds_resized = []
        probs_resized = []
        for image, prob in zip(pred, probs):
            image = Image.fromarray(image.cpu().numpy().astype(np.float32)).resize(
                (target_wh, target_wh),
                resample=Image.Resampling.NEAREST,
            )
            preds_resized.append(image)
        pred = np.stack([np.array(image) for image in preds_resized], axis=0)

        mls_preds = []
        for image in mls_pred:
            channels = []
            for channel in image:
                channel = Image.fromarray(channel.cpu().numpy().astype(np.float32)).resize(
                    (target_wh, target_wh),
                    resample=Image.Resampling.NEAREST,
                )
                channels.append(channel)
            channels = np.stack(channels, axis=0)
            mls_preds.append(channels)

        mls_pred = np.stack(mls_preds, axis=0)

        predictions.append(pred[..., pad_width[1][0]:pred.shape[1]-pad_width[1][1], pad_width[2][0]:pred.shape[2]-pad_width[2][1]]) # crop the 0 padds
        mls_predictions.append(mls_pred[..., pad_width[1][0]:mls_pred.shape[2]-pad_width[1][1], pad_width[2][0]:mls_pred.shape[3]-pad_width[2][1]]) # crop the 0 padds

    predictions = np.concatenate(predictions, axis=0)
    mls_predictions = np.concatenate(mls_predictions, axis=0)

    predictions = np.transpose(predictions, (1, 2, 0))
    mls_predictions = np.transpose(mls_predictions, (2, 3, 0, 1))

    return predictions, mls_predictions


def load_model(pretrained_dir: str, device, verbose=False) -> torch.nn.Module:
    if verbose:
        print(f"running on device: {device}")
    model = SwinResidualUNetDeepSegmentor(
            in_channels=5,
            n_classes=5, 
            base_channels=16,
            norm="instance",
        )

    model_dict = torch.load(
        os.path.join(pretrained_dir), 
        weights_only=False
    )
    model.load_state_dict(model_dict["state_dict"])
    if verbose:
        print("model weights loaded.")

    total_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print("Total parameters count ", total_params, "\n")
    
    model.to(device)
    return model


def calculate_mls(sml_pred, vml_pred, affine, verbose=False) -> float:
    mls = []
    for z in range(sml_pred.shape[2]):
        result = calculate_midline_shift_two_lines(sml_pred, vml_pred, affine, z)
        if result is not None:
            mls.append(result['distance_mm'])
            if verbose:
                print(f"Slice {z}: MLS = {result['distance_mm']:.2f} mm")

    if len(mls):
        mls = np.asarray(mls, dtype=np.float64)
        mls = mls[np.isfinite(mls)] # Remove invalid values

        if mls.size:
            lower, upper = np.percentile(mls, (3, 64))
            mls = mls[(mls >= lower) & (mls <= upper)]

        mean_mls = np.mean(mls) if mls.size else 0.
        if verbose:
            print(f"Mean MLS over {len(mls)} slices: {mean_mls:.2f} mm\n")
        return mean_mls
    else:
        return 0.


def calculate_label_volumes(label, voxel_volume_mm3=1000, verbose=False) -> Dict[str, float]:
    """
    parameters
    ----------
    label: predictions
    voxel_volume_mm3: 
        defaults to 1000 which is equal to voxel counts
    """
    # Calculate volumes for each label
    classes = {
        "Background": 0,
        "Brain": 1,
        "Hematom": 2,
        "LatralVentricles": 3,
        "Air": 4,
    }
    patient_dict = dict()
    for class_name, class_id in classes.items():
        volume = np.sum(
            label == class_id
        ) * voxel_volume_mm3 / 1000
        if verbose:
            unit = "voxels" if voxel_volume_mm3 == 1000 else "ml"
            print(
                f" Class {class_name}: "
                f"{volume:,} {unit}"
            )

        patient_dict[class_name] = volume

    patient_dict["HemBrainRatio"] = patient_dict["Hematom"] / patient_dict["Brain"] 
    patient_dict["VenBrainRatio"] = patient_dict["LatralVentricles"] / patient_dict["Brain"] 
    return patient_dict
    
def main(
    in_path,
    out_dir = None,
    visualize=True, save_out_files=True, verbose=True,
    model_name = "SwinResidualUNetDeepSegmentor",
    pretrained_dir = f"./runs/train/phase7/SwinResidualUNetDeepSegmentor/mls/0/model_epoch_10_val_loss_0.4912.pt",
    
    base_channels = 16,
    batch_size = 32, # number of batch size
    roi_x = 256, # roi size in x direction
    roi_y = 256, # roi size in y direction

    use_amp = False,
):
    np.set_printoptions(formatter={"float": "{: 0.3f}".format}, suppress=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(pretrained_dir=pretrained_dir, device=device, verbose=verbose)
    
    data_loader, metadata = get_inference_loader(in_path, roi_x=roi_x, roi_y=roi_y, batch_size=batch_size, num_workers=0)
    print("original shape: ", metadata["original_shape"])
    print("cropped shape: ", metadata["cropped_shape"])

    if model_name == "SwinResidualUNetDeepSegmentor":
        model = SwinResidualUNetDeepSegmentor(
            in_channels=5,
            n_classes=5, 
            base_channels=base_channels,
            norm="instance",
        )

    model_dict = torch.load(
        os.path.join(pretrained_dir), 
        weights_only=False
    )
    model.load_state_dict(model_dict["state_dict"])
    print("model weights loaded.")

    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters count", total_params)
    
    model.to(device)
    model.eval()

    predictions, mls_predictions = predict_volume(model, data_loader, device, (metadata["cropped_shape"][0], metadata["cropped_shape"][1]))

    sml_pred = keep_largest_island(mls_predictions[..., 0], connectivity=1)
    vml_pred = keep_largest_island(mls_predictions[..., 1], connectivity=1)

    sml_pred = keep_ml_with_ventricle_presented_axial_slices(sml_pred, predictions)
    vml_pred = keep_ml_with_ventricle_presented_axial_slices(vml_pred, predictions)

    mls_predictions = np.concatenate([sml_pred[..., np.newaxis], vml_pred[..., np.newaxis]], axis=-1)

    mean_mls = calculate_mls(sml_pred, vml_pred, metadata["cropped_affine"], verbose=verbose)
    patient_dict = calculate_label_volumes(predictions, verbose=verbose)

    if save_out_files and out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cropped_ct = nib.Nifti1Image(metadata["cropped_ct"], metadata["cropped_affine"], dtype=np.float64)
        label_img = nib.Nifti1Image(predictions, metadata["cropped_affine"], dtype=np.float64)
        ml_label_img = nib.Nifti1Image(mls_predictions, metadata["cropped_affine"], dtype=np.float64)
        ml_label_img.set_data_dtype(np.uint8)

        nib.save(cropped_ct, f"{str(out_dir)}/cropped_ct.nii.gz")
        nib.save(label_img, f"{str(out_dir)}/label_out.nii.gz")
        nib.save(ml_label_img, f"{str(out_dir)}/midline_label.nii.gz")

    if visualize:
        visualize_3d(
            metadata["cropped_ct"],
            predictions,
            mls_predictions,
            metadata["cropped_affine"],
            opacity=0.5,
            verbose=True
        )

def dataset_inference(
        dataset_dir: str | Path, 
        out_dir: str | Path,
        visualize=True, 
        save_out_files=True, 
        save_log=True, 
        verbose=False, 
        from_start_id: int=0,
        pretrained_dir="runs/train/phase8/SwinResidualUNetDeepSegmentor/mls/dice_sum/model_epoch_8_val_loss_124.9744.pt",
        label_filename="cropped_label.nii.gz",
        ml_label_filename="cropped_midline_label.nii.gz",
        reference_mls_csv: str | Path | None = None,
    ):
    import tqdm
    # import csv
    import pandas as pd
    from utils.utils import load_ground_truth_label
    from utils.metrics import calculate_multiclass_segmentation_metrics, calculate_mls_metrics, save_bland_altman_plot

    data_dir = Path(dataset_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # header = ["PatientID", "ScanID", "Background", "Brain", "Hematom", "LatralVentricles", "Air", "HemBrainRatio", "VenBrainRatio", "MeanMidlineShift"]
    # if save_log and from_start_id == 0:
    #     with open(f"{out_dir}/out.csv", "w") as f:
    #         csv_writer = csv.DictWriter(f, header)
    #         csv_writer.writeheader()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(pretrained_dir=pretrained_dir, device=device, verbose=verbose)

    # Load reference MLS measurements
    reference_mls = {}
    if reference_mls_csv is not None:
        reference_df = pd.read_csv(reference_mls_csv)
        required_columns = {
            "PatientID",
            "ScanID",
            "mean_midline_shift",
        }
        if not required_columns.issubset(reference_df.columns):
            raise ValueError(
                f"Reference MLS CSV must contain: {required_columns}"
            )
        reference_mls = {
            (str(row["PatientID"]), str(row["ScanID"])):
                float(row["mean_midline_shift"])
            for _, row in reference_df.iterrows()
            if pd.notna(row["mean_midline_shift"])
        }

    # Output files
    segmentation_csv = out_dir / "segmentation_metrics.csv"
    mls_cases_csv = out_dir / "mls_metrics_per_scan.csv"
    mls_summary_csv = out_dir / "mls_metrics_summary.csv"
    volume_csv = out_dir / "volumes_out.csv"

    if from_start_id == 0:
        for path in [
            segmentation_csv,
            mls_cases_csv,
            mls_summary_csv,
            volume_csv,
        ]:
            if path.exists():
                path.unlink()

    segmentation_records = []
    mls_records = []

    # Iterate through patients
    for patient_dir in tqdm.tqdm(sorted(data_dir.iterdir())):
        if not patient_dir.is_dir():
            continue
        patient_id = patient_dir.name
        if int(patient_id.split(" ")[0].split("(")[0]) < from_start_id:
            continue
        print(f"processing patient {patient_id}")
        for scan_dir in sorted(patient_dir.iterdir()):
            if not scan_dir.is_dir():
                continue
            for file in scan_dir.iterdir():
                if not file.is_file():
                    continue
                if "brain" in file.name:
                    ct_path = file
                    print(f"    scanning {scan_dir.name}")

            data_loader, metadata = get_inference_loader(str(ct_path), roi_x=256, roi_y=256, batch_size=64, num_workers=1)
            print("        original shape: ", metadata["original_shape"], "cropped shape: ", metadata["cropped_shape"])

            predictions, mls_predictions = predict_volume(model, data_loader, device, (metadata["cropped_shape"][0], metadata["cropped_shape"][1]))
            
            # Midline postprocessing
            sml_pred = keep_largest_island(mls_predictions[..., 0], connectivity=1)
            vml_pred = keep_largest_island(mls_predictions[..., 1], connectivity=1)
            sml_pred = keep_ml_with_ventricle_presented_axial_slices(sml_pred, predictions)
            vml_pred = keep_ml_with_ventricle_presented_axial_slices(vml_pred, predictions)
            mls_predictions = np.concatenate([sml_pred[..., np.newaxis], vml_pred[..., np.newaxis]], axis=-1)
            mean_mls = calculate_mls(sml_pred, vml_pred, metadata["cropped_affine"], verbose=verbose)
            
            # Volume calculation
            voxel_volume_mm3 = np.abs(np.linalg.det(metadata["cropped_affine"][:3, :3]))
            patient_dict = calculate_label_volumes(predictions, voxel_volume_mm3, verbose=verbose)

            label_path = scan_dir / label_filename
            ml_label_path = scan_dir / ml_label_filename
            if not label_path.exists() or not ml_label_path.exists() and save_log:
                if verbose:
                    print(f"    Ground-truth label not found: {label_path}")

            # Segmentation evaluation
            if label_path.exists() and save_log:
                try:
                    target = load_ground_truth_label(
                        label_path=label_path,
                        prediction_shape=predictions.shape,
                        prediction_affine=metadata["cropped_affine"],
                    )
                    segmentation_metrics = (
                        calculate_multiclass_segmentation_metrics(
                            prediction=predictions,
                            target=target,
                            affine=metadata["cropped_affine"],
                        )
                    )
                    segmentation_row = {
                        "PatientID": patient_id,
                        "ScanID": scan_dir.name,
                        **segmentation_metrics,
                    }
                    segmentation_records.append(segmentation_row)
                    if verbose:
                        print(
                            "        Foreground Dice:",
                            segmentation_metrics[
                                "ForegroundMacro_Dice"
                            ],
                        )
                except Exception as e:
                    print(
                        f"    Segmentation evaluation failed "
                        f"for {patient_id}/{scan_dir.name}: {e}"
                    )
                    
            # MLS evaluation
            scan_key = (str(patient_id), str(scan_dir.name))
            if scan_key in reference_mls and save_log:
                reference_value = reference_mls[scan_key]
                mls_records.append({
                    "PatientID": patient_id,
                    "ScanID": scan_dir.name,
                    "ReferenceMLS_mm": reference_value,
                    "PredictedMLS_mm": float(mean_mls),
                    "SignedError_mm": float(mean_mls - reference_value),
                    "AbsoluteError_mm": float(
                        abs(mean_mls - reference_value)
                    ),
                })
                
            if save_log:
                row = dict({"PatientID": patient_id, "ScanID": scan_dir.name})
                row.update(patient_dict)
                row["MeanMidlineShift"] = mean_mls

                # with open(f"{out_dir}/out.csv", "a") as f:
                #     writer = csv.DictWriter(f, header)
                #     writer.writerow(row)
                pd.DataFrame([row]).to_csv(
                    volume_csv,
                    mode="a",
                    header=not volume_csv.exists(),
                    index=False,
                )

            if visualize:
                visualize_3d(metadata["cropped_ct"], predictions, mls_predictions, metadata["cropped_affine"], opacity=0.1, verbose=verbose,
                             title=f"Patient {patient_id}-{scan_dir.name}\nMean-MLS = {mean_mls:.2f}")

            if save_out_files:
                cropped_ct = nib.Nifti1Image(metadata["cropped_ct"], metadata["cropped_affine"], dtype=np.float64)
                label_img = nib.Nifti1Image(predictions, metadata["cropped_affine"], dtype=np.float64)
                ml_label_img = nib.Nifti1Image(mls_predictions, metadata["cropped_affine"], dtype=np.float64)
                ml_label_img.set_data_dtype(np.uint8)

                save_dir = out_dir / patient_id / scan_dir.name
                save_dir.mkdir(parents=True, exist_ok=True)
                nib.save(cropped_ct, f"{str(save_dir)}/cropped_ct.nii.gz")
                nib.save(label_img, f"{str(save_dir)}/label_out.nii.gz")
                nib.save(ml_label_img, f"{str(save_dir)}/midline_label.nii.gz")

    # SAVE SEGMENTATION RESULTS
    if segmentation_records and save_log:
        segmentation_df = pd.DataFrame(segmentation_records)
        segmentation_df.to_csv(
            segmentation_csv,
            index=False,
        )
        print("\nSegmentation evaluation:")
        print(
            segmentation_df.filter(
                regex="ForegroundMacro"
            ).describe().T[
                ["mean", "std", "50%", "min", "max"]
            ]
        )

    # SAVE MLS RESULTS
    if mls_records and save_log:
        mls_df = pd.DataFrame(mls_records)
        # Per-scan metrics
        mls_df.to_csv(
            mls_cases_csv,
            index=False,
        )
        # Aggregate metrics
        summary, _ = calculate_mls_metrics(
            reference=mls_df["ReferenceMLS_mm"].to_numpy(),
            prediction=mls_df["PredictedMLS_mm"].to_numpy(),
        )
        pd.DataFrame([summary]).to_csv(
            mls_summary_csv,
            index=False,
        )

        # Bland-Altman plot
        save_bland_altman_plot(
            reference=mls_df["ReferenceMLS_mm"].to_numpy(),
            prediction=mls_df["PredictedMLS_mm"].to_numpy(),
            save_path=out_dir / "bland_altman.png",
        )

        print("\nMLS evaluation:")
        for key, value in summary.items():
            print(f"    {key}: {value}")

    elif reference_mls_csv is not None:

        print("\nNo matching reference MLS measurements found.")

    print("\nInference and evaluation completed.")
    print(f"Results saved in: {out_dir}")


if __name__ == "__main__":
    main("./dataset/test/brain.nii.gz", out_dir="./dataset/test", visualize=True, save_out_files=True, verbose=True,
         pretrained_dir="runs/train/phase8/SwinResidualUNetDeepSegmentor/mls/dice_sum/model_epoch_8_val_loss_124.9744.pt")
