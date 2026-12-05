from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy import ndimage
from scipy.stats import pearsonr, spearmanr


from utils.losses import SSIMLoss


class DiceMetric:
    def __init__(
        self,
        include_background: bool = True,
        reduction: str = "mean",
        ignore_empty: bool = True,
        num_classes: int | None = None,
    ):
        self.include_background = include_background
        self.reduction = reduction
        self.ignore_empty = ignore_empty
        self.num_classes = num_classes

        self.reset()

    def reset(self):
        self._buffer = []

    @torch.no_grad()
    def update(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
    ):
        """
        Parameters
        ----------
        y_pred
            Either:
                (B,C,H,W[,D]) one-hot prediction
                (B,1,H,W[,D]) label map

        y
            Either:
                (B,C,H,W[,D]) one-hot labels
                (B,1,H,W[,D]) label map
        """

        if y_pred.ndim < 4:
            raise ValueError("Expected BCHW or BCHWD tensor.")

        # -------------------------------------------------------
        # Convert label maps -> one-hot
        # -------------------------------------------------------

        if y_pred.shape[1] == 1:
            n_classes = self.num_classes
            if n_classes is None:
                raise ValueError("num_classes must be provided for label maps.")

            y_pred = (
                F.one_hot(y_pred.squeeze(1).long(), n_classes)
                .permute(0, -1, *range(1, y_pred.ndim - 1))
                .float()
            )

        if y.shape[1] == 1:
            n_classes = self.num_classes or y_pred.shape[1]
            if y.shape[1] != n_classes:
                y = (
                    F.one_hot(y.squeeze(1).long(), n_classes)
                    .permute(0, -1, *range(1, y.ndim - 1))
                    .float()
                )

        if not self.include_background:
            y_pred = y_pred[:, 1:]
            y = y[:, 1:]

        spatial_dims = tuple(range(2, y.ndim))

        intersection = (y_pred * y).sum(dim=spatial_dims)

        pred_sum = y_pred.sum(dim=spatial_dims)
        target_sum = y.sum(dim=spatial_dims)

        denominator = pred_sum + target_sum

        dice = (2.0 * intersection) / denominator.clamp_min(1e-8)

        if self.ignore_empty:
            empty = target_sum == 0
            dice[empty] = torch.nan
        else:
            empty = target_sum == 0
            dice[empty] = (pred_sum[empty] == 0).float()

        self._buffer.append(dice.cpu())

    @torch.no_grad()
    def aggregate(self):

        if len(self._buffer) == 0:
            raise RuntimeError("No samples have been added.")

        scores = torch.cat(self._buffer, dim=0)

        if self.reduction == "none":
            return scores

        if self.reduction == "mean_batch":
            return torch.nanmean(scores, dim=0)

        if self.reduction == "mean":
            return torch.nanmean(scores)

        raise ValueError(f"Unknown reduction '{self.reduction}'")


class SSIMMetric(nn.Module):
    """
    Non-gradient SSIM metric.

    Returns SSIM rather than 1 - SSIM.
    """

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        data_range: float = 1.0,
        dynamic_data_range: bool = False,
        K1: float = 0.01,
        K2: float = 0.03,
        gaussian: bool = True,
        reduction: str = "mean",
        normalize_covariance: bool = False,
        nonnegative: bool = False,
        padding: str = "same",
    ):
        super().__init__()

        self.ssim = SSIMLoss(
            window_size=window_size,
            sigma=sigma,
            data_range=data_range,
            dynamic_data_range=dynamic_data_range,
            K1=K1,
            K2=K2,
            gaussian=gaussian,
            reduction=reduction,
            normalize_covariance=normalize_covariance,
            nonnegative=nonnegative,
            padding=padding,
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:

        loss = self.ssim(x, y)

        return 1.0 - loss


@torch.no_grad()
def psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    eps: float = 1e-12,
) -> torch.Tensor:

    if prediction.shape != target.shape:
        raise ValueError(
            "prediction and target must have "
            "the same shape."
        )

    mse = torch.mean(
        (prediction.float() - target.float()) ** 2,
        dim=(1, 2, 3),
    )

    psnr_value = 10.0 * torch.log10(
        (data_range ** 2) /
        torch.clamp(mse, min=eps)
    )

    return psnr_value.mean()


class PSNRMetric:
    """
    Peak Signal-to-Noise Ratio metric for [B, C, H, W] images.

    PSNR:
        10 * log10(data_range^2 / MSE)

    If dynamic_data_range=True, data_range is calculated
    independently for each sample from the target.
    """

    def __init__(
        self,
        data_range: float = 1.0,
        dynamic_data_range: bool = False,
        eps: float = 1e-8,
        reduction: str = "mean",
    ):
        if data_range <= 0:
            raise ValueError("data_range must be > 0.")

        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(
                "reduction must be 'mean', 'sum', or 'none'."
            )

        self.data_range = data_range
        self.dynamic_data_range = dynamic_data_range
        self.eps = eps
        self.reduction = reduction

    def __call__(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ):

        if prediction.shape != target.shape:
            raise ValueError(
                "prediction and target must have the same shape."
            )

        if prediction.ndim != 4:
            raise ValueError(
                "Expected [B, C, H, W]."
            )

        prediction = prediction.float()
        target = target.float()

        # MSE for each image independently.
        mse = torch.mean(
            (prediction - target) ** 2,
            dim=(1, 2, 3),
        )

        if self.dynamic_data_range:

            target_max = target.amax(
                dim=(1, 2, 3),
            )

            target_min = target.amin(
                dim=(1, 2, 3),
            )

            data_range = (
                target_max - target_min
            ).clamp_min(self.eps)

        else:
            data_range = target.new_tensor(
                self.data_range
            )

        # Avoid log10(0) for perfect reconstruction.
        mse = mse.clamp_min(self.eps)

        psnr = 10.0 * torch.log10(
            (data_range ** 2) / mse
        )

        if self.reduction == "none":
            return psnr

        if self.reduction == "sum":
            return psnr.sum()

        return psnr.mean()


def calculate_binary_segmentation_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    spacing: tuple[float, float, float],
    epsilon: float = 1e-8,
) -> dict:
    """
    Calculate binary segmentation metrics for one class.

    Both prediction and target must be 3D binary arrays.

    HD95 and ASSD are calculated in physical millimeters.
    Surface distances are undefined when either mask is empty.
    RVE is undefined when the reference volume is zero.
    """

    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)

    if prediction.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: {prediction.shape} vs {target.shape}"
        )

    tp = np.count_nonzero(prediction & target)
    fp = np.count_nonzero(prediction & ~target)
    fn = np.count_nonzero(~prediction & target)
    tn = np.count_nonzero(~prediction & ~target)

    pred_volume = np.count_nonzero(prediction)
    target_volume = np.count_nonzero(target)

    # Overlap metrics
    dice = (
        2.0 * tp / (2.0 * tp + fp + fn + epsilon)
        if pred_volume + target_volume > 0
        else 1.0
    )

    iou = (
        tp / (tp + fp + fn + epsilon)
        if pred_volume + target_volume > 0
        else 1.0
    )

    # Classification metrics
    sensitivity = (
        tp / (tp + fn)
        if tp + fn > 0
        else np.nan
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else np.nan
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else np.nan
    )

    # Relative volume error
    rve = (
        100.0 * (pred_volume - target_volume) / target_volume
        if target_volume > 0
        else np.nan
    )

    # Surface distance metrics
    hd95 = np.nan
    assd = np.nan

    if pred_volume > 0 and target_volume > 0:

        structure = ndimage.generate_binary_structure(3, 1)

        pred_surface = prediction & ~ndimage.binary_erosion(
            prediction,
            structure=structure,
            border_value=0,
        )

        target_surface = target & ~ndimage.binary_erosion(
            target,
            structure=structure,
            border_value=0,
        )

        # Distance from every voxel to the opposite surface
        distance_to_target = ndimage.distance_transform_edt(
            ~target_surface,
            sampling=spacing,
        )

        distance_to_prediction = ndimage.distance_transform_edt(
            ~pred_surface,
            sampling=spacing,
        )

        distances_pred_to_target = distance_to_target[pred_surface]
        distances_target_to_pred = distance_to_prediction[target_surface]

        all_distances = np.concatenate([
            distances_pred_to_target,
            distances_target_to_pred,
        ])

        hd95 = float(np.percentile(all_distances, 95))

        assd = float(
            (
                distances_pred_to_target.sum()
                + distances_target_to_pred.sum()
            ) / len(all_distances)
        )

    return {
        "Dice": float(dice),
        "IoU": float(iou),
        "Sensitivity": float(sensitivity),
        "Precision": float(precision),
        "Specificity": float(specificity),
        "HD95_mm": float(hd95),
        "ASSD_mm": float(assd),
        "RVE_percent": float(rve),
    }


def calculate_multiclass_segmentation_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    affine: np.ndarray,
) -> dict:
    """
    Calculate one-vs-rest segmentation metrics for all classes.

    Parameters
    ----------
    prediction : np.ndarray
        Predicted 3D integer label volume.

    target : np.ndarray
        Ground-truth 3D integer label volume.

    affine : np.ndarray
        4x4 NIfTI affine matrix.

    Returns
    -------
    dict
        Flattened dictionary containing per-class metrics and
        foreground macro-average metrics.
    """

    prediction = np.asarray(prediction)
    target = np.asarray(target)

    if prediction.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: prediction={prediction.shape}, "
            f"target={target.shape}"
        )

    # Physical voxel spacing
    spacing = tuple(
        np.linalg.norm(affine[:3, i])
        for i in range(3)
    )

    if not np.all(np.isfinite(spacing)) or np.any(np.array(spacing) <= 0):
        raise ValueError(f"Invalid voxel spacing: {spacing}")

    results = {}

    metric_names = [
        "Dice",
        "IoU",
        "Sensitivity",
        "Precision",
        "Specificity",
        "HD95_mm",
        "ASSD_mm",
        "RVE_percent",
    ]

    class_names = {
        0: "Background",
        1: "Brain",
        2: "Hematoma",
        3: "LateralVentricles",
        4: "Air",
    }

    for class_id, class_name in class_names.items():

        pred_binary = prediction == class_id
        target_binary = target == class_id

        metrics = calculate_binary_segmentation_metrics(
            prediction=pred_binary,
            target=target_binary,
            spacing=spacing,
        )

        for metric_name, value in metrics.items():
            results[f"{class_name}_{metric_name}"] = value

    # Foreground macro-average (exclude background)
    foreground_classes = list(class_names.values())[1:]

    for metric_name in metric_names:

        values = [
            results[f"{class_name}_{metric_name}"]
            for class_name in foreground_classes
        ]

        results[f"ForegroundMacro_{metric_name}"] = (
            float(np.nanmean(values))
            if np.any(np.isfinite(values))
            else np.nan
        )

    return results


def calculate_icc_2_1(
    reference: np.ndarray,
    prediction: np.ndarray,
) -> float:
    """
    Calculate ICC(2,1): two-way random-effects,
    absolute-agreement, single-measure intraclass correlation.

    Rows: patients
    Columns: reference and prediction
    """

    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    valid = np.isfinite(reference) & np.isfinite(prediction)

    data = np.column_stack([
        reference[valid],
        prediction[valid],
    ])

    n, k = data.shape

    if n < 2:
        return np.nan

    grand_mean = data.mean()

    row_means = data.mean(axis=1)
    column_means = data.mean(axis=0)

    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_columns = n * np.sum((column_means - grand_mean) ** 2)

    ss_total = np.sum((data - grand_mean) ** 2)

    ss_error = ss_total - ss_rows - ss_columns

    ms_rows = ss_rows / (n - 1)
    ms_columns = ss_columns / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    denominator = (
        ms_rows
        + (k - 1) * ms_error
        + k * (ms_columns - ms_error) / n
    )

    if np.isclose(denominator, 0):
        return np.nan

    return float((ms_rows - ms_error) / denominator)


def calculate_mls_metrics(
    reference: np.ndarray,
    prediction: np.ndarray,
) -> tuple[dict, pd.DataFrame]:
    """
    Calculate MLS measurement errors and agreement statistics.

    Returns
    -------
    summary : dict
        Aggregate MLS metrics.

    per_scan : pd.DataFrame
        Individual scan-level measurements and errors.
    """

    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    if reference.shape != prediction.shape:
        raise ValueError("Reference and prediction shapes differ.")

    valid = np.isfinite(reference) & np.isfinite(prediction)

    reference = reference[valid]
    prediction = prediction[valid]

    if len(reference) == 0:
        raise ValueError("No valid MLS measurements.")

    signed_error = prediction - reference
    absolute_error = np.abs(signed_error)

    summary = {
        "N": len(reference),

        "MAE_mm": float(np.mean(absolute_error)),

        "RMSE_mm": float(np.sqrt(np.mean(signed_error ** 2))),

        "MedianAbsoluteError_mm": float(np.median(absolute_error)),

        "MeanSignedError_mm": float(np.mean(signed_error)),

        "SD_SignedError_mm": float(
            np.std(signed_error, ddof=1)
        ) if len(signed_error) > 1 else np.nan,

        "Pearson_r": np.nan,
        "Pearson_p": np.nan,

        "Spearman_rho": np.nan,
        "Spearman_p": np.nan,

        "ICC_2_1": calculate_icc_2_1(
            reference,
            prediction,
        ),

        "BlandAltman_Bias_mm": float(np.mean(signed_error)),

        "BlandAltman_Lower95_mm": np.nan,
        "BlandAltman_Upper95_mm": np.nan,
    }

    # Correlation requires at least two observations
    if len(reference) >= 2:

        if np.std(reference) > 0 and np.std(prediction) > 0:

            pearson_result = pearsonr(reference, prediction)

            summary["Pearson_r"] = float(pearson_result.statistic)
            summary["Pearson_p"] = float(pearson_result.pvalue)

            spearman_result = spearmanr(reference, prediction)

            summary["Spearman_rho"] = float(spearman_result.statistic)
            summary["Spearman_p"] = float(spearman_result.pvalue)

    # Bland-Altman limits of agreement
    if len(signed_error) >= 2:

        sd_error = np.std(signed_error, ddof=1)
        bias = np.mean(signed_error)

        summary["BlandAltman_Lower95_mm"] = float(
            bias - 1.96 * sd_error
        )

        summary["BlandAltman_Upper95_mm"] = float(
            bias + 1.96 * sd_error
        )

    per_scan = pd.DataFrame({
        "ReferenceMLS_mm": reference,
        "PredictedMLS_mm": prediction,
        "SignedError_mm": signed_error,
        "AbsoluteError_mm": absolute_error,
    })

    return summary, per_scan


def save_bland_altman_plot(
    reference: np.ndarray,
    prediction: np.ndarray,
    save_path: str | Path,
):
    """
    Generate and save a Bland-Altman agreement plot.
    """

    import matplotlib.pyplot as plt

    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    valid = np.isfinite(reference) & np.isfinite(prediction)

    reference = reference[valid]
    prediction = prediction[valid]

    difference = prediction - reference
    mean_measurement = (prediction + reference) / 2

    bias = np.mean(difference)

    sd = np.std(difference, ddof=1) if len(difference) > 1 else np.nan

    lower = bias - 1.96 * sd
    upper = bias + 1.96 * sd

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        mean_measurement,
        difference,
        alpha=0.7,
    )

    ax.axhline(bias, linestyle="-", label=f"Bias: {bias:.2f} mm")
    ax.axhline(lower, linestyle="--", label=f"Lower LoA: {lower:.2f} mm")
    ax.axhline(upper, linestyle="--", label=f"Upper LoA: {upper:.2f} mm")

    ax.axhline(0, linestyle=":", linewidth=1)

    ax.set_xlabel("Mean of Reference and Predicted MLS (mm)")
    ax.set_ylabel("Predicted - Reference MLS (mm)")
    ax.set_title("Bland-Altman Analysis of MLS")
    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
