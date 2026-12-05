from pathlib import Path
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
import torch

def format_time(seconds: float) -> str:
    seconds = int(seconds)

    if seconds < 60:
        return f"{seconds}s"

    if seconds < 3600:
        minutes, seconds = divmod(seconds, 60)
        return f"{minutes}m {seconds}s"

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes}m {seconds}s"

def dice(x, y):
    intersect = np.sum(np.sum(np.sum(x * y)))
    y_sum = np.sum(np.sum(np.sum(y)))
    if y_sum == 0:
        return 0.0
    x_sum = np.sum(np.sum(np.sum(x)))
    return 2 * intersect / (x_sum + y_sum)


class SimpleAverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    @property
    def avg(self):
        if self.count == 0:
            return 0.0
        return self.sum / self.count

    def update(self, value, n=1):
        self.sum += value * n
        self.count += n

class AverageMeter:
    """
    Running average that ignores NaN values.

    Supports both:
        - scalar values
        - tensors/arrays with multiple metrics/classes

    Each element maintains its own valid-sample count.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = None
        self.count = None

    @property
    def avg(self):
        if self.sum is None:
            return 0.0

        # Scalar case
        if self.sum.ndim == 0:
            if self.count == 0:
                return float("nan")
            return (self.sum / self.count).item()

        # Vector / tensor case
        avg = torch.full_like(
            self.sum,
            torch.nan,
            dtype=torch.float32,
        )

        valid = self.count > 0
        avg[valid] = self.sum[valid] / self.count[valid]

        return avg

    def update(self, value, n=1):
        if not torch.is_tensor(value):
            value = torch.as_tensor(value, dtype=torch.float32)

        value = value.detach().float().cpu()

        valid = ~torch.isnan(value)

        if self.sum is None:
            self.sum = torch.zeros_like(value)
            self.count = torch.zeros_like(value)

        self.sum += torch.where(
            valid,
            value * n,
            torch.zeros_like(value),
        )

        self.count += valid.float() * n


def load_ground_truth_label(
    label_path: str | Path,
    prediction_shape: tuple,
    prediction_affine: np.ndarray,
) -> np.ndarray:
    """
    Load and resample ground-truth NIfTI labels to the prediction grid.

    Nearest-neighbor interpolation preserves integer class labels.
    """

    label_nii = nib.load(str(label_path))

    target_grid = (
        prediction_shape,
        prediction_affine,
    )

    resampled = resample_from_to(
        label_nii,
        target_grid,
        order=0,
    )

    label = np.asarray(resampled.dataobj)

    return np.rint(label).astype(np.int16)
