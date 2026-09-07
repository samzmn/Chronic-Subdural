import torch
import torch.nn as nn
import torch.nn.functional as F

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
