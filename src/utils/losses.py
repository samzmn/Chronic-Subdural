import warnings
from typing import Literal
import torch
import torch.nn as nn
import torch.nn.functional as F


class L1ReconstructionLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.loss = nn.L1Loss()

    def forward(self, prediction, target):

        return self.loss(
            prediction,
            target
        )


class DiceLoss(nn.Module):
    def __init__(
        self,
        include_background: bool = True,
        to_onehot_y: bool = False,
        from_logits: bool = True,
        sigmoid: bool = False,
        softmax: bool = True,
        squared_pred: bool = False,
        smooth_nr: float = 0,
        smooth_dr: float = 1e-6,
        reduction: Literal["mean", "sum", "none"] = "mean",
        generalized: bool = False,
        class_weights: torch.Tensor | list | tuple | None = None,
        ignore_empty: bool = False,
        log_dice: bool = False,
        tversky: bool = False,
        alpha: float = 0.5,
        beta: float = 0.5,
        focal_tversky: bool = False,
        gamma: float = 1.33,
        batch_dice: bool = False,
        device: str = "cuda",
    ):
        """
        Dice Loss.

        Args:
            include_background:
                If False, ignores channel 0.

            to_onehot_y:
                Convert target labels (B,H,W[,D]) to one-hot.
                If True -> sigmoid is applied to predictions.
                Otherwise -> softmax is applied.

            squared_pred:
                Square predictions and targets in denominator.

            smooth_nr:
                Smoothing constant added to numerator.

            smooth_dr:
                Smoothing constant added to denominator.

            reduction:
                "mean", "sum", or "none".
        """
        super().__init__()

        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction}")
        if sigmoid and softmax:
            raise ValueError("Only one of sigmoid or softmax can be True.")
        if generalized and class_weights is not None:
            warnings.warn("class_weights are ignored when generalized=True.", stacklevel=2,)
        if generalized and ignore_empty:
            warnings.warn("ignore_empty has no effect on Generalized Dice.", stacklevel=2,)
        if generalized and tversky:
            raise ValueError("Generalized Dice and Tversky cannot be enabled simultaneously.")
        if generalized and focal_tversky:
            raise ValueError("Generalized Dice and Focal Tversky cannot be enabled simultaneously.")
        if tversky and log_dice:
            warnings.warn("log_dice has no effect when Tversky/Focal-Tversky is enabled.", stacklevel=2,)
        if focal_tversky and not tversky:
            warnings.warn("focal_tversky=True automatically enables Tversky.", stacklevel=2,)
            tversky = True
        if squared_pred and tversky:
            warnings.warn("squared_pred has no effect when Tversky loss is enabled.", stacklevel=2,)
        if batch_dice and generalized:
            warnings.warn("Using batch_dice together with generalized Dice is usually unnecessary because both reduce class imbalance.", stacklevel=2,)
        if not (0 <= alpha <= 1):
            raise ValueError("alpha must be in [0,1].")
        if not (0 <= beta <= 1):
            raise ValueError("beta must be in [0,1].")
        if alpha + beta == 0:
            raise ValueError("alpha and beta cannot both be zero.")
        if gamma <= 0:
            raise ValueError("gamma must be >0.")

        self.sigmoid = sigmoid
        self.softmax = softmax
        self.include_background = include_background
        self.to_onehot_y = to_onehot_y
        self.from_logits = from_logits
        self.squared_pred = squared_pred
        self.smooth_nr = smooth_nr
        self.smooth_dr = smooth_dr
        self.reduction = reduction
        self.generalized = generalized
        if class_weights is not None:
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        self.ignore_empty = ignore_empty
        self.log_dice = log_dice
        self.tversky = tversky or focal_tversky
        self.alpha = alpha
        self.beta = beta
        self.focal_tversky = focal_tversky
        self.gamma = gamma
        self.batch_dice = batch_dice

        if class_weights is not None:
            if not include_background:
                class_weights = class_weights[1:]
            # Normalize so overall magnitude remains comparable
            class_weights = class_weights / class_weights.sum()

        self.register_buffer(
            "class_weights",
            class_weights if class_weights is not None else None,
        )

    def forward(self, preds: torch.Tensor, target: torch.Tensor):
        """
        Args:
            preds:
                (B,C,H,W) or (B,C,H,W,D)

            target:
                If to_onehot_y=True:
                    (B,1,H,W) or (B,1,H,W,D)
                Else:
                    it is already on-hot vector
                    (B,C,H,W) or (B,C,H,W,D)

        Returns:
            Dice loss.
        """
        if self.from_logits:
            if self.sigmoid:
                probs = torch.sigmoid(preds)
            elif self.softmax:
                probs = torch.softmax(preds, dim=1)
            else:
                probs = preds
        else:
            probs = preds
            
        if self.to_onehot_y:
            num_classes = probs.shape[1]

            if target.ndim == probs.ndim:
                # (B,1,H,W) -> (B,H,W)
                target = target.squeeze(1)

            target = F.one_hot(
                target.long(),
                num_classes=num_classes
            )

            # Move channel dimension to dim=1
            dims = list(range(target.ndim))
            target = target.permute(0, dims[-1], *dims[1:-1]).float()

        else:
            target = target.float()
            if target.ndim == probs.ndim - 1:
                target = target.unsqueeze(1)

        if probs.shape != target.shape:
            raise ValueError(
                f"probs shape {probs.shape} does not match target shape {target.shape} - set to_one_hot_y to True"
            )

        if not self.include_background:
            probs = probs[:, 1:]
            target = target[:, 1:]

        if self.batch_dice:
            # Sum over batch + spatial dimensions
            reduce_dims = (0,) + tuple(range(2, probs.ndim))
        else:
            # Sum over spatial dimensions only
            reduce_dims = tuple(range(2, probs.ndim))

        intersection = torch.sum(probs * target, dim=reduce_dims)

        if self.tversky:
            false_positive = torch.sum(
                probs * (1.0 - target),
                dim=reduce_dims,
            )
            false_negative = torch.sum(
                (1.0 - probs) * target,
                dim=reduce_dims,
            )

        if self.squared_pred:
            pred_sum = torch.sum(probs ** 2, dim=reduce_dims)
            target_sum = torch.sum(target ** 2, dim=reduce_dims)
        else:
            pred_sum = torch.sum(probs, dim=reduce_dims)
            target_sum = torch.sum(target, dim=reduce_dims)

        if self.ignore_empty:
            valid_mask = target_sum > 0
        
        # Generalized Dice
        if self.generalized:
            # class volumes from ground truth
            class_volume = target_sum

            # inverse squared volume weighting
            weights = 1.0 / (class_volume.pow(2) + self.smooth_dr)
            # weights = torch.where(
            #     class_volume > 0,
            #     1.0 / class_volume.pow(2),
            #     torch.zeros_like(class_volume),
            # )

            # avoid inf if a class is absent
            weights = torch.where(
                torch.isfinite(weights),
                weights,
                torch.zeros_like(weights)
            )

            if self.batch_dice:
                numerator = 2.0 * torch.sum(weights * intersection)

                denominator = torch.sum(
                    weights * (pred_sum + target_sum)
                )
            else:
                numerator = 2.0 * torch.sum(
                    weights * intersection,
                    dim=1,
                )

                denominator = torch.sum(
                    weights * (pred_sum + target_sum),
                    dim=1,
                )

            dice = (
                numerator + self.smooth_nr
            ) / (
                denominator + self.smooth_dr
            )

            loss = 1.0 - dice

            if self.reduction == "mean":
                return loss.mean()

            if self.reduction == "sum":
                return loss.sum()

            return loss
        
        else: # Standard Dice
            if self.tversky:
                score = (
                    intersection + self.smooth_nr
                ) / (
                    intersection
                    + self.alpha * false_positive
                    + self.beta * false_negative
                    + self.smooth_dr
                )

                if self.focal_tversky:
                    loss = (1.0 - score).pow(self.gamma)
                else:
                    loss = 1.0 - score

            else: 
                score = (
                    2.0 * intersection + self.smooth_nr
                ) / (
                    pred_sum + target_sum + self.smooth_dr
                )

                if self.log_dice:
                    loss = -torch.log(
                        score.clamp(min=self.smooth_nr, max=1.0)
                    )
                else:
                    loss = 1.0 - score

            if self.ignore_empty:
                loss = loss * valid_mask.float()
                if self.batch_dice:
                    normalizer = valid_mask.sum().clamp(min=1)
                else:
                    normalizer = valid_mask.sum(dim=1).clamp(min=1)

                if self.class_weights is None:
                    if self.batch_dice:
                        loss = loss.sum() / normalizer
                    else:
                        loss = loss.sum(dim=1) / normalizer

                    if self.reduction == "mean":
                        return loss.mean()

                    if self.reduction == "sum":
                        return loss.sum()

                    return loss

            # Apply class weights
            if self.class_weights is not None:
                weights = self.class_weights

                if weights.numel() != loss.shape[-1]:
                    raise ValueError(
                        f"class_weights has {weights.numel()} values but "
                        f"loss has {loss.shape[-1]} channels."
                    )

                if self.batch_dice:
                    weights = weights.view(-1)
                else:
                    weights = weights.view(1,-1) # (C,) -> (1,C)

                if self.ignore_empty:
                    if self.batch_dice:
                        weights = weights.squeeze(0)
                        weights = weights * valid_mask.float()
                        weights = weights / weights.sum().clamp(min=1e-8)
                        weights = weights.unsqueeze(0)
                    else:
                        weights = weights * valid_mask.float()
                        weights = weights / weights.sum(
                            dim=1,
                            keepdim=True,
                        ).clamp(min=1e-8)
                    
                loss = loss * weights

                if self.reduction == "mean":
                    if self.batch_dice:
                        return loss.sum()
                    else:
                        return loss.sum(dim=1).mean()

                if self.reduction == "sum":
                    return loss.sum()

                return loss
            
            else:

                if self.reduction == "mean":
                    return loss.mean()

                if self.reduction == "sum":
                    return loss.sum()

                return loss
    

class SSIMLoss(nn.Module):
    """
    Differentiable 2D Structural Similarity (SSIM) loss.

    Expected input:
        [B, C, H, W]

    Returns:
        reduction="mean" -> scalar
        reduction="sum"  -> scalar
        reduction="none"  -> [B, C]

    Loss:
        1 - SSIM

    Parameters
    ----------
    window_size:
        Size of the local SSIM window. Usually 7 or 11.

    sigma:
        Standard deviation of Gaussian window.

    data_range:
        Dynamic range of the input images.

        Examples:
            [0, 1]      -> 1.0
            [-1, 1]     -> 2.0
            HU [-100,400] -> 500.0

        This is extremely important for CT.

    K1:
        SSIM luminance stability constant.

    K2:
        SSIM contrast/structure stability constant.

    gaussian:
        If True, use Gaussian window.
        If False, use uniform/box window.

    reduction:
        "mean", "sum", or "none".

    normalize_covariance:
        If True:
            covariance = sum((x-mu_x)(y-mu_y)) / (N-1)

        If False:
            covariance = sum((x-mu_x)(y-mu_y)) / N

        Standard SSIM commonly uses the population form locally,
        therefore False is the usual choice.

    nonnegative:
        Clamp SSIM to >= 0.

        This is sometimes useful because SSIM can theoretically
        become negative for highly dissimilar patches.

    padding:
        "same" is recommended.

        With "same", input dimensions are preserved.

    spatial_average:
        If True, spatial dimensions are averaged before channel/batch
        reduction.

        For normal SSIM this should remain True.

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
        reduction: Literal["mean", "sum", "none"] = "mean",
        normalize_covariance: bool = False,
        nonnegative: bool = False,
        padding: Literal["same", "valid"] = "valid",
        spatial_average: bool = True,
        eps: float = 1e-8,
    ):
        super().__init__()

        if window_size <= 0:
            raise ValueError("window_size must be > 0.")

        if window_size % 2 == 0:
            raise ValueError(
                "window_size must be odd, e.g. 7, 9, or 11."
            )

        if sigma <= 0:
            raise ValueError("sigma must be > 0.")

        if data_range <= 0:
            raise ValueError("data_range must be > 0.")

        if K1 < 0 or K2 < 0:
            raise ValueError("K1 and K2 must be >= 0.")

        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(
                "reduction must be 'mean', 'sum', or 'none'."
            )

        if padding not in {"same", "valid"}:
            raise ValueError(
                "padding must be 'same' or 'valid'."
            )

        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range
        self.dynamic_data_range = dynamic_data_range
        self.K1 = K1
        self.K2 = K2
        self.gaussian = gaussian
        self.reduction = reduction
        self.normalize_covariance = normalize_covariance
        self.nonnegative = nonnegative
        self.padding = padding
        self.spatial_average = spatial_average
        self.eps = eps

        window = self._create_window(
            window_size=window_size,
            sigma=sigma,
            gaussian=gaussian,
        )

        self.register_buffer(
            "window",
            window,
            persistent=False,
        )

    @staticmethod
    def _create_window(
        window_size: int,
        sigma: float,
        gaussian: bool,
    ) -> torch.Tensor:

        if gaussian:

            coords = torch.arange(
                (1 - window_size) / 2,
                (1 + window_size) / 2,
                dtype=torch.float32,
            )

            window_1d = torch.exp(
                -(coords ** 2) /
                (2 * sigma ** 2)
            )

            window_1d /= window_1d.sum()

            window_2d = torch.outer(
                window_1d,
                window_1d,
            )

        else:

            window_2d = torch.ones(
                window_size,
                window_size,
                dtype=torch.float32,
            )

            window_2d /= window_2d.numel()

        return window_2d.unsqueeze(0).unsqueeze(0)

    def _get_window(
        self,
        channels: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:

        window = self.window.to(
            device=device,
            dtype=dtype,
        )

        return window.expand(
            channels,
            1,
            self.window_size,
            self.window_size,
        )

    def _get_data_range(
        self,
        target: torch.Tensor,
    ) -> torch.Tensor:

        if not self.dynamic_data_range:
            return target.new_tensor(self.data_range)

        # Per-sample range.
        #
        # [B, C, H, W] -> [B, 1, 1, 1]
        target_max = target.amax(
            dim=(1, 2, 3),
            keepdim=True,
        )

        target_min = target.amin(
            dim=(1, 2, 3),
            keepdim=True,
        )

        data_range = target_max - target_min

        # Prevent division by zero / vanishing C1/C2
        # for an almost constant image.
        data_range = data_range.clamp_min(self.eps)

        return data_range

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:

        if x.ndim != 4:
            raise ValueError(
                "SSIM expects [B, C, H, W] tensors."
            )

        if x.shape != y.shape:
            raise ValueError(
                f"x and y must have identical shapes. "
                f"Got {x.shape} and {y.shape}."
            )

        # SSIM statistics are more numerically stable in float32.
        original_dtype = x.dtype

        if x.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            x = x.float()
            y = y.float()

        B, C, H, W = x.shape

        if self.padding == "same":
            padding = self.window_size // 2
        else:
            padding = 0

        window = self._get_window(
            channels=C,
            dtype=x.dtype,
            device=x.device,
        )

        # Local means
        mu_x = F.conv2d(
            x,
            window,
            padding=padding,
            groups=C,
        )

        mu_y = F.conv2d(
            y,
            window,
            padding=padding,
            groups=C,
        )

        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y

        # Local second moments
        sigma_x_sq = (
            F.conv2d(
                x * x,
                window,
                padding=padding,
                groups=C,
            )
            - mu_x_sq
        )

        sigma_y_sq = (
            F.conv2d(
                y * y,
                window,
                padding=padding,
                groups=C,
            )
            - mu_y_sq
        )

        sigma_xy = (
            F.conv2d(
                x * y,
                window,
                padding=padding,
                groups=C,
            )
            - mu_xy
        )

        # Optional unbiased covariance/variance estimate.
        if self.normalize_covariance:

            N = self.window_size ** 2

            if N > 1:
                correction = N / (N - 1)

                sigma_x_sq = (
                    sigma_x_sq * correction
                )

                sigma_y_sq = (
                    sigma_y_sq * correction
                )

                sigma_xy = (
                    sigma_xy * correction
                )

        # Numerical protection.
        sigma_x_sq = torch.clamp(
            sigma_x_sq,
            min=0.0,
        )

        sigma_y_sq = torch.clamp(
            sigma_y_sq,
            min=0.0,
        )

        data_range = self._get_data_range(y)

        C1 = (self.K1 * data_range) ** 2
        C2 = (self.K2 * data_range) ** 2

        luminance = (
            2.0 * mu_xy + C1
        ) / (
            mu_x_sq + mu_y_sq + C1
        )

        contrast_structure = (
            2.0 * sigma_xy + C2
        ) / (
            sigma_x_sq + sigma_y_sq + C2
        )

        ssim_map = (
            luminance *
            contrast_structure
        )

        if self.nonnegative:
            ssim_map = torch.clamp(
                ssim_map,
                min=0.0,
            )

        if self.spatial_average:
            # [B, C, H, W] -> [B, C]
            ssim_value = ssim_map.mean(
                dim=(-2, -1)
            )
        else:
            ssim_value = ssim_map

        ssim_value = 1.0 - ssim_value

        if self.reduction == "mean":
            result = ssim_value.mean()
        elif self.reduction == "sum":
            result = ssim_value.sum()
        else:
            result = ssim_value

        # Return float32 because SSIM statistics were calculated
        # in float32 for AMP stability.
        return result


class CombinedReconstructionLoss(nn.Module):

    def __init__(
        self,
        l1_weight: float = 0.8,
        ssim_weight: float = 0.2,
        ssim_kwargs: dict | None = None,
    ):
        super().__init__()

        if ssim_kwargs is None:
            ssim_kwargs = {}

        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight

        self.l1 = nn.L1Loss()

        self.ssim = SSIMLoss(
            **ssim_kwargs
        )

    def forward(
        self,
        prediction,
        target,
    ):

        l1 = self.l1(
            prediction,
            target,
        )

        ssim = self.ssim(
            prediction,
            target,
        )

        return (
            self.l1_weight * l1
            +
            self.ssim_weight * ssim
        )


class CombinedDiceCrossEntropyLoss(nn.Module):

    def __init__(
        self,
        dice_loss: nn.Module,
        dice_weight: float = 0.5,
        ce_weight: float = 0.5,
    ):
        super().__init__()

        self.dice_loss = dice_loss

        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

        self.ce = nn.CrossEntropyLoss()

    def forward(
        self,
        logits,
        target,
    ):

        dice = self.dice_loss(
            logits,
            target,
        )

        # CrossEntropyLoss expects:
        # logits  [B,C,H,W]
        # target  [B,H,W]
        if target.ndim == 4:
            target_ce = torch.argmax(target, dim=1)
        else:
            target_ce = target

        ce = self.ce(
            logits,
            target_ce.long(),
        )

        return (
            self.dice_weight * dice
            +
            self.ce_weight * ce
        )

class CombinedDiceBCEWithLogitsLoss(nn.Module):
    def __init__(
        self,
        dice_loss: nn.Module,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
    ):
        super().__init__()

        self.dice_loss = dice_loss

        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        logits,
        target,
    ):

        dice = self.dice_loss(
            logits,
            target,
        )

        # CrossEntropyLoss expects:
        # logits  [B,C,H,W]
        # target  [B,C,H,W]
        # if target.ndim == 4:
        #     target_ce = torch.argmax(target, dim=1)
        # else:
        #     target_ce = target

        bce = self.bce(
            logits,
            target,
        )

        return (
            self.dice_weight * dice
            +
            self.bce_weight * bce
        )