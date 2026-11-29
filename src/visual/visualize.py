from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


@torch.no_grad()
def save_autoencoder_visualization(
    original: torch.Tensor,
    reconstruction: torch.Tensor,
    save_dir: str | Path,
    epoch: int,
    sample_index: int = 0,
    cmap: str = "gray",
):
    """
    Save:
        Original | Reconstruction | Absolute Error

    Expected tensor shape:
        [B, C, H, W]

        original(target):
            [B, 1, H, W]

        reconstruction(model output):
            [B, 1, H, W]
    """

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    original = original.detach().float().cpu()
    reconstruction = reconstruction.detach().float().cpu()
    
    if original.ndim != 4:
        raise ValueError(
            f"Expected [B,C,H,W], got {original.shape}"
        )

    b = min(sample_index, original.shape[0] - 1)

    # Use first channel for visualization.
    orig_slice = original[b, 0].numpy()
    recon_slice = reconstruction[b, 0].numpy()

    if recon_slice.shape != orig_slice.shape:
        raise ValueError(
            f"Reconstruction shape {recon_slice.shape} "
            f"does not match target input shape {original.shape}"
        )
    
    error_slice = np.abs(
        orig_slice - recon_slice
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5)
    )

    axes[0].imshow(
        orig_slice,
        cmap=cmap
    )
    axes[0].set_title("Target CT slice")

    axes[1].imshow(
        recon_slice,
        cmap=cmap
    )
    axes[1].set_title("Reconstruction")

    axes[2].imshow(
        error_slice,
        cmap="hot"
    )
    axes[2].set_title("Absolute Error")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Autoencoder - Epoch {epoch + 1} "
    )

    fig.tight_layout()

    save_path = (
        save_dir /
        f"epoch_{epoch + 1:03d}_sample_{b:03d}.png"
    )
    
    # print("\n", save_path)
    fig.savefig(
        save_path,
        dpi=150,
        bbox_inches="tight"
    )
    
    plt.close(fig)
    # print(f"saved autoencoder visualization to {save_path}")


@torch.no_grad()
def save_segmentation_visualization(
    data: torch.Tensor,
    target: torch.Tensor,
    logits: torch.Tensor,
    save_dir: str,
    epoch: int,
    label_opacity: float = 0.45,
    sample_index: int = 0,
    center_slice_idx: int = 2,
):
    """
    Visualize 5-class segmentation prediction.

    Classes:
        0 = Background -> black
        1 = Brain      -> yellow
        2 = Hematoma   -> red
        3 = Ventricle  -> blue
        4 = Air        -> white
    """

    save_dir = Path(save_dir)
    save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Move tensors to CPU
    data = data.detach().float().cpu()
    target = target.detach().cpu()
    logits = logits.detach().cpu()

    # Select sample
    b = min(
        sample_index,
        data.shape[0] - 1,
    )

    # CT image
    #
    # For 2.5D input:
    # data shape = [B, C, H, W]
    # center_slice_idx selects the central CT slice.
    image = data[b, center_slice_idx].numpy()

    # Convert one-hot target to class labels if necessary
    #
    # [B, C, H, W] -> [B, H, W]
    if target.ndim == 4:
        target = torch.argmax(target, dim=1)

    gt = target[b].numpy()

    # Prediction
    #
    # [B, 5, H, W] -> [B, H, W]
    prediction = torch.argmax(logits, dim=1)

    pred = prediction[b].numpy()

    # Pixel-wise prediction error
    error = (
        gt != pred
    ).astype(np.float32)

    # Fixed segmentation colormap
    #
    # IMPORTANT:
    # The order MUST correspond to the class IDs.
    segmentation_colors = [
        "black",     # 0 - Background
        "yellow",    # 1 - Brain
        "red",       # 2 - Hematoma
        "blue",      # 3 - Ventricle
        "green",     # 4 - Air
    ]

    segmentation_cmap = ListedColormap(
        segmentation_colors
    )

    # Visualization
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(20, 5),
    )

    # CT
    axes[0].imshow(
        image,
        cmap="gray",
    )

    axes[0].set_title(
        "CT Slice"
    )

    # Ground Truth
    axes[1].imshow(
        image,
        cmap="gray",
    )

    axes[1].imshow(
        gt,
        cmap=segmentation_cmap,
        vmin=0,
        vmax=4,
        interpolation="nearest",
        alpha=label_opacity,
    )

    axes[1].set_title(
        "Ground Truth"
    )

    # Prediction
    axes[2].imshow(
        image,
        cmap="gray",
    )
    axes[2].imshow(
        pred,
        cmap=segmentation_cmap,
        vmin=0,
        vmax=4,
        interpolation="nearest",
        alpha=label_opacity
    )

    axes[2].set_title(
        "Prediction"
    )

    # Error
    axes[3].imshow(
        error,
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    axes[3].set_title(
        "Prediction Error"
    )

    # Remove axes
    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Segmentation - Epoch {epoch + 1}"
    )

    fig.tight_layout()

    # Save
    path = (
        save_dir /
        f"epoch_{epoch + 1:03d}"
        f"_sample_{b:03d}.png"
    )

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


@torch.no_grad()
def save_midline_visualization(
    data: torch.Tensor,
    target: torch.Tensor,
    mls_out: torch.Tensor,
    save_dir: str,
    epoch: int,
    label_opacity: float = 0.8,
    from_logits: bool = True,
    sample_index: int = 0,
    center_slice_idx: int = 2,
    threshold: float = 0.5,
):
    """
    Visualize 2-channel midline segmentation.

    Midline classes:
        0 = skull midline
        1 = ventricular midline

    The model output is expected to be raw logits from the
    mls_out branch, trained with BCEWithLogitsLoss + Dice loss.

    Sigmoid is applied internally and each midline is thresholded
    independently.

    Expected shapes:

        data:
            [B, C, H, W]

        target:
            [B, 2, H, W]

        mls_out:
            [B, 2, H, W]

    Colors:
        skull midline  -> red
        ventricular midline -> blue
    """

    save_dir = Path(save_dir)

    save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Move tensors to CPU
    data = data.detach().float().cpu()
    target = target.detach().cpu()
    mls_out = mls_out.detach().float().cpu()

    # Select sample
    b = min(
        sample_index,
        data.shape[0] - 1,
    )

    # CT image
    #
    # For 2.5D input:
    # data = [B, C, H, W]
    image = data[
        b,
        center_slice_idx,
    ].numpy()

    # Target
    #
    # Expected:
    # [B, 2, H, W]
    #
    # If target is [B, H, W, 2], convert it.
    if target.ndim != 4:
        raise ValueError(
            f"Expected target to have 4 dimensions, "
            f"got shape {tuple(target.shape)}"
        )

    if target.shape[1] == 2:
        gt = target[b].numpy()

    elif target.shape[-1] == 2:
        gt = (
            target[b]
            .permute(2, 0, 1)
            .numpy()
        )

    else:
        raise ValueError(
            "Could not identify the 2 midline channels "
            f"in target shape {tuple(target.shape)}"
        )

    # Model prediction
    #
    # mls_out contains RAW logits.
    #
    # sigmoid converts:
    #
    #     logits -> probability
    #
    # Each midline is treated independently.

    mls_out = mls_out[b]
    if from_logits:
        probabilities = torch.sigmoid(
            mls_out
        )

        pred = (
            probabilities >= threshold
        ).float()

    else:
        pred = mls_out

    pred = pred.numpy()

    # Ground truth binary masks
    gt_skull = gt[0] > 0.5
    gt_ven = gt[1] > 0.5

    pred_skull = pred[0] > 0.5
    pred_ven = pred[1] > 0.5

    # Prediction errors
    #
    # Error is calculated independently for each midline.
    skull_error = (
        gt_skull != pred_skull
    )

    ven_error = (
        gt_ven != pred_ven
    )

    # Visualization
    # ------------------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(20, 5),
    )

    # 1. CT
    axes[0].imshow(
        image,
        cmap="gray",
    )

    axes[0].set_title(
        "CT Slice"
    )

    # 2. Ground Truth
    axes[1].imshow(
        image,
        cmap="gray",
    )

    # skull midline = red
    gt_skull_overlay = np.ma.masked_where(
        ~gt_skull,
        np.ones_like(gt_skull, dtype=float),
    )

    axes[1].imshow(
        gt_skull_overlay,
        cmap="Reds",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=label_opacity,
    )

    # ven midline = blue
    gt_ven_overlay = np.ma.masked_where(
        ~gt_ven,
        np.ones_like(gt_ven, dtype=float),
    )

    axes[1].imshow(
        gt_ven_overlay,
        cmap="Blues",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=label_opacity,
    )

    axes[1].set_title(
        "Ground Truth"
    )

    # 3. Prediction
    axes[2].imshow(
        image,
        cmap="gray",
    )

    # skull midline = red
    pred_skull_overlay = np.ma.masked_where(
        ~pred_skull,
        np.ones_like(pred_skull, dtype=float),
    )

    axes[2].imshow(
        pred_skull_overlay,
        cmap="Reds",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=label_opacity,
    )

    # ven midline = blue
    pred_ven_overlay = np.ma.masked_where(
        ~pred_ven,
        np.ones_like(pred_ven, dtype=float),
    )

    axes[2].imshow(
        pred_ven_overlay,
        cmap="Blues",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=label_opacity,
    )

    axes[2].set_title(
        f"Prediction (threshold={threshold:.2f})"
    )

    # 4. Prediction Error
    # axes[3].imshow(
    #     image,
    #     cmap="gray",
    # )

    error = (
        skull_error |
        ven_error
    )

    error_overlay = np.ma.masked_where(
        ~error,
        np.ones_like(error, dtype=float),
    )

    axes[3].imshow(
        error_overlay,
        cmap="Reds",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=label_opacity,
    )

    axes[3].set_title(
        "Prediction Error"
    )

    # Remove axes
    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Midline Segmentation - Epoch {epoch + 1}"
    )

    fig.tight_layout()

    # Save
    # ------------------------------------------------------------------
    path = (
        save_dir /
        f"epoch_{epoch + 1:03d}"
        f"_sample_{b:03d}.png"
    )

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)
    