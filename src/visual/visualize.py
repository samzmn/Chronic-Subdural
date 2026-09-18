from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch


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
    sample_index: int = 0,
    center_slice_idx: int = 2,
):

    save_dir = Path(save_dir)

    save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = data.detach().float().cpu()
    target = target.detach().cpu()
    logits = logits.detach().cpu()

    b = min(
        sample_index,
        data.shape[0] - 1,
    )

    # Central slice of the 2.5D input.
    image = data[b, center_slice_idx].numpy()

    if target.ndim == 4:
        target = torch.argmax(target, dim=1)

    gt = target[b].numpy()

    prediction = torch.argmax(logits, dim=1)

    pred = prediction[b].numpy()

    error = (
        gt != pred
    ).astype(np.float32)

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(20, 5),
    )

    axes[0].imshow(
        image,
        cmap="gray",
    )
    axes[0].set_title(
        "CT slice"
    )

    axes[1].imshow(
        gt,
        interpolation="nearest",
    )
    axes[1].set_title(
        "Ground Truth"
    )

    axes[2].imshow(
        pred,
        interpolation="nearest",
    )
    axes[2].set_title(
        "Prediction"
    )

    axes[3].imshow(
        error,
        interpolation="nearest",
    )
    axes[3].set_title(
        "Prediction Error"
    )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Segmentation - Epoch {epoch + 1}"
    )

    fig.tight_layout()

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
    