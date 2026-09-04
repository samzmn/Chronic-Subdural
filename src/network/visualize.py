import math
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def visualize_swin_attention(
    image,
    attention_maps,
    stage=0,
    block=0,
    batch_index=0,
    batch_size=1,
    window_index=None,
    query_index=None,
    head="mean",
    alpha=0.45,
    figsize=(12, 5),
):
    """
    Visualize a Swin V2 attention map.

    Args:
        image:
            Original CT image.
            Shape:
                [H, W]
                or
                [1, H, W]

        attention_maps:
            Output from:
                model(..., return_attention=True)

        stage:
            Swin stage to visualize.

        block:
            Block within the stage.

        batch_index:
            Batch element.

        window_index:
            Which local window to visualize.
            If None, the central window is selected.

        query_index:
            Token inside the window whose attention is visualized.
            Range: 0 ... window_size²-1.

            If None, the central token is selected.

        head:
            "mean" or integer head index.

        alpha:
            Attention overlay strength.

        figsize:
            Matplotlib figure size.
    """

    # Convert image
    if torch.is_tensor(image):
        image = image.detach().cpu().numpy()

    image = np.asarray(image)

    if image.ndim == 3:
        image = image[0]

    if image.ndim != 2:
        raise ValueError(
            "image must have shape [H, W] or [1, H, W]"
        )

    # Extract attention
    # print(len(attention_maps), len(attention_maps[stage]), len(attention_maps[stage][block]))
    attention = attention_maps[stage][block]

    # [B*nW, heads, N, N]
    _, heads, n, n = attention.shape
    attention = attention.view(
        batch_size,
        -1,
        heads,
        n,
        n,
    )

    attention = attention[
        batch_index
    ]

    # print(attention.shape)
    num_windows, num_heads, N, _ = attention.shape

    # Window
    if window_index is None:
        window_index = num_windows // 2

    if not 0 <= window_index < num_windows:
        raise ValueError(
            f"window_index must be in [0, {num_windows - 1}]"
        )

    attention = attention[window_index]

    # Head selection
    if head == "mean":

        attention = attention.mean(
            dim=0
        )

    elif isinstance(head, int):

        if not 0 <= head < num_heads:
            raise ValueError(
                f"head must be in [0, {num_heads - 1}]"
            )

        attention = attention[head]

    else:

        raise ValueError(
            "head must be 'mean' or an integer"
        )

    # Query token
    if query_index is None:
        query_index = N // 2

    if not 0 <= query_index < N:
        raise ValueError(
            f"query_index must be in [0, {N - 1}]"
        )

    attention_vector = (
        attention[query_index]
        .detach()
        .cpu()
        .numpy()
    )

    window_size = int(
        math.sqrt(N)
    )

    attention_window = attention_vector.reshape(
        window_size,
        window_size,
    )

    # Resize attention to CT image
    attention_tensor = torch.from_numpy(
        attention_window
    )[None, None].float()

    attention_resized = F.interpolate(
        attention_tensor,
        size=image.shape,
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()

    # Normalize
    attention_resized -= attention_resized.min()

    max_value = attention_resized.max()

    if max_value > 0:
        attention_resized /= max_value

    # Plot
    fig, axes = plt.subplots(
        1,
        3,
        figsize=figsize,
    )

    # CT
    axes[0].imshow(
        image,
        cmap="gray",
    )

    axes[0].set_title(
        "CT"
    )

    axes[0].axis("off")

    # Attention
    axes[1].imshow(
        attention_resized,
        cmap="magma",
    )

    axes[1].set_title(
        f"Attention\nStage {stage}, Block {block}"
    )

    axes[1].axis("off")

    # Overlay
    axes[2].imshow(
        image,
        cmap="gray",
    )

    axes[2].imshow(
        attention_resized,
        cmap="magma",
        alpha=alpha,
    )

    axes[2].set_title(
        f"Overlay\nHead: {head}, Query: {query_index}"
    )

    axes[2].axis("off")

    plt.tight_layout()

    return fig, axes


def visualize_swin_spatial_attention(
    image,
    attention_maps,
    stage,
    feature_size,
    batch_size,
    shift_sizes,
    blocks=None,
    batch_index=0,
    head="mean",
    aggregate_blocks="mean",
    attention_mode="received",
    window_size=7,
    overlay_alpha=0.45,
    figsize=(15, 5),
):
    """
    Reconstruct Swin V2 window attention into a spatial map.

    Parameters
    ----------
    image : torch.Tensor or np.ndarray
        CT slice.

        Shape:
            [H, W]
        or:
            [1, H, W]

    attention_maps : list
        Attention maps returned by the Swin V2 model.

        Structure:
            attention_maps[stage][block]

        Each attention tensor has shape:

            [B * num_windows, num_heads, N, N]

        where:

            N = window_size ** 2

    stage : int
        Swin stage to visualize.

    feature_size : tuple[int, int]
        Spatial size of the feature map entering this stage.

        Example:
            (44, 52)

    batch_size : int
        Batch size used during the forward pass.

    shift_sizes : list[int]
        Shift size for every block in the selected stage.

        Example:
            [0, 3]

        for window_size=7.

    blocks : None, int, or list[int]
        Blocks to aggregate.

        None:
            all blocks.

        int:
            one block.

        list:
            selected blocks.

    batch_index : int
        Which sample in the batch to visualize.

    head : "mean", int, or list[int]
        Attention heads to use.

        "mean":
            average all heads.

        int:
            one head.

        list:
            average selected heads.

    aggregate_blocks : "mean" or "max"
        Aggregation across blocks.

    attention_mode : "received" or "outgoing"

        "received":
            Mean attention received by each token.

            A_j = mean_i A[i, j]

        "outgoing":
            Mean attention emitted by each token.

            A_i = mean_j A[i, j]

    window_size : int
        Swin window size.

    overlay_alpha : float
        Attention overlay transparency.

    figsize : tuple
        Matplotlib figure size.

    Returns
    -------
    attention_map : np.ndarray
        Normalized attention map at CT resolution.

    fig : matplotlib.figure.Figure

    axes : np.ndarray
    """

    # Validate and prepare CT image
    if torch.is_tensor(image):
        image = image.detach().cpu().numpy()

    image = np.asarray(image)

    if image.ndim == 3:
        image = image[0]

    if image.ndim != 2:
        raise ValueError(
            "image must have shape [H, W] or [1, H, W]"
        )

    image_h, image_w = image.shape

    # Stage
    stage_attention = attention_maps[stage]

    num_blocks = len(stage_attention)

    if len(shift_sizes) != num_blocks:
        raise ValueError(
            f"shift_sizes contains {len(shift_sizes)} values, "
            f"but stage {stage} contains {num_blocks} blocks."
        )

    # Blocks
    if blocks is None:
        blocks = list(range(num_blocks))
    elif isinstance(blocks, int):
        blocks = [blocks]
    else:
        blocks = list(blocks)

    for block_idx in blocks:
        if not 0 <= block_idx < num_blocks:
            raise ValueError(
                f"Invalid block {block_idx}. "
                f"Stage {stage} has {num_blocks} blocks."
            )

    # Feature-map dimensions
    H, W = feature_size

    # Swin pads feature maps so that H and W are divisible
    # by window_size.

    padded_h = (
        math.ceil(H / window_size)
        * window_size
    )

    padded_w = (
        math.ceil(W / window_size)
        * window_size
    )

    num_window_rows = (
        padded_h // window_size
    )

    num_window_cols = (
        padded_w // window_size
    )

    num_windows = (
        num_window_rows
        * num_window_cols
    )

    # Validate batch size
    if batch_size < 1:
        raise ValueError(
            "batch_size must be >= 1"
        )

    if not 0 <= batch_index < batch_size:
        raise ValueError(
            f"batch_index must be in "
            f"[0, {batch_size - 1}]"
        )

    # Reconstruct each block
    reconstructed_blocks = []

    for block_idx in blocks:

        attention = stage_attention[block_idx]

        if not torch.is_tensor(attention):
            attention = torch.as_tensor(attention)

        attention = attention.detach().float()

        total_windows, num_heads, N, N2 = (
            attention.shape
        )

        # Validate attention dimensions
        if N != N2:

            raise ValueError(
                "Attention matrices must be square."
            )

        expected_total_windows = (
            batch_size * num_windows
        )

        if total_windows != expected_total_windows:
            raise ValueError(
                f"Attention tensor for stage {stage}, "
                f"block {block_idx} contains "
                f"{total_windows} windows, but "
                f"batch_size={batch_size} and "
                f"feature_size={feature_size} imply "
                f"{expected_total_windows}."
            )

        expected_N = window_size ** 2

        if N != expected_N:
            raise ValueError(
                f"Attention has {N} tokens per window, "
                f"but window_size={window_size} implies "
                f"{expected_N}."
            )

        # Extract the selected batch
        start = (
            batch_index * num_windows
        )

        end = start + num_windows

        attention = attention[start:end]

        # Shape:
        # [num_windows, heads, N, N]

        # Select attention heads
        if head == "mean":
            attention = attention.mean(
                dim=1
            )

        elif isinstance(head, int):
            if not 0 <= head < num_heads:
                raise ValueError(
                    f"Invalid head {head}. "
                    f"Number of heads = {num_heads}."
                )
            attention = attention[:, head]

        elif isinstance(head, (list, tuple)):
            selected_heads = list(head)
            if len(selected_heads) == 0:
                raise ValueError(
                    "head list cannot be empty."
                )
            for h in selected_heads:
                if not 0 <= h < num_heads:
                    raise ValueError(
                        f"Invalid head {h}. "
                        f"Number of heads = {num_heads}."
                    )

            attention = attention[
                :,
                selected_heads
            ].mean(dim=1)

        else:
            raise ValueError(
                "head must be 'mean', an integer, "
                "or a list of integers."
            )

        # Convert N x N attention into token importance
        if attention_mode == "received":
            # How much attention does each token receive?
            spatial_attention = attention.mean(
                dim=1
            )

        elif attention_mode == "outgoing":
            # How much attention does each query token emit?
            spatial_attention = attention.mean(
                dim=2
            )

        else:
            raise ValueError(
                "attention_mode must be "
                "'received' or 'outgoing'."
            )

        # Shape:
        # [num_windows, N]

        # Reshape each window
        spatial_attention = spatial_attention.reshape(
            num_windows,
            window_size,
            window_size,
        )

        # Put windows back into spatial arrangement
        spatial_map = torch.zeros(
            padded_h,
            padded_w,
            dtype=spatial_attention.dtype,
        )

        window_index = 0

        for row in range(num_window_rows):

            for col in range(num_window_cols):

                h_start = (
                    row * window_size
                )

                h_end = (
                    h_start + window_size
                )

                w_start = (
                    col * window_size
                )

                w_end = (
                    w_start + window_size
                )

                spatial_map[
                    h_start:h_end,
                    w_start:w_end,
                ] = spatial_attention[
                    window_index
                ]

                window_index += 1

        # Undo Swin cyclic shift
        shift_size = shift_sizes[block_idx]

        if shift_size != 0:

            spatial_map = torch.roll(
                spatial_map,
                shifts=(
                    shift_size,
                    shift_size,
                ),
                dims=(0, 1),
            )

        # Remove padding
        spatial_map = spatial_map[
            :H,
            :W
        ]

        reconstructed_blocks.append(
            spatial_map
        )

    # Aggregate blocks
    reconstructed_blocks = torch.stack(
        reconstructed_blocks,
        dim=0,
    )

    if aggregate_blocks == "mean":
        attention_map = reconstructed_blocks.mean(
            dim=0
        )

    elif aggregate_blocks == "max":
        attention_map = reconstructed_blocks.max(
            dim=0
        ).values

    else:
        raise ValueError(
            "aggregate_blocks must be 'mean' or 'max'."
        )

    # Normalize
    attention_map = (
        attention_map
        - attention_map.min()
    )

    max_value = attention_map.max()

    if max_value > 0:
        attention_map = (
            attention_map / max_value
        )

    # Resize attention to original CT resolution
    attention_map = F.interpolate(
        attention_map[None, None],
        size=(image_h, image_w),
        mode="bilinear",
        align_corners=False,
    )[0, 0]

    attention_map = (
        attention_map
        .detach()
        .cpu()
        .numpy()
    )

    # Visualization
    fig, axes = plt.subplots(
        1,
        3,
        figsize=figsize,
    )

    # CT
    axes[0].imshow(
        image,
        cmap="gray",
    )

    axes[0].set_title(
        "CT"
    )

    axes[0].axis("off")

    # Attention map
    im = axes[1].imshow(
        attention_map,
        cmap="magma",
        vmin=0,
        vmax=1,
    )

    axes[1].set_title(
        f"Swin V2 attention\n"
        f"Stage {stage}, Blocks {blocks}"
    )

    axes[1].axis("off")

    fig.colorbar(
        im,
        ax=axes[1],
        fraction=0.046,
        pad=0.04,
    )

    # Overlay
    axes[2].imshow(
        image,
        cmap="gray",
    )

    axes[2].imshow(
        attention_map,
        cmap="magma",
        vmin=0,
        vmax=1,
        alpha=overlay_alpha,
    )

    axes[2].set_title(
        "Attention overlay"
    )

    axes[2].axis("off")

    plt.tight_layout()

    return attention_map, fig, axes
