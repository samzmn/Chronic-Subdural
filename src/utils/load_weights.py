import torch


def load_encoder_weights_from_autoencoder(
    segmentor: torch.nn.Module,
    checkpoint_path: str,
    device="cpu",
    strict=True,
):
    """
    Load CNN + Swin encoder weights from a trained autoencoder
    into a segmentation model.

    The following modules are transferred:
        - encoder1
        - encoder2
        - encoder3
        - encoder4
        - encoder5
        - swin

    Decoder, fusion, and output-layer weights are NOT transferred.
    """

    # Load checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'state_dict'. "
            f"Available keys: {checkpoint.keys()}"
        )

    ae_state_dict = checkpoint["state_dict"]

    # Modules whose weights we want to transfer
    encoder_modules = [
        "encoder1",
        "encoder2",
        "encoder3",
        "encoder4",
        "encoder5",
        "swin",
    ]

    # Extract only encoder weights
    encoder_state_dict = {
        key: value
        for key, value in ae_state_dict.items()
        if any(key.startswith(module + ".") for module in encoder_modules)
    }

    # Verify that all extracted weights exist in segmentor
    # and have matching shapes
    segmentor_state_dict = segmentor.state_dict()

    missing = []
    shape_mismatch = []

    for key, value in encoder_state_dict.items():

        if key not in segmentor_state_dict:
            missing.append(key)

        elif segmentor_state_dict[key].shape != value.shape:
            shape_mismatch.append(
                (
                    key,
                    tuple(value.shape),
                    tuple(segmentor_state_dict[key].shape),
                )
            )

    if missing:
        raise RuntimeError(
            "The following encoder parameters are missing "
            "from the segmentor:\n"
            + "\n".join(missing)
        )

    if shape_mismatch:
        message = "\n".join(
            f"{key}: AE={ae_shape}, Segmentor={seg_shape}"
            for key, ae_shape, seg_shape in shape_mismatch
        )

        raise RuntimeError(
            "Encoder parameter shape mismatch:\n" + message
        )

    # Load encoder weights
    incompatible = segmentor.load_state_dict(
        encoder_state_dict,
        strict=False,
    )

    # Verify that only non-encoder modules are missing
    unexpected_encoder_missing = [
        key
        for key in incompatible.missing_keys
        if any(key.startswith(module + ".") for module in encoder_modules)
    ]

    if unexpected_encoder_missing:
        raise RuntimeError(
            "Some encoder weights were not loaded:\n"
            + "\n".join(unexpected_encoder_missing)
        )

    # Report
    print("Encoder weights successfully loaded.")
    print(f"Transferred parameters: {len(encoder_state_dict)}")

    if incompatible.missing_keys:
        print(
            f"Decoder/output parameters left randomly initialized: "
            f"{len(incompatible.missing_keys)}"
        )

    if incompatible.unexpected_keys:
        print(
            f"Unexpected checkpoint parameters ignored: "
            f"{len(incompatible.unexpected_keys)}"
        )

    return segmentor
