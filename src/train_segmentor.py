import os
from typing import Literal

import numpy as np
import torch

from utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from utils.seg_trainer import run_training
from data.pipeline import get_loader
from utils.losses import DiceLoss, CombinedDiceCrossEntropyLoss, CombinedDiceBCEWithLogitsLoss
from utils.metrics import DiceMetric
from network.model import SwinSeperatedResidualUNetAE, SwinSeperatedResidualUNetSegmentor, SwinResidualUNetDeepSegmentor
from utils.load_weights import load_encoder_weights_from_autoencoder


def main(
    model_name = "SwinResidualUNetDeepSegmentor", # model name
    tag = "no_freeze_2",
    logdir = "./runs/train/phase6/", # directory to save the tensorboard logs
    train_data_dir = "./dataset/seg_dataset/train", # dataset directory 
    valid_data_dir = "./dataset/seg_dataset/valid",
    test_data_dir = "./dataset/seg_dataset/test",

    train_branch: Literal["main", "mls"] = "main",
    base_channels = 16,

    save_checkpoint = True, # save checkpoint during training
    max_epochs = 10, # max number of training epochs
    batch_size = 16, # number of batch size
    optim_lr = 1e-4, # optimization learning rate
    optim_name = "adamw", # optimization algorithm
    reg_weight = 1e-5, # regularization weight
    momentum = 0.99, # momentum
    val_every = 1, #100 # validation frequency
    n_workers = 4, # number of workers

    roi_x = 256, # roi size in x direction
    roi_y = 256, # roi size in y direction
    dropout_rate = 0.0, # dropout rate

    lrschedule = "warmup_cosine", # type of learning rate scheduler
    warmup_epochs = 4, # number of warmup epochs
    warmup_start_lr = 1e-3,

    use_pretrained_autoencoder: bool = True,
    ae_checkpoint_path: str = "./runs/train/phase5/SwinSeperatedResidualUNet/autoencoder/model_epoch_7_val_loss_4.1921.pt",
    load_pretrained = False, # Load original pretrained model from pretrained_dir, if False, load pretrained model from checkpoint
    pretrained_dir = f"./runs/train/", # checkpoint dir to continue training from saved checkpoint
    pretrained_model_name = "model_epoch_1_train_loss_8.9776.pt",
    use_saved_epoch = True,

    use_grad_checkpoint = False, # use gradient checkpointing to save memory
    use_amp = False, # use auto mixed precision for training
):
    if logdir is not None:
        logdir = f"{logdir}/{model_name}/{train_branch}/{tag}"
    if pretrained_dir is not None:
        pretrained_dir = f"{pretrained_dir}/{model_name}/{train_branch}/{tag}"

    np.set_printoptions(formatter={"float": "{: 0.3f}".format}, suppress=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"running on device: {device}")

    train_loader = get_loader(train_data_dir, False, 5, model_type="segmentor",
                              to_one_hot_y=True, roi_x=roi_x, roi_y=roi_y, batch_size=batch_size, num_workers=n_workers, with_label=True)
    valid_loader = get_loader(valid_data_dir, True, 5, model_type="segmentor",
                              to_one_hot_y=True, roi_x=roi_x, roi_y=roi_y, batch_size=batch_size, num_workers=n_workers, with_label=True)

    print("Batch size is:", batch_size, "epochs", max_epochs)

    if model_name == "SwinResidualUNetDeepSegmentor":
        seg_model = SwinResidualUNetDeepSegmentor(
            in_channels=5,
            n_classes=5, 
            base_channels=base_channels,
            norm="instance",
        )
    elif model_name == "SwinSeperatedResidualUNetSegmentor":
        seg_model = SwinSeperatedResidualUNetSegmentor(
            in_channels=5, 
            n_classes=5,
            base_channels=base_channels,
            norm="instance",
        )
    elif model_name == "SwinSeperatedResidualUNetAE":
        seg_model = SwinSeperatedResidualUNetAE(
            in_channels=5, 
            n_classes=5, 
            base_channels=base_channels,
            norm="instance",
            as_segmentor=True,
        )
    else:
        raise ValueError(f"there are no model class named as {model_name}")

    if use_pretrained_autoencoder:
        load_encoder_weights_from_autoencoder(seg_model, ae_checkpoint_path)

    start_epoch = 0

    if load_pretrained:
        model_dict = torch.load(
            os.path.join(pretrained_dir, pretrained_model_name), 
            weights_only=False
        )
        seg_model.load_state_dict(model_dict["state_dict"])
        if use_saved_epoch:
            start_epoch = model_dict["epoch"]
        print("Using pretrained weights")

    total_params = sum(p.numel() for p in seg_model.parameters())
    print("Total parameters count", total_params)
    total_trainable_params = sum(p.numel() for p in seg_model.parameters() if p.requires_grad)
    print("Total trainable parameters count before freezing encoder", total_trainable_params)

    # seg_model.freeze_encoders()

    if train_branch == "main":
        seg_model.freeze_heads(main_head=False, midline_head=True)
    else:
        seg_model.freeze_heads(main_head=True, midline_head=False)

    total_trainable_params = sum(p.numel() for p in seg_model.parameters() if p.requires_grad)
    print("Total trainable parameters count after freezing encoder", total_trainable_params)

    seg_model.to(device)

    if train_branch == "main":
        softmax_out_activation = True
        sigmoid_out_activation = False
        y_to_one_hot = False
        num_classes = 5
    else: # "mls"
        softmax_out_activation = False
        sigmoid_out_activation = True
        num_classes = 2

    dice_loss = DiceLoss(
        include_background=True, to_onehot_y=False, from_logits=True, softmax=softmax_out_activation, sigmoid=sigmoid_out_activation,
        squared_pred=True, generalized=True, device=device,
    )
    # criterion = CrossEntropyLoss()
    
    if train_branch == "main":
        criterion = CombinedDiceCrossEntropyLoss(dice_loss=dice_loss, dice_weight=0.7, ce_weight=0.3)
    else:
        criterion = CombinedDiceBCEWithLogitsLoss(dice_loss=dice_loss, dice_weight=0.5, bce_weight=0.5)
        
    dice_metric = DiceMetric(include_background=True, reduction="mean_batch", num_classes=num_classes)

    trainable_params = [p for p in seg_model.parameters() if p.requires_grad]
    if optim_name == "adam":
        optimizer = torch.optim.Adam(trainable_params, lr=optim_lr)
    elif optim_name == "adamw":
        optimizer = torch.optim.AdamW(trainable_params, lr=optim_lr, weight_decay=reg_weight)
    elif optim_name == "sgd":
        optimizer = torch.optim.SGD(
            trainable_params, lr=optim_lr, momentum=momentum, nesterov=True, weight_decay=reg_weight
        )
    else:
        raise ValueError("Unsupported Optimization Procedure: " + str(optim_name))

    if lrschedule == "warmup_cosine":
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer, warmup_epochs=warmup_epochs, max_epochs=max_epochs, warmup_start_lr=warmup_start_lr,
        )
    elif lrschedule == "cosine_anneal":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
        if load_pretrained:
            scheduler.step(epoch=start_epoch)
    else:
        scheduler = None

    train_loss_min = run_training(
        model=seg_model,
        train_loader=train_loader,
        val_loader=valid_loader,
        optimizer=optimizer,
        loss_func=criterion,
        head_to_train=train_branch,
        dice_metric=dice_metric,
        use_amp=use_amp,
        logdir=logdir,
        val_every=val_every,
        save_best_checkpoint=save_checkpoint,
        scheduler=scheduler,
        start_epoch=start_epoch,
        max_epochs=max_epochs,
        device=device,
    )


if __name__ == "__main__":
    main(train_branch="main")
    # main(train_branch="mls")
