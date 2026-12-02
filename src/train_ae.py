import os

import numpy as np
import torch

from utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from utils.ae_trainer import run_training
from data.pipeline import get_loader
from utils.losses import CombinedReconstructionLoss
from utils.metrics import SSIMMetric, PSNRMetric
from network.model import SwinPyramidResidualUNetAE, SwinSeperatedResidualUNetAE, BaseUNetAutoEncoder


def main(
    model_name = "SwinSeperatedResidualUNet", # model name
    logdir = "./runs/train/phase5/", # directory to save the tensorboard logs
    train_data_dir = "./dataset/auto_dataset/train", # dataset directory 
    valid_data_dir = "./dataset/auto_dataset/valid",
    test_data_dir = "./dataset/auto_dataset/test",

    base_channels = 16,

    save_checkpoint = True, # save checkpoint during training
    max_epochs = 10, # max number of training epochs
    batch_size = 22, # number of batch size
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

    load_pretrained = False, # Load original pretrained model from pretrained_dir, if False, load pretrained model from checkpoint
    pretrained_dir = f"./runs/train/", # checkpoint dir to continue training from saved checkpoint
    pretrained_model_name = "model_epoch_1_train_loss_8.9776.pt",
    use_saved_epoch = True,

    use_grad_checkpoint = False, # use gradient checkpointing to save memory
    use_amp = False, # use auto mixed precision for training
):
    if logdir is not None:
        logdir = f"{logdir}/{model_name}/autoencoder/"
    if pretrained_dir is not None:
        pretrained_dir = f"{pretrained_dir}/{model_name}/autoencoder/"

    np.set_printoptions(formatter={"float": "{: 0.3f}".format}, suppress=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"running on device: {device}")

    train_loader = get_loader(train_data_dir, False, 1, model_type="autoencoder",
                              to_one_hot_y=False, roi_x=roi_x, roi_y=roi_y, batch_size=batch_size, num_workers=n_workers, with_label=True)
    valid_loader = get_loader(valid_data_dir, True, 1, model_type="autoencoder",
                              to_one_hot_y=False, roi_x=roi_x, roi_y=roi_y, batch_size=batch_size, num_workers=n_workers, with_label=True)
    
    print("Batch size is:", batch_size, "epochs", max_epochs)

    if model_name == "SwinPyramidResidualUNet":
        model = SwinPyramidResidualUNetAE(
            in_channels=5,
            n_classes=1, 
            base_channels=base_channels,
            window_size=7,
            norm="instance",
        )
    elif model_name == "SwinSeperatedResidualUNet":
        model = SwinSeperatedResidualUNetAE(
            in_channels=5,
            n_classes=1,
            base_channels=base_channels,
            swin_depth=2,
            window_size=7,
            norm="instance",
        )
    elif model_name == "BaseUNetAutoEncoder":
        model = BaseUNetAutoEncoder(
            in_channels=5, 
            n_classes=1,
            base_channels=base_channels,
            norm="instance",
        )

    start_epoch = 0

    if load_pretrained:
        model_dict = torch.load(
            os.path.join(pretrained_dir, pretrained_model_name), 
            weights_only=False
        )
        model.load_state_dict(model_dict["state_dict"])
        if use_saved_epoch:
            start_epoch = model_dict["epoch"]
        print("Using pretrained weights")

    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total trainable parameters count", total_trainable_params)
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters count", total_params)
    
    model.to(device)

    criterion = CombinedReconstructionLoss(l1_weight=0.8, ssim_weight=0.2, ssim_kwargs={"dynamic_data_range":True})

    ssim_metric = SSIMMetric(dynamic_data_range=True)
    psnr_metric = PSNRMetric(dynamic_data_range=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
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
        model=model,
        train_loader=train_loader,
        val_loader=valid_loader,
        optimizer=optimizer,
        loss_func=criterion,
        ssim_metric=ssim_metric,
        psnr_metric=psnr_metric,
        use_amp=use_amp,
        logdir=logdir,
        val_every=val_every,
        save_best_checkpoint=save_checkpoint,
        scheduler=scheduler,
        start_epoch=start_epoch,
        max_epochs=max_epochs,
        device=device,
    )

    # return

    from utils.utils import AverageMeter
    from visual.visualize import save_autoencoder_visualization
    test_loader = get_loader(test_data_dir, True, 1, model_type="autoencoder",
                            to_one_hot_y=False, roi_x=roi_x, roi_y=roi_y, batch_size=batch_size, num_workers=n_workers, with_label=True)

    model.eval()
    run_loss = AverageMeter()
    run_ssim = AverageMeter()
    run_psnr = AverageMeter()
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            
            x, target = batch["image"], batch["label"]
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True)

            with torch.autocast(device_type=torch.device(device).type, enabled=use_amp):
                out = model(x)
                loss = criterion(out, target)

            # Metrics are calculated outside autocast
            # because they already internally use float32.
            batch_ssim = ssim_metric(
                out,
                target,
            )

            batch_psnr = psnr_metric(
                out,
                target,
            )

            print(f"Test Batch {i}: Loss: {loss.item():.4f}, SSIM: {batch_ssim.item():.4f}, PSNR: {batch_psnr.item():.4f}")

            run_loss.update(loss.item(), x.shape[0])
            run_ssim.update(batch_ssim.item(), x.shape[0])
            run_psnr.update(batch_psnr.item(), x.shape[0])

            print(f"Test Results: Loss: {run_loss.avg:.4f}, SSIM: {run_ssim.avg:.4f}, PSNR: {run_psnr.avg:.4f}")

            for j in range(x.shape[0]):
                save_autoencoder_visualization(
                    original=target,
                    reconstruction=out,
                    save_dir=f"./outputs/{model_name}/autoencoder/test_visualization/",
                    epoch=i+1,
                    sample_index=j+1,
                )

if __name__ == "__main__":
    main()
