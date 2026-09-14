import os
from pathlib import Path
import time
from typing import Any, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch.amp import GradScaler, autocast

from utils.utils import AverageMeter
from utils.metrics import DiceMetric, SSIMMetric, PSNRMetric
from visual.visualize import save_autoencoder_visualization


def train_epoch(model: nn.Module,
                loader: torch.utils.data.DataLoader,
                optimizer: torch.optim.Optimizer,
                epoch: int,
                loss_func: nn.Module,
                device: str | torch.device,
                max_epochs: int, 
                use_amp: bool, 
                scaler: GradScaler | None,
                grad_clip: float | None = None,
) -> int | np.typing.NDArray[Any]:
    
    model.train()
    run_loss = AverageMeter()
    start_time = time.time()

    for idx, batch_data in enumerate(loader):
        data, target = batch_data["image"], batch_data["label"]
        # print(f"{data.shape=}, {target.shape=}")
        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast(device_type=torch.device(device).type, enabled=use_amp):
            reconstruction = model(data)
            loss = loss_func(reconstruction, target)

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    grad_clip
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    grad_clip
                )
            optimizer.step()

        run_loss.update(loss.detach().item(), n=data.shape[0])

        print(
            "\rEpoch {}/{} {}/{}".format(epoch+1, max_epochs, idx+1, len(loader)),
            "loss: {:.4f}".format(run_loss.avg),
            "time {:.2f}s".format(time.time() - start_time),
            end=''
        )
        start_time = time.time()
        
    print()
    return run_loss.avg


@torch.no_grad()
def val_epoch(model: nn.Module,
              loader: torch.utils.data.DataLoader,
              epoch: int,
              loss_func: nn.Module,
              ssim_metric: SSIMMetric,
              psnr_metric: PSNRMetric,
              device: str | torch.device,
              max_epochs:int,
              use_amp: bool,
              save_dir: str | Path | None = None,
) -> float | np.typing.NDArray[Any]:
    
    start_time = time.time()
    model.eval()
    run_loss = AverageMeter()
    run_ssim = AverageMeter()
    run_psnr = AverageMeter()

    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            data, target = batch_data["image"], batch_data["label"]
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

            with autocast(device_type=torch.device(device).type, enabled=use_amp):
                reconstructions = model(data)
                loss = loss_func(reconstructions, target)

            # Metrics are calculated outside autocast
            # because they already internally use float32.
            batch_ssim = ssim_metric(
                reconstructions,
                target,
            )

            batch_psnr = psnr_metric(
                reconstructions,
                target,
            )

            run_loss.update(
                loss.item(),
                data.shape[0],
            )

            run_ssim.update(
                batch_ssim.item(),
                data.shape[0],
            )

            run_psnr.update(
                batch_psnr.item(),
                data.shape[0],
            )

            print(
                "\rVal {}/{} {}/{}".format(epoch+1, max_epochs, idx+1, len(loader)),
                f"loss: {run_loss.avg:.3f} ",
                f"SSIM: {run_ssim.avg:.3f} ",
                f"PSNR: {run_psnr.avg:.2f} ",
                ", time {:.2f}s".format(time.time() - start_time),
                end=''
            )
            if save_dir is not None and idx < data.shape[0]:
                save_autoencoder_visualization(
                    original=target,
                    reconstruction=reconstructions,
                    save_dir=save_dir,
                    epoch=epoch,
                    sample_index=idx
                )
                
            start_time = time.time()

    print()
    return (run_loss.avg, run_ssim.avg, run_psnr.avg)


def save_checkpoint(model: nn.Module,
                    epoch: int,
                    logdir: str,
                    filename: str="model.pt",
                    best_acc: int=0,
                    optimizer: torch.optim.Optimizer | None=None, 
                    scheduler: torch.optim.lr_scheduler._LRScheduler | None=None
) -> None:
    state_dict = model.state_dict()
    save_dict = {"epoch": epoch, "best_acc": best_acc, "state_dict": state_dict}
    if optimizer is not None:
        save_dict["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        save_dict["scheduler"] = scheduler.state_dict()
    filename = os.path.join(logdir, filename)
    torch.save(save_dict, filename)
    print("Saving checkpoint", filename)


def run_training(
    model,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_func: nn.Module,
    ssim_metric: SSIMMetric,
    psnr_metric: PSNRMetric,
    use_amp: bool=False,
    logdir: str | None=None,
    val_every: int=1,
    save_best_checkpoint: bool=True,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    start_epoch: int=0,
    max_epochs: int=300,
    device: torch.types.Device = "cuda",
) -> float:
    writer = None
    if logdir is not None:
        writer = SummaryWriter(log_dir=logdir)
        print("Writing Tensorboard logs to ", logdir)

    scaler = None
    if use_amp:
        scaler = GradScaler(device=device)
        
    val_min_loss = np.inf
    train_min_loss = np.inf
    for epoch in range(start_epoch, max_epochs):
        print(time.ctime(), "Epoch:", epoch+1)
        epoch_time = time.time()
        train_loss = train_epoch(
            model, train_loader, optimizer, epoch, loss_func, device, max_epochs, use_amp, scaler, None
        )
        print(
            "Final training  {}/{}".format(epoch+1, max_epochs),
            "loss: {:.4f}".format(train_loss),
            "time {:.2f}s".format(time.time() - epoch_time),
            # f"LR scheduler {scheduler.get_last_lr() if scheduler is not None else 0.}, ",
            f"LR {optimizer.param_groups[0]['lr']}"
        )
        if writer is not None:
            writer.add_scalar("train_loss", train_loss, epoch)
            writer.add_scalar("Learning_Rate", optimizer.param_groups[0]['lr'], epoch)
            writer.add_scalar("Epoch_Time", time.time() - epoch_time, epoch)

        if train_loss < train_min_loss:
            train_min_loss = train_loss
            save_checkpoint(
                model, epoch, logdir, filename=f"model_epoch_{epoch+1}_train_loss_{train_min_loss:.4f}.pt", 
                best_acc=train_min_loss
            )

        if (epoch + 1) % val_every == 0:
            epoch_time = time.time()
            val_loss, val_ssim, val_psnr = val_epoch(
                model,
                val_loader,
                epoch,
                loss_func,
                ssim_metric,
                psnr_metric,
                device,
                max_epochs,
                use_amp,
                save_dir=f"{logdir}/visualization" if logdir is not None else None,
            )

            print(
                "Final validation stats {}/{}".format(epoch+1, max_epochs),
                ", Loss:",
                val_loss,
                ", time {:.2f}s".format(time.time() - epoch_time),
            )

            if writer is not None:
                writer.add_scalar("Mean_Val_Loss", val_loss, epoch)
                writer.add_scalar("Mean_Val_SSIM", val_ssim, epoch)
                writer.add_scalar("Mean_Val_PSNR", val_psnr, epoch)

            if val_loss < val_min_loss:
                print("new best ({:.6f} --> {:.6f}). ".format(val_min_loss, val_loss))
                val_min_loss = val_loss
                if logdir is not None and save_best_checkpoint:
                    save_checkpoint(
                        model, epoch, logdir, filename=f"model_epoch_{epoch+1}_val_loss_{val_min_loss:.4f}.pt", 
                        best_acc=val_min_loss
                    )

        if scheduler is not None:
            scheduler.step()

    print("Training Finished !, Best Loss: ", val_min_loss)

    return train_min_loss
