# Chronic-Subdural

A deep-learning pipeline for 2.5D segmentation of chronic subdural hematoma CT studies. The project prepares NIfTI CT and label data, compares autoencoder architectures, trains a five-class segmentation model with a separate midline-shift branch, and performs patient-level inference with voxel-volume and midline-shift measurements.

## Features

- Largest-component cropping of CT brain/head regions
- 2.5D patch extraction with approximately 4.8 mm spacing between input slices
- Patient-level train, validation, and test splitting
- CNN–Swin hybrid residual U-Net architectures
- Center-slice autoencoder reconstruction
- Five-class main segmentation
- Two-channel skull and ventricular midline segmentation
- Midline shift calculation in millimeters
- Automated segmentation in under 2 seconds per CT scan on average
- TensorBoard monitoring and checkpoint saving
- NIfTI and CSV inference outputs
- Optional 3D visual inspection

### Annotation and inference efficiency

For CT studies containing approximately 120 axial slices on average, manual annotation required about 30 minutes per scan. The trained model processed the same type of CT study in under 2 seconds per scan on average.

| Procedure | Mean time per scan | Mean time per axial slice |
|---|---:|---:|
| Manual annotation | 30 minutes | 15 seconds |
| Automated model inference | Under 2 seconds | Under 0.017 seconds |

Using the average observed values, automated inference produced an approximately 900-fold reduction in wall-clock time relative to manual annotation. These measurements describe the observed workflows and may vary with annotation complexity, computational hardware, number of slices, preprocessing, and input/output operations.

## Model Output Examples

<div>
  <img src="assets/out_images/Figure_2.png" alt="Input CT" width="30%">
  <img src="assets/out_images/Figure_1.png" alt="Main segmentation prediction" width="30%">
</div>
<div>
  <img src="assets/out_images/Figure_4.png" alt="Input CT" width="30%">
  <img src="assets/out_images/Figure_3.png" alt="Main segmentation prediction" width="30%">
</div>
<div>
  <img src="assets/out_images/Figure_6.png" alt="Input CT" width="30%">
  <img src="assets/out_images/Figure_5.png" alt="Main segmentation prediction" width="30%">
</div>
<div>
  <img src="assets/out_images/Figure_8.png" alt="Input CT" width="30%">
  <img src="assets/out_images/Figure_7.png" alt="Main segmentation prediction" width="30%">
</div>
<div>
  <img src="assets/out_images/Figure_10.png" alt="Input CT" width="30%">
  <img src="assets/out_images/Figure_9.png" alt="Main segmentation prediction" width="30%">
  <img src="assets/out_images/Figure_11.png" alt="Midlines segmentation prediction" width="30%">
</div>
<div>
  <img src="assets/out_images/Figure_14.png" alt="Input CT" width="30%">
  <img src="assets/out_images/Figure_12.png" alt="Main segmentation prediction" width="30%">
  <img src="assets/out_images/Figure_13.png" alt="Midlines segmentation prediction" width="30%">
</div>
<div>
  <img src="assets/out_images/Figure_16.png" alt="Input CT" width="30%">
  <img src="assets/out_images/Figure_15.png" alt="Main segmentation prediction" width="30%">
  <img src="assets/out_images/Figure_17.png" alt="Midlines segmentation prediction" width="30%">
</div>
<div>
  <img src="assets/out_images/Figure_19.png" alt="Input CT" width="30%">
  <img src="assets/out_images/Figure_18.png" alt="Main segmentation prediction" width="30%">
  <img src="assets/out_images/Figure_20.png" alt="Main segmentation prediction" width="30%">
</div>

## Project Structure

```text
src/
├── data/             Data loaders and runtime transforms
├── inference.py      Volume inference and measurement pipeline
├── label/            Manual-label preparation and labeling utilities
├── network/          CNN, Swin, residual U-Net, and model visualization code
├── postprocess/      Midline shift and island post-processing
├── preprocess/       Cropping, patching, dataset construction, and splitting
├── train_ae.py       Autoencoder training entry point
├── train_segmentor.py Segmentor training entry point
├── utils/            Trainers, losses, metrics, scheduler, and weight loading
└── visual/           Training and validation visualization utilities
```

## Dataset Preparation

The raw data is expected to contain patient and modality directories. Segmentor data require:

```text
patient_1/
└── modality_1/
    ├── brain.nii.gz
    ├── label.nii.gz
    └── midline_label.nii.gz
```

### Cropping

The preprocessing pipeline converts input volumes to closest canonical orientation with `nibabel.as_closest_canonical()`. It identifies a 3D, 26-connected largest component using CT voxels in the $[0,100]$ HU range. The resulting crop box is applied to the CT and, when available, all label volumes. The affine matrix is updated to the cropped origin. The default safe margin is zero voxels.

### 2.5D patch extraction

Axial windows contain five slices:

```text
[-2 × step, -1 × step, 0, +1 × step, +2 × step]
```

The slice index step is calculated from the target physical spacing:

$$
\text{step}=\max\left(1, \operatorname{round}\left(\frac{4.8}{z\_spacing}\right)\right)
$$

`step` is based on the NIfTI axial voxel spacing. Indices outside the volume are clamped, providing edge replication. Window arrays have shape $(N,H,W,5)$ before the data loader transposes them to $(N,5,H,W)$.

For autoencoding, the target is the center CT slice. For segmentation, the target is the center segmentation slice and the center two-channel midline slice.

### Patient-level split

The default split is:

| Split | Ratio |
|---|---:|
| Training | 90% |
| Validation | 5% |
| Test | 5% |

Patients are shuffled before splitting, so all windows from one patient remain in the same split. The segmentor dataset builder normalizes supplied ratios if they do not sum to one.

## Data Loader and Runtime Augmentation

`src/data/pipeline.py` loads files named `window*.nii.gz` together with matching `label*.nii.gz` and `midline_label*.nii.gz` files.

### Training transforms

1. Clip CT intensities to $[-50,150]$ HU.
2. Add symmetric square padding.
3. Resize images and labels to the ROI size, default $256 \times 256$.
4. Pad spatial dimensions by 20 pixels and apply a random ROI crop.
5. Randomly flip along spatial axis 0 with probability 0.5.
6. Normalize non-zero CT voxels using global mean and standard deviation.
7. Randomly scale intensity by $\pm10\%$.
8. Randomly shift intensity by $\pm10\%$.
9. Add Gaussian noise with mean zero and standard deviation 0.1.

Validation and test modes use no random spatial cropping or intensity augmentation.

### Tensor shapes

| Item | Shape |
|---|---:|
| CT input | $(B,5,256,256)$ |
| Autoencoder target | $(B,1,256,256)$ |
| Main segmentation target | $(B,5,256,256)$ |
| Midline target | $(B,2,256,256)$ |

When no one-hot encoding is requested, the center CT slice is returned directly. Segmentor labels are one-hot encoded for the five main classes and contain two channels for the midline labels.

### Main label classes

| ID | Class |
|---:|---|
| 0 | Background |
| 1 | Brain |
| 2 | Hematoma |
| 3 | Lateral ventricles |
| 4 | Air |

## Network Architecture

The final segmentor is `SwinResidualUNetDeepSegmentor`. It combines:

- A residual CNN encoder with five progressively downsampling stages
- A lightweight SwinV2-style encoder producing features over five stages
- CNN and Swin feature fusion in residual decoder blocks
- Skip connections at matching resolutions
- An additional residual decoder refinement after each fusion stage
- One five-class segmentation head
- One three-convolution midline head followed by a two-channel output

With the default configuration (`base_channels=16`, `in_channels=5`, `n_classes=5`):

- Input: $(B,5,256,256)$
- Main segmentation output: $(B,5,256,256)$
- Midline output: $(B,2,256,256)$
- Total parameters: **14,145,159**
- Trainable parameters: **14,145,159** before branch-specific freezing

The encoder reduces the spatial resolution through $256 \rightarrow 128 \rightarrow 64 \rightarrow 32 \rightarrow 16$, while the decoder restores the original $256 \times 256$ resolution. Additional `ResidualCNNEncoder` and `SwinPyramidResidualUNetAE` implementations are available for architecture comparison.

## Training hardware

Training was performed on a laptop workstation equipped with an **NVIDIA GeForce RTX 4060 Laptop GPU** with **8 GB of VRAM**. CUDA-enabled PyTorch was used to accelerate model training and validation. The supplied batch sizes should be adjusted if running with a GPU of smaller VRAM capacity or with a larger input resolution.

## Four-Phase Training Process

### Phase 1 — Autoencoder Architecture Selection

Train several small autoencoder architectures to identify a suitable CNN–Swin reconstruction backbone.

Architectures include:

- `BaseUNetAutoEncoder`
- `SwinSeperatedResidualUNetAE`
- `SwinPyramidResidualUNetAE`
- `SwinMixedResidualUNetAE`

The default phase-1 candidate uses five input slices and reconstructs the center slice. Architecture selection is based on reconstruction loss, SSIM, and PSNR on validation data.

### Phase 2 — Hyperparameter Selection

For the selected `SwinSeperatedResidualUNet` architecture, evaluate:

- Learning rate and warmup schedule
- Batch size
- Weight decay
- Optimizer choice
- Base channel count
- Swin depth and window size
- Reconstruction loss weighting
- Validation frequency

The implemented configurations support Adam, AdamW, and SGD with Nesterov momentum. TensorBoard logs and checkpoints make validation loss, SSIM, PSNR, learning rate, and epoch time directly comparable.

### Phase 3 — Autoencoder Training

Run:

```bash
python src/train_ae.py
```

Default settings:

| Setting | Default |
|---|---:|
| Model | `SwinSeperatedResidualUNet` |
| Base channels | 16 |
| Input channels | 5 |
| Output channels | 1 |
| Batch size | 22 |
| Epochs | 10 |
| Optimizer | AdamW |
| Learning rate | $10^{-4}$ |
| Warmup start learning rate | $10^{-3}$ |
| Warmup epochs | 4 |
| Weight decay | $10^{-5}$ |
| ROI | $256 \times 256$ |
| Workers | 4 |

The reconstruction loss is:

$$
L_{AE}=0.8L_{1}+0.2(1-\mathrm{SSIM})
$$

The code reports dynamic-range SSIM and PSNR. The default scheduler is linear warmup followed by cosine annealing. Best training-loss and validation-loss checkpoints are saved automatically.

### Phase 4 — Segmentor Training

Run:

```bash
python src/train_segmentor.py
```

The default final segmentor is `SwinResidualUNetDeepSegmentor` with 16 base channels.

#### Main segmentation branch

Train the five-class segmentation head first:

- Freeze the midline head
- Use softmax logits
- Combine Dice and cross entropy
- $L_{main}=0.7L_{Dice}+0.3L_{CE}$
- Default batch size: 15
- Default epochs: 10
- Default learning rate: $10^{-4}$
- Default warmup starting learning rate: $10^{-6}$

The default function settings use the generalized Dice loss with the background included. The executable entry point currently launches the `mls` branch and loads a saved main-branch checkpoint.

#### Midline segmentation branch

After the main branch is trained, train the midline branch:

- Freeze CNN encoders and decoder blocks
- Freeze the five-class head
- Train only the midline head
- Use sigmoid logits
- Combine Tversky/Dice and binary cross entropy
- $L_{MLS}=1.0L_{Dice}+10.0L_{BCE}$
- Default batch size: 64
- Default epochs: 10
- Default learning rate: $10^{-4}$
- Midline warmup starting learning rate: $10^{-3}$

The midline branch predicts skull and ventricular midline channels.

### Checkpoints and TensorBoard

Checkpoints contain:

- Current epoch
- Best accuracy field
- Model `state_dict`
- Optimizer `state_dict`
- Scheduler `state_dict` when a scheduler is used

Example checkpoint filename:

```text
model_epoch_10_val_loss_2.2042.pt
```

TensorBoard logs are stored below the configured `logdir`:

```bash
tensorboard --logdir runs/train
```

The trainer logs training loss, validation loss, Dice metrics, learning rate, and epoch timing. Autoencoder runs also log SSIM and PSNR.

## Usage

### 1. Install the environment

Create a Python environment and install the project dependencies. Dependencies observed in the source include PyTorch, torchvision, NumPy, NiBabel, Pillow, SciPy, pandas, SimpleITK, scikit-learn, Matplotlib, tqdm, and TensorBoard.

### 2. Prepare data

Place the CT and label NIfTI files under `dataset/` and use the `src/preprocess` utilities to:

- crop CT and labels
- extract five-slice 2.5D windows
- create center-slice targets
- split data at patient level

The current default directories are:

```text
dataset/auto_dataset/train
dataset/auto_dataset/valid
dataset/auto_dataset/test
dataset/seg_dataset/train
dataset/seg_dataset/valid
dataset/seg_dataset/test
```

### 3. Train the autoencoder

Edit the hyperparameters in `src/train_ae.py` if needed, then run:

```bash
python src/train_ae.py
```

### 4. Train the segmentor

Set the correct pretrained checkpoint and branch in `src/train_segmentor.py`, then train the main segmentation branch:

```python
main(train_branch="main", base_channels=16)
```

After saving the main checkpoint, train the midline branch:

```python
main(train_branch="mls", base_channels=16, batch_size=64)
```

### 5. Run inference

Inference can be started by calling `inference.main()`:

```python
import inference

inference.main(
    in_path="path/to/scan.nii.gz",
    out_dir="path/to/output",
    visualize=True,
    save_out_files=True,
    verbose=True,
    pretrained_dir="runs/train/phase8/SwinResidualUNetDeepSegmentor/mls/dice_sum/model_epoch_8_val_loss_124.9744.pt",
)
```

For dataset-level inference:

```python
import inference

inference.dataset_inference(
    dataset_dir="dataset/cropped",
    out_dir="dataset/cropped_out",
    visualize=False,
    save_out_files=True,
    save_log=True,
)
```

## Inference Process

1. Load the CT and convert it to closest canonical orientation.
2. Crop the largest 0–100 HU connected component.
3. Extract five-slice windows at approximately 4.8 mm spacing.
4. Clip, resize, and normalize each patch.
5. Predict five main segmentation classes and two midline channels.
6. Reconstruct the axial predictions into the cropped 3D volume.
7. Remove small/duplicate islands and retain midline labels only on slices containing ventricles.
8. Fit PCA lines to skull and ventricular midline masks.
9. Calculate the mean absolute midline shift in millimeters.
10. Calculate class volumes and ratios.

## Inference Outputs

When `save_out_files=True`, inference writes:

```text
cropped_ct.nii.gz
label_out.nii.gz
midline_label.nii.gz
```

For dataset inference, `volumes_out.csv` contains:

- Patient ID
- Scan ID
- Background volume
- Brain volume
- Hematoma volume
- Lateral ventricle volume
- Air volume
- Hematoma-to-brain ratio
- Ventricle-to-brain ratio
- Mean midline shift

Volumes are reported in milliliters using the NIfTI affine determinant. The midline shift is reported in millimeters.

## Dataset and test-set evaluation

| Cohort | Patients | Scans/modalities |
|---|---:|---:|
| Normal controls | 70 | 76 |
| Chronic subdural hemorrhage | 336 | 982 |
| **Total** | **406** | **1,058** |

The final model was evaluated on the held-out test set (5% of the full dataset) after 10 training epochs.

### Test-set segmentation metrics

| Class | Mean Dice |
|---|---:|
| Background | 88.59% |
| Brain parenchyma | 94.86% |
| Subdural hemorrhage | 77.78% |
| Lateral ventricles | 78.33% |
| Air pockets | 73.39% |
| **Mean** | **82.59%** |

| Midline target | Mean heatmap Dice |
|---|---:|
| Skull midline | 21.04% |
| Ventricular midline | 21.10% |
| **Mean midlines** | **21.07%** |

#### Foreground segmentation evaluation (all segments except the background)

| Metric | Mean | Std | Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| Foreground macro Dice | 0.675292 | 0.106763 | 0.677379 | 0.415016 | 0.914666 |
| Foreground macro IoU | 0.603162 | 0.096977 | 0.616390 | 0.360795 | 0.846505 |
| Foreground macro sensitivity | 0.893270 | 0.035171 | 0.894234 | 0.817077 | 0.957894 |
| Foreground macro precision | 0.660350 | 0.103689 | 0.674684 | 0.409623 | 0.885086 |
| Foreground macro specificity | 0.994843 | 0.002581 | 0.995481 | 0.985202 | 0.997860 |
| Foreground macro HD95 (mm) | 23.542148 | 17.089595 | 25.193869 | 2.682737 | 52.993287 |
| Foreground macro ASSD (mm) | 10.393192 | 10.139546 | 6.202604 | 0.739882 | 31.369342 |
| Foreground macro relative volume error (%) | 493.971603 | 1745.140420 | 16.965016 | -11.046878 | 11944.935522 |

#### Midline shift (MLS) evaluation

| Statistic | Value |
|---|---:|
| N | 51 |
| MAE (mm) | 6.013380 |
| RMSE (mm) | 11.052995 |
| Median absolute error (mm) | 1.864228 |
| Mean signed error (mm) | 3.844439 |
| Signed error SD (mm) | 10.465981 |
| Pearson $r$ | 0.320523 |
| Pearson $p$ | 0.021841539 |
| Spearman $\rho$ | 0.506394 |
| Spearman $p$ | 0.000149781 |
| ICC(2,1) | 0.225643 |
| Bland–Altman bias (mm) | 3.844439 |
| Bland–Altman lower 95% limit (mm) | -16.668885 |
| Bland–Altman upper 95% limit (mm) | 24.357762 |
<div>
  <img src="assets/test_set_eval/bland_altman.png" alt="bland altman" width="50%">
</div>

### Whole Dataset segmentation metrics
#### Foreground segmentation evaluation (all labels except the background)

| Metric | Mean | Std | Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| Foreground macro Dice | 0.679826 | 0.093855 | 0.680969 | 0.390702 |  0.919083 |
| Foreground macro IoU | 0.607661 | 0.083670 | 0.616651 | 0.340742 | 0.852835 |
| Foreground macro sensitivity | 0.895251 | 0.057970 | 0.906631 | 0.528959 | 0.997398 |
| Foreground macro precision | 0.662330 | 0.088982 | 0.671234 | 0.364698 | 0.931585 |
| Foreground macro specificity | 0.994479 | 0.002598 | 0.995031 | 0.969477 | 0.998307 |
| Foreground macro HD95 (mm) | 27.910518 | 19.410570 | 30.454605 | 1.146742 | 82.832656 |
| Foreground macro ASSD (mm) | 12.230023 | 11.191752 | 10.465098 | 0.248306 | 55.261649 |
| Foreground macro relative volume error (%) | 2449.397562 | 30938.722037 | 27.927207 | -37.939026 | 890072.086600 |

#### Midline shift (MLS) evaluation

| Statistic | Value |
|---|---:|
| N | 1055 |
| MAE (mm) | 4.54572804792981 |
| RMSE (mm) | 8.368287669868941 |
| Median absolute error (mm) | 2.309680283438703 |
| Mean signed error (mm) | 2.064141619730754 |
| Signed error SD (mm) | 8.113566167962087 |
| Pearson $r$ | 0.41666857263808016 |
| Pearson $p$ | 1.465810269834235e-45 |
| Spearman $\rho$ | 0.48115591520822804 |
| Spearman $p$ | 3.1275355768016043e-62 |
| ICC(2,1) | 0.32457568460374964 |
| Bland–Altman bias (mm) | 2.064141619730754 |
| Bland–Altman lower 95% limit (mm) | -13.838448069474936 |
| Bland–Altman upper 95% limit (mm) | 17.966731308936446 |
<div>
  <img src="assets/all_eval/bland_altman.png" alt="bland altman" width="50%">
</div>

## Model Output Examples
### Main Segmentation

<div>
  <img src="assets/out_images/main_epoch_010_sample_000.png" alt="Main segmentation" width="90%">
  <img src="assets/out_images/main_epoch_010_sample_008.png" alt="Main segmentation" width="90%">
  <img src="assets/out_images/main_epoch_010_sample_009.png" alt="Main segmentation" width="90%">
</div>

### Midline Segmentation

<div>
  <img src="assets/out_images/ml_epoch_008_sample_011.png" alt="Midline segmentation" width="90%">
  <img src="assets/out_images/ml_epoch_008_sample_037.png" alt="Midline segmentation" width="90%">
  <img src="assets/out_images/ml_epoch_008_sample_044.png" alt="Midline segmentation" width="90%">
</div>

### Autoencoder Reconstruction

<div>
  <img src="assets/out_images/ae_epoch_004_sample_009.png" alt="Autoencoder reconstruction" width="90%">
  <img src="assets/out_images/ae_epoch_004_sample_011.png" alt="Autoencoder reconstruction" width="90%">
  <img src="assets/out_images/ae_epoch_004_sample_013.png" alt="Autoencoder reconstruction" width="90%">
</div>

## Visualization Utilities

- `visual/visualize.py` saves autoencoder, segmentation, and midline training images
- `network/visualize.py` provides model and attention visualization utilities
- `inference_visualizer.py` provides an interactive axial 3D volume viewer
- Training outputs are also available through TensorBoard

## License

This project is proprietary software. Its source code, trained model weights, configurations, and documentation are protected by copyright and may not be used, reproduced, modified, distributed, or publicly accessed without prior written permission.

See [`LICENSE`](LICENSE) for the complete license terms. Third-party software and libraries remain subject to their applicable original licenses.

## Contact

- **Email:** sam.zmn99@gmail.com
- **GitHub:** https://github.com/samzmn
- **Repository:** https://github.com/samzmn/Chronic-Subdural

