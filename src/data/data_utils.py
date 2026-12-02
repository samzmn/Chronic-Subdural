import os
from pathlib import Path
from typing import Dict, Union, Tuple, Sequence, Literal
import nibabel as nib
import numpy as np
from numpy.typing import NDArray, ArrayLike, DTypeLike
import torch
from PIL import Image


def load_nifti(path: str, dtype: np.typing.DTypeLike=np.float32) -> Tuple[NDArray, NDArray]:
    img = nib.load(path)
    img: nib.Nifti1Image = nib.as_closest_canonical(img)
    return img.get_fdata().astype(dtype), img.affine, img.header


class LoadImaged:
    def __init__(self, keys, n_classes, to_one_hot_y=True):
        self.keys = keys
        self.n_classes = n_classes
        self.to_one_hot_y = to_one_hot_y

    def _load_nifti(self, path: str, dtype: np.typing.DTypeLike=np.float32) -> Tuple[NDArray, NDArray]:
        img = nib.load(path)
        img = nib.as_closest_canonical(img)
        return img.get_fdata().astype(dtype), img.affine

    def __call__(self, data: Dict[str, Union[list[str]|str]]):
        for key in self.keys:
            value = data[key]

            if not isinstance(value, str):
                raise ValueError(f"Expected str for key '{key}', got {type(value)}")

            if key == "image":
                img, aff = self._load_nifti(value, np.float32)
                img = np.transpose(img, (2, 0, 1))
                data[key] = img
                data["affine"] = aff
                data["id"] = str(Path(value).parent.name)
            elif key == "label": 
                lebel, aff = self._load_nifti(value, np.float32)
                if self.to_one_hot_y:
                    # Label to one-hot (N_classe, H, W)
                    label = lebel.astype(np.int64)
                    one_hot = np.eye(self.n_classes, dtype=np.uint8)[label]
                    data[key] = np.moveaxis(one_hot, -1, 0)

                    np.testing.assert_array_equal(label, np.argmax(data[key], axis=0))
                else:
                    data[key] = img[np.newaxis, ...] # Add channel dimension 
                    
            else: # "mls_label"
                mls_label, aff = self._load_nifti(value, np.float32)
                data[key] = mls_label.transpose((2, 0, 1))

        return data


class WindowClipd:
    def __init__(self, keys, window_min, window_max):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.window_min = window_min
        self.window_max = window_max

    def __call__(self, data: Dict):
        for key in self.keys:
            data[key] = np.clip(data[key], self.window_min, self.window_max)

        return data
    

class SpatialSquareAutoPadd:
    def __init__(
        self,
        keys,
        safe_margin=0,
        mode="constant",
        constant_value: float | int | None = None,
    ):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.safe_margin = safe_margin
        self.mode = mode
        self.constant_value = constant_value

    def _compute_pad_width(self, spatial_shape):
        """
        Compute symmetric padding to make the image square.

        Parameters
        ----------
        spatial_shape : tuple
            Spatial shape (H, W).

        Returns
        -------
        tuple
            ((pad_h_before, pad_h_after),
             (pad_w_before, pad_w_after))

        Example
        -------
        current = (70, 80)
        target = (80, 80)

        Returns:
            ((5, 5), (0, 0))
        """
        if len(spatial_shape) != 2:
            raise ValueError(
                f"Expected a 2D spatial shape (H, W), got {spatial_shape}"
            )

        h, w = spatial_shape

        if h <= 0 or w <= 0:
            raise ValueError(
                f"Spatial dimensions must be positive, got {(h, w)}"
            )

        target = max(h, w)

        # Difference that needs to be added in total.
        pad_h = target - h
        pad_w = target - w

        # Split as symmetrically as possible.
        pad_h_before = pad_h // 2
        pad_h_after = pad_h - pad_h_before

        pad_w_before = pad_w // 2
        pad_w_after = pad_w - pad_w_before

        # Add safe margin to all four sides.
        pad_h_before += self.safe_margin
        pad_h_after += self.safe_margin
        pad_w_before += self.safe_margin
        pad_w_after += self.safe_margin

        return (
            (pad_h_before, pad_h_after),
            (pad_w_before, pad_w_after),
        )

    def _pad(self, img):
        """
        Pad an image/label so its spatial dimensions become square.

        Supports:
            image: (C, H, W), e.g. (5, H, W)
            label: (H, W)
        """
        if img.ndim not in (2, 3):
            raise ValueError(
                f"Expected input with shape (H, W) or (C, H, W), "
                f"got shape {img.shape}"
            )

        spatial_shape = img.shape[-2:]
        pad_h, pad_w = self._compute_pad_width(spatial_shape)

        # Nothing to pad.
        if pad_h == (0, 0) and pad_w == (0, 0):
            return img

        # Build np.pad specification.
        if img.ndim == 2:
            pad_width = (
                pad_h,
                pad_w,
            )
        else:
            # Don't pad the channel dimension.
            pad_width = (
                (0, 0),
                pad_h,
                pad_w,
            )

        # For constant padding, determine the value from the image
        # if constant_value was not explicitly supplied.
        if self.mode == "constant":
            constant_value = self.constant_value

            if constant_value is None:
                constant_value = np.min(img)

            return np.pad(
                img,
                pad_width=pad_width,
                mode="constant",
                constant_values=constant_value,
            )

        return np.pad(
            img,
            pad_width=pad_width,
            mode=self.mode,
        )

    def __call__(self, data: Dict):
        for key in self.keys:
            if key not in data:
                raise KeyError(f"Key '{key}' not found in data")

            data[key] = self._pad(data[key])

        return data


class SpatialPadd:
    def __init__(
        self,
        keys,
        margin=0,
        mode="constant",
        constant_value: float | int | None = None,
    ):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.margin = margin
        self.mode = mode
        self.constant_value = constant_value

    def _compute_pad_width(self, spatial_shape):
        if len(spatial_shape) != 2:
            raise ValueError(
                f"Expected a 2D spatial shape (H, W), got {spatial_shape}"
            )

        h, w = spatial_shape

        if h <= 0 or w <= 0:
            raise ValueError(
                f"Spatial dimensions must be positive, got {(h, w)}"
            )

        # Add safe margin to all four sides.
        pad_h_before = self.margin
        pad_h_after = self.margin
        pad_w_before = self.margin
        pad_w_after = self.margin

        return (
            (pad_h_before, pad_h_after),
            (pad_w_before, pad_w_after),
        )

    def _pad(self, img):
        """
        Pad an image/label so its spatial dimensions.

        Supports:
            image: (C, H, W), e.g. (5, H, W)
            label: (H, W)
        """
        if img.ndim not in (2, 3):
            raise ValueError(
                f"Expected input with shape (H, W) or (C, H, W), "
                f"got shape {img.shape}"
            )

        spatial_shape = img.shape[-2:]
        pad_h, pad_w = self._compute_pad_width(spatial_shape)

        # Build np.pad specification.
        if img.ndim == 2:
            pad_width = (
                pad_h,
                pad_w,
            )
        else:
            # Don't pad the channel dimension.
            pad_width = (
                (0, 0),
                pad_h,
                pad_w,
            )

        # For constant padding, determine the value from the image
        # if constant_value was not explicitly supplied.
        if self.mode == "constant":
            constant_value = self.constant_value

            if constant_value is None:
                constant_value = np.min(img)

            return np.pad(
                img,
                pad_width=pad_width,
                mode="constant",
                constant_values=constant_value,
            )

        return np.pad(
            img,
            pad_width=pad_width,
            mode=self.mode,
        )

    def __call__(self, data: Dict):
        for key in self.keys:
            if key not in data:
                raise KeyError(f"Key '{key}' not found in data")

            data[key] = self._pad(data[key])

        return data
    

class SpatialResize:
    def __init__(
        self,
        keys,
        spatial_size: Sequence[int],
        mode: Literal["constant", "flex"],
    ):
        """
        Resize spatial dimensions to (H, W).

        Parameters
        ----------
        keys : str or list/tuple of str
            Keys in the data dictionary to resize.

        spatial_size : (H, W)
            Desired spatial size.

        mode : str
            Interpolation mode:
                - "image": bilinear interpolation
                - "label": nearest-neighbor interpolation

        Notes
        -----
        Supports:
            Image: (C, H, W)
            Label: (H, W)
        """
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.mode = mode

        if len(spatial_size) != 2:
            raise ValueError(
                f"spatial_size must be (H, W), got {spatial_size}"
            )

        self.spatial_size = tuple(int(x) for x in spatial_size)

    def _resize(self, img, mode="image"):
        if not isinstance(img, np.ndarray):
            raise TypeError(
                f"Expected numpy.ndarray, got {type(img)}"
            )

        if img.ndim not in (2, 3):
            raise ValueError(
                f"Expected shape (H, W) or (C, H, W), got {img.shape}"
            )

        target_h, target_w = self.spatial_size

        # PIL expects (W, H)
        interpolation = (
            Image.Resampling.NEAREST
            if mode == "label" or mode == "mls_label"
            else Image.Resampling.BILINEAR
        )

        if img.ndim == 2:
            # (H, W)
            resized = Image.fromarray(img).resize(
                (target_w, target_h),
                resample=interpolation,
            )
            return np.asarray(resized)

        # (C, H, W)
        channels = []

        for channel in img:
            resized = Image.fromarray(channel).resize(
                (target_w, target_h),
                resample=interpolation,
            )
            channels.append(np.asarray(resized))

        return np.stack(channels, axis=0)

    def __call__(self, data: Dict):
        for key in self.keys:
            if key not in data:
                raise KeyError(f"Key '{key}' not found in data")
            if self.mode == "constant":
                resize_mode = "image"
            else:
                resize_mode = key

            data[key] = self._resize(data[key], mode=resize_mode)

        return data
    

class SmoothLabeld:
    def __init__(self, keys, a_min=0.05, a_max=0.95):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.a_min = a_min
        self.a_max = a_max

    def __call__(self, data: Dict):
        for key in self.keys:
            data[key] = np.clip(data[key], self.a_min, self.a_max)

        return data


class NormalizeIntensityd:
    def __init__(
        self,
        keys,
        nonzero=True,
        channel_wise=True,
        eps=1e-8,
    ):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.nonzero = nonzero
        self.channel_wise = channel_wise
        self.eps = eps

    def _normalize(self, img):
        img = img.astype(np.float32)

        # img shape: (C, H, W, D)
        if self.channel_wise:
            out = np.empty_like(img)

            for c in range(img.shape[0]):
                channel = img[c]

                if self.nonzero:
                    mask = channel != 0

                    if np.any(mask):
                        mean = channel[mask].mean()
                        std = channel[mask].std()

                        out[c] = channel.copy()
                        out[c][mask] = (
                            channel[mask] - mean
                        ) / (std + self.eps)
                    else:
                        out[c] = channel

                else:
                    mean = channel.mean()
                    std = channel.std()

                    out[c] = (channel - mean) / (std + self.eps)

            return out

        else:
            if self.nonzero:
                mask = img != 0

                if np.any(mask):
                    mean = img[mask].mean()
                    std = img[mask].std()

                    out = img.copy()
                    out[mask] = (img[mask] - mean) / (std + self.eps)
                    return out

                return img

            mean = img.mean()
            std = img.std()

            return (img - mean) / (std + self.eps)

    def __call__(self, data: Dict):
        for key in self.keys:
            data[key] = self._normalize(data[key])

        return data
    

class ToTensord:
    def __init__(self, keys):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]

    def __call__(self, data: Dict):
        for key in self.keys:
            data[key] = np.ascontiguousarray(data[key])
            data[key] = torch.tensor(data[key], dtype=torch.float32)

        return data
    

class RandSpatialCropd:
    def __init__(
        self,
        keys,
        roi_size,
        random_center=True,
        random_size=False,
    ):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.roi_size = tuple(roi_size)
        self.random_center = random_center
        self.random_size = random_size

        if random_size:
            raise NotImplementedError(
                "random_size=True not implemented."
            )

    def _get_spatial_shape(self, img: NDArray) -> Tuple[int, int, int]:
        if img.ndim == 3:
            return img.shape[1:]  # H,W
        elif img.ndim == 2:
            return img.shape
        else:
            raise ValueError(f"Unsupported shape {img.shape}")

    def _compute_crop_slices(self, spatial_shape):
        starts = []
        ends = []

        for dim_size, roi_size in zip(
            spatial_shape,
            self.roi_size,
        ):
            # if roi > image dimension -> keep full dimension
            roi = min(roi_size, dim_size)

            if self.random_center:
                max_start = dim_size - roi

                if max_start > 0:
                    start = np.random.randint(
                        0,
                        max_start + 1,
                    )
                else:
                    start = 0
            else:
                start = max(
                    (dim_size - roi) // 2,
                    0,
                )

            end = start + roi

            starts.append(start)
            ends.append(end)

        return starts, ends

    def _crop(self, img, starts, ends):
        if img.ndim == 3:
            return img[
                :,
                starts[0]:ends[0],
                starts[1]:ends[1],
            ]

        elif img.ndim == 2:
            return img[
                starts[0]:ends[0],
                starts[1]:ends[1],
            ]

        raise ValueError(f"Unsupported ndim={img.ndim}")

    def __call__(self, data: Dict):
        reference = data[self.keys[0]]

        spatial_shape = self._get_spatial_shape(reference)

        starts, ends = self._compute_crop_slices(
            spatial_shape
        )

        for key in self.keys:
            data[key] = self._crop(
                data[key],
                starts,
                ends,
            )

        return data


class RandFlipd:
    def __init__(
        self,
        keys,
        prob=0.1,
        spatial_axis=None,
    ):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.prob = prob

        if spatial_axis is None:
            self.spatial_axis = None
        elif isinstance(spatial_axis, int):
            self.spatial_axis = [spatial_axis]
        else:
            self.spatial_axis = list(spatial_axis)

    @staticmethod
    def _flip_axis(arr, axis):
        idx = [slice(None)] * arr.ndim
        idx[axis] = slice(None, None, -1)
        return arr[tuple(idx)]
    
    def _flip(self, img):
        if self.spatial_axis is None:
            return img

        result = np.copy(img)

        for axis in self.spatial_axis:

            if result.ndim == 3:
                # channel-first image
                flip_axis = axis + 1

            elif result.ndim == 2:
                # label
                flip_axis = axis

            else:
                raise ValueError(
                    f"Unsupported ndim={result.ndim}"
                )

            result = np.flip(
                result,
                axis=flip_axis,
            )
            # result = self._flip_axis(result, flip_axis)

        return result

    def __call__(self, data: Dict):
        do_flip = np.random.rand() < self.prob

        if not do_flip:
            return data

        for key in self.keys:
            data[key] = self._flip(data[key])

        return data


class RandScaleIntensityd:
    def __init__(
        self,
        keys,
        factors,
        prob=0.1,
        channel_wise=False,
        dtype=np.float32,
    ):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.prob = prob
        self.channel_wise = channel_wise
        self.dtype = dtype

        if isinstance(factors, (int, float)):
            self.factor_min = -float(factors)
            self.factor_max = float(factors)
        else:
            self.factor_min = float(factors[0])
            self.factor_max = float(factors[1])

    def _sample_factor(self):
        return np.random.uniform(
            self.factor_min,
            self.factor_max,
        )

    def _scale(self, img):
        img = img.astype(self.dtype, copy=False)

        # channel-first image (C,H,W)
        if self.channel_wise:

            result = img.copy()

            for c in range(img.shape[0]):
                factor = self._sample_factor()

                result[c] *= (1.0 + factor)

            return result

        # one factor for all channels
        factor = self._sample_factor()

        return img * (1.0 + factor)

    def __call__(self, data: Dict):
        if np.random.random() >= self.prob:
            return data

        for key in self.keys:
            data[key] = self._scale(data[key])

        return data


class RandShiftIntensityd:
    def __init__(
        self,
        keys,
        offsets,
        prob=0.1,
        channel_wise=False,
    ):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.prob = prob
        self.channel_wise = channel_wise

        if isinstance(offsets, (int, float)):
            self.offset_min = -float(offsets)
            self.offset_max = float(offsets)
        else:
            self.offset_min = float(offsets[0])
            self.offset_max = float(offsets[1])

    def _sample_offset(self):
        return np.random.uniform(
            self.offset_min,
            self.offset_max,
        )

    def _shift(self, img):
        img = img.astype(np.float32, copy=False)

        # (C,H,W)
        if self.channel_wise:
            out = img.copy()

            for c in range(img.shape[0]):
                offset = self._sample_offset()
                out[c] += offset

            return out

        offset = self._sample_offset()
        return img + offset

    def __call__(self, data: Dict):
        if np.random.random() >= self.prob:
            return data

        for key in self.keys:
            data[key] = self._shift(data[key])

        return data


class RandGaussianNoised:
    def __init__(
        self,
        keys,
        prob=0.1,
        mean=0.0,
        std=0.01,
        channel_wise=False,
    ):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.prob = prob
        self.mean = float(mean)
        self.std = float(std)
        self.channel_wise = channel_wise

    def _add_noise(self, img):
        # (C,H,W)
        if self.channel_wise:
            out = img.copy()

            for c in range(img.shape[0]):
                noise = np.random.normal(
                    loc=self.mean,
                    scale=self.std,
                    size=img[c].shape,
                )
                out[c] += noise

            return out

        noise = np.random.normal(
            loc=self.mean,
            scale=self.std,
            size=img.shape,
        )

        return img + noise

    def __call__(self, data: Dict):
        if np.random.random() >= self.prob:
            return data

        for key in self.keys:
            data[key] = self._add_noise(data[key])

        return data


class SpatialSquarePadd:
    def __init__(
        self,
        keys,
        safe_margin=0,
        mode="constant",
        constant_value: float | int | None = None,
    ):
        self.keys = keys if isinstance(keys, (list, tuple)) else [keys]
        self.safe_margin = safe_margin
        self.mode = mode
        self.constant_value = constant_value

    def _compute_pad_width(self, spatial_shape):
        """
        Compute symmetric padding to make the image square.
        used for transforms in inference time to save padding width and use it to unpad model's output

        Parameters
        ----------
        spatial_shape : tuple
            Spatial shape (H, W).

        Returns
        -------
        tuple
            ((pad_h_before, pad_h_after),
             (pad_w_before, pad_w_after))

        Example
        -------
        current = (70, 80)
        target = (80, 80)

        Returns:
            ((5, 5), (0, 0))
        """
        if len(spatial_shape) != 2:
            raise ValueError(
                f"Expected a 2D spatial shape (H, W), got {spatial_shape}"
            )

        h, w = spatial_shape

        if h <= 0 or w <= 0:
            raise ValueError(
                f"Spatial dimensions must be positive, got {(h, w)}"
            )

        target = max(h, w)

        # Difference that needs to be added in total.
        pad_h = target - h
        pad_w = target - w

        # Split as symmetrically as possible.
        pad_h_before = pad_h // 2
        pad_h_after = pad_h - pad_h_before

        pad_w_before = pad_w // 2
        pad_w_after = pad_w - pad_w_before

        # Add safe margin to all four sides.
        pad_h_before += self.safe_margin
        pad_h_after += self.safe_margin
        pad_w_before += self.safe_margin
        pad_w_after += self.safe_margin

        return (
            (pad_h_before, pad_h_after),
            (pad_w_before, pad_w_after),
        )

    def _pad(self, img):
        """
        Pad an image/label so its spatial dimensions become square.

        Supports:
            image: (C, H, W), e.g. (5, H, W)
            label: (H, W)
        """
        if img.ndim not in (2, 3):
            raise ValueError(
                f"Expected input with shape (H, W) or (C, H, W), "
                f"got shape {img.shape}"
            )

        spatial_shape = img.shape[-2:]
        pad_h, pad_w = self._compute_pad_width(spatial_shape)

        # Build np.pad specification.
        if img.ndim == 2:
            pad_width = (
                pad_h,
                pad_w,
            )
        else:
            # Don't pad the channel dimension.
            pad_width = (
                (0, 0),
                pad_h,
                pad_w,
            )

        # Nothing to pad.
        if pad_h == (0, 0) and pad_w == (0, 0):
            return img, pad_width

        # For constant padding, determine the value from the image
        # if constant_value was not explicitly supplied.
        if self.mode == "constant":
            constant_value = self.constant_value

            if constant_value is None:
                constant_value = np.min(img)

            return np.pad(
                img,
                pad_width=pad_width,
                mode="constant",
                constant_values=constant_value,
            ), pad_width

        return np.pad(
            img,
            pad_width=pad_width,
            mode=self.mode,
        ), pad_width

    def __call__(self, data: Dict):
        for key in self.keys:
            if key not in data:
                raise KeyError(f"Key '{key}' not found in data")

            data[key], data["pad_width"] = self._pad(data[key])

        return data
    