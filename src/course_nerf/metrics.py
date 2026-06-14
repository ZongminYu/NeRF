from __future__ import annotations

import math

import torch
import torch.nn.functional as functional


def compute_mse(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.mean((prediction - target) ** 2).item())


def compute_psnr(prediction: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    mse = compute_mse(prediction, target)
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((data_range * data_range) / mse)


def compute_ssim(prediction: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    prediction_4d = _as_image_batch(prediction)
    target_4d = _as_image_batch(target).to(device=prediction_4d.device, dtype=prediction_4d.dtype)

    if prediction_4d.shape != target_4d.shape:
        raise ValueError("Prediction and target must have the same image shape.")

    _, channels, height, width = prediction_4d.shape
    window_size = min(11, height, width)
    if window_size % 2 == 0:
        window_size -= 1
    window_size = max(window_size, 3)

    kernel = _gaussian_kernel(window_size, sigma=1.5, channels=channels, device=prediction_4d.device, dtype=prediction_4d.dtype)
    padding = window_size // 2

    mu_prediction = functional.conv2d(prediction_4d, kernel, padding=padding, groups=channels)
    mu_target = functional.conv2d(target_4d, kernel, padding=padding, groups=channels)

    mu_prediction_sq = mu_prediction.pow(2)
    mu_target_sq = mu_target.pow(2)
    mu_prediction_target = mu_prediction * mu_target

    sigma_prediction_sq = functional.conv2d(prediction_4d * prediction_4d, kernel, padding=padding, groups=channels) - mu_prediction_sq
    sigma_target_sq = functional.conv2d(target_4d * target_4d, kernel, padding=padding, groups=channels) - mu_target_sq
    sigma_prediction_target = functional.conv2d(prediction_4d * target_4d, kernel, padding=padding, groups=channels) - mu_prediction_target

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2.0 * mu_prediction_target + c1) * (2.0 * sigma_prediction_target + c2)
    denominator = (mu_prediction_sq + mu_target_sq + c1) * (sigma_prediction_sq + sigma_target_sq + c2)
    ssim_map = numerator / (denominator + 1e-12)
    return float(ssim_map.mean().item())


def summarize_image_metrics(prediction: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> dict[str, float]:
    return {
        "mse": compute_mse(prediction, target),
        "psnr": compute_psnr(prediction, target, data_range=data_range),
        "ssim": compute_ssim(prediction, target, data_range=data_range),
    }


def _as_image_batch(image: torch.Tensor) -> torch.Tensor:
    tensor = image.detach()
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4:
        raise ValueError("Expected image tensor with shape HxWxC or NxHxWxC.")
    if tensor.shape[-1] not in {1, 3}:
        raise ValueError("Expected the last dimension to be the channel dimension.")
    return tensor.permute(0, 3, 1, 2).contiguous().float()


def _gaussian_kernel(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.expand(channels, 1, window_size, window_size)