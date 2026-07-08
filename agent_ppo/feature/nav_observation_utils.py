#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""Depth observation helpers for LBC vision distillation."""

import math

import torch
import torch.nn.functional as F


def depth_camera_image(env) -> torch.Tensor:
    """Read a normalized flattened depth image from the Isaac Lab camera sensor.

    The final platform may expose the same TiledCamera as either ``depth_camera``
    (documented name) or ``tiled_camera`` (actual runtime name observed in eval
    logs). This helper supports both and keeps the output shape at ``[N, H*W]``.
    """

    sensor_names = ("depth_camera", "tiled_camera")
    max_depth = 5.0
    pixel_dropout_prob = 0.1
    gaussian_noise_scale = 0.02
    roll_range_deg = 10.0
    pitch_shift_pix = 10

    if env is None or not hasattr(env, "scene"):
        raise RuntimeError("depth_camera_image requires a valid env.scene")

    sensors = env.scene.sensors
    camera = None
    sensor_name = None
    for candidate in sensor_names:
        if candidate in sensors:
            sensor_name = candidate
            camera = sensors[candidate]
            break
    if camera is None:
        raise KeyError(
            f"depth camera sensor not found. tried={list(sensor_names)}, "
            f"available={list(sensors.keys())}"
        )

    output = camera.data.output
    depth_key = next(
        (key for key in ("depth", "distance_to_image_plane", "distance_to_camera") if key in output),
        None,
    )
    if depth_key is None:
        raise KeyError(
            f"sensor '{sensor_name}' has no depth output. "
            f"available output keys={list(output.keys())}"
        )

    depth = output[depth_key]
    if depth.dim() == 4 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    elif depth.dim() == 4 and depth.shape[1] == 1:
        depth = depth.squeeze(1)
    if depth.dim() != 3:
        raise ValueError(f"unexpected depth tensor shape: {tuple(depth.shape)}")

    if depth.shape[1:] != (180, 320):
        depth = F.interpolate(
            depth.unsqueeze(1),
            size=(180, 320),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

    out_of_range = depth >= max_depth
    depth = torch.clamp(depth, 0.0, max_depth) / max_depth
    depth[out_of_range] = 0.0

    n, h, w = depth.shape
    training = getattr(env, "_is_training", True)

    if training:
        if pixel_dropout_prob > 0.0:
            mask = torch.rand(n, h, w, device=depth.device) > pixel_dropout_prob
            depth = depth * mask

        if gaussian_noise_scale > 0.0:
            noise = torch.randn_like(depth) * gaussian_noise_scale * depth
            depth = torch.clamp(depth + noise, 0.0, 1.0)

        if roll_range_deg > 0.0:
            angles = (torch.rand(n, device=depth.device) * 2 - 1) * roll_range_deg
            rad = angles * (math.pi / 180.0)
            cos_a = torch.cos(rad)
            sin_a = torch.sin(rad)
            theta = torch.zeros(n, 2, 3, device=depth.device)
            theta[:, 0, 0] = cos_a
            theta[:, 0, 1] = -sin_a
            theta[:, 1, 0] = sin_a
            theta[:, 1, 1] = cos_a
            grid = F.affine_grid(theta, [n, 1, h, w], align_corners=False)
            depth = F.grid_sample(
                depth.unsqueeze(1),
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).squeeze(1)

        if pitch_shift_pix > 0:
            shifts = torch.randint(-pitch_shift_pix, pitch_shift_pix + 1, (n,), device=depth.device)
            theta = torch.zeros(n, 2, 3, device=depth.device)
            theta[:, 0, 0] = 1.0
            theta[:, 1, 1] = 1.0
            theta[:, 1, 2] = shifts.float() * (2.0 / h)
            grid = F.affine_grid(theta, [n, 1, h, w], align_corners=False)
            depth = F.grid_sample(
                depth.unsqueeze(1),
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).squeeze(1)

    return depth.reshape(n, -1)
