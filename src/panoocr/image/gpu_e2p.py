"""Equirectangular → perspective projection (GPU torch + CPU fallback).

Math matches Vessel proj_convert e2p (yaw=u_deg, pitch=v_deg, tan FOV rays).
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from .models import PerspectiveMetadata


def e2p_backend() -> str:
    """Return configured backend: 'gpu' or 'cpu'."""
    value = os.getenv("PANOCR_E2P", "gpu").strip().lower()
    return value if value in ("gpu", "cpu") else "gpu"


def _build_r_inv(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Inverse of Vessel proj_convert getRotationMatrix(u_deg, v_deg, roll)."""
    u = -math.radians(yaw_deg)
    v = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(v), -math.sin(v)], [0.0, math.sin(v), math.cos(v)]],
        dtype=np.float64,
    )
    ry = np.array(
        [[math.cos(u), 0.0, math.sin(u)], [0.0, 1.0, 0.0], [-math.sin(u), 0.0, math.cos(u)]],
        dtype=np.float64,
    )
    rz = np.array(
        [
            [math.cos(roll), -math.sin(roll), 0.0],
            [math.sin(roll), math.cos(roll), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    r = rz @ (rx @ ry)
    return np.linalg.inv(r)


def project_perspectives_cpu(
    equirect_rgb: np.ndarray,
    perspectives: Sequence[PerspectiveMetadata],
) -> List[Image.Image]:
    """CPU e2p via py360convert (fallback)."""
    import py360convert

    images: List[Image.Image] = []
    for meta in perspectives:
        arr = py360convert.e2p(
            e_img=equirect_rgb,
            fov_deg=(meta.horizontal_fov, meta.vertical_fov),
            u_deg=meta.yaw_offset,
            v_deg=meta.pitch_offset,
            out_hw=(meta.pixel_height, meta.pixel_width),
            in_rot_deg=0,
            mode="bilinear",
        )
        images.append(Image.fromarray(arr))
    return images


def project_perspectives_gpu(
    equirect_rgb: np.ndarray,
    perspectives: Sequence[PerspectiveMetadata],
    device: Optional[str] = None,
) -> List[Image.Image]:
    """Batched GPU e2p using torch.grid_sample."""
    import torch
    import torch.nn.functional as F

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not perspectives:
        return []

    # Group by identical (fov, resolution) for efficient batching
    groups: dict[Tuple[float, float, int, int], List[PerspectiveMetadata]] = {}
    order: List[Tuple[Tuple[float, float, int, int], int]] = []
    for idx, meta in enumerate(perspectives):
        key = (
            float(meta.horizontal_fov),
            float(meta.vertical_fov),
            int(meta.pixel_width),
            int(meta.pixel_height),
        )
        groups.setdefault(key, []).append(meta)
        order.append((key, len(groups[key]) - 1))

    # equirect to NCHW float [0,1]
    if equirect_rgb.ndim != 3 or equirect_rgb.shape[2] < 3:
        raise ValueError("equirect_rgb must be HxWx3 (or more) uint8/float array")
    rgb = equirect_rgb[:, :, :3]
    if rgb.dtype != np.float32:
        tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0)
    else:
        tensor = torch.from_numpy(np.clip(rgb, 0.0, 1.0))
    # HWC -> CHW -> NCHW
    base = tensor.permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)

    group_outputs: dict[Tuple[float, float, int, int], List[Image.Image]] = {}

    for key, metas in groups.items():
        h_fov, v_fov, out_w, out_h = key
        h_fov_r = math.radians(h_fov)
        v_fov_r = math.radians(v_fov)
        x_max = math.tan(h_fov_r / 2.0)
        y_max = math.tan(v_fov_r / 2.0)

        ys = torch.linspace(0.5, out_h - 0.5, out_h, device=device, dtype=torch.float64)
        xs = torch.linspace(0.5, out_w - 0.5, out_w, device=device, dtype=torch.float64)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        u_scr = (grid_x / out_w) * 2.0 - 1.0
        v_scr = -((grid_y / out_h) * 2.0 - 1.0)
        px = u_scr * x_max
        py = v_scr * y_max
        pz = torch.ones_like(px)

        grids = []
        for meta in metas:
            r_inv = _build_r_inv(meta.yaw_offset, meta.pitch_offset)
            r = torch.from_numpy(r_inv).to(device=device, dtype=torch.float64)
            rx = r[0, 0] * px + r[0, 1] * py + r[0, 2] * pz
            ry = r[1, 0] * px + r[1, 1] * py + r[1, 2] * pz
            rz = r[2, 0] * px + r[2, 1] * py + r[2, 2] * pz
            u_sph = torch.atan2(rx, rz)
            hyp = torch.sqrt(rx * rx + rz * rz)
            v_sph = torch.atan2(ry, hyp)
            # grid_sample expects x=[-1,1] left→right, y=[-1,1] top→bottom for align_corners=False
            # equirect u: 0 left ... 1 right maps from lon -pi..pi → (lon/(2pi)+0.5)
            # convert to grid_sample coords: u_gs = 2*u_tex - 1
            u_tex = (u_sph / (2.0 * math.pi)) + 0.5
            v_tex = (-v_sph / math.pi) + 0.5
            u_gs = u_tex * 2.0 - 1.0
            v_gs = v_tex * 2.0 - 1.0
            # wrap longitude in sampling by modulo on u before grid (grid_sample won't wrap)
            # Remap wrapped u into [-1,1] via atan2-style wrap already in atan2.
            grid = torch.stack([u_gs, v_gs], dim=-1).to(dtype=torch.float32)
            grids.append(grid)

        batch_grid = torch.stack(grids, dim=0)  # N,H,W,2
        # Repeat base image N times
        batch_in = base.expand(len(metas), -1, -1, -1)
        # For horizontal wrap, pad equirect left/right then adjust — approximate with
        # border padding + pre-wrapping u into [-1,1] via remainder.
        u = batch_grid[..., 0]
        u = ((u + 1.0) % 2.0) - 1.0
        batch_grid = torch.stack([u, batch_grid[..., 1]], dim=-1)

        sampled = F.grid_sample(
            batch_in,
            batch_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # N,C,H,W
        sampled = (sampled.clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu()
        outs: List[Image.Image] = []
        for i in range(sampled.shape[0]):
            arr = sampled[i].permute(1, 2, 0).numpy()
            outs.append(Image.fromarray(arr))
        group_outputs[key] = outs

    # Restore original order
    result: List[Image.Image] = []
    counters: dict[Tuple[float, float, int, int], int] = {}
    for key, _ in order:
        idx = counters.get(key, 0)
        result.append(group_outputs[key][idx])
        counters[key] = idx + 1
    return result


def project_perspectives(
    equirect: Union[np.ndarray, Image.Image, str],
    perspectives: Sequence[PerspectiveMetadata],
    backend: Optional[str] = None,
) -> List[Image.Image]:
    """Project perspective crops from an equirectangular panorama."""
    if isinstance(equirect, str):
        equirect_rgb = np.array(Image.open(equirect).convert("RGB"))
    elif isinstance(equirect, Image.Image):
        equirect_rgb = np.array(equirect.convert("RGB"))
    else:
        equirect_rgb = equirect
        if equirect_rgb.ndim == 3 and equirect_rgb.shape[2] >= 3:
            if equirect_rgb.dtype != np.uint8:
                equirect_rgb = (
                    (np.clip(equirect_rgb[:, :, :3], 0, 1) * 255).astype(np.uint8)
                    if equirect_rgb.dtype == np.float32
                    or equirect_rgb.dtype == np.float64
                    else equirect_rgb[:, :, :3]
                )
            else:
                equirect_rgb = equirect_rgb[:, :, :3]
        else:
            raise ValueError("Unsupported equirect array shape")

    backend = (backend or e2p_backend()).lower()
    if backend == "gpu":
        try:
            import torch

            if torch.cuda.is_available():
                return project_perspectives_gpu(equirect_rgb, perspectives)
        except Exception:
            pass
    return project_perspectives_cpu(equirect_rgb, perspectives)
