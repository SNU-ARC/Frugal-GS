from __future__ import annotations

from pkgutil import extend_path
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

__path__ = extend_path(__path__, __name__)

try:
    from . import _C
except ImportError as exc:
    _C = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _extension_error() -> RuntimeError:
    message = (
        "reorder_ops CUDA extension is not built. "
        "Run `cd reorder_ops && python setup.py build_ext --inplace`."
    )
    return RuntimeError(message)


def ensure_available() -> None:
    if _C is None:
        raise _extension_error() from _IMPORT_ERROR


def _quat_scale_to_covar(quats: Tensor, scales: Tensor) -> Tensor:
    quats = F.normalize(quats, p=2, dim=-1)
    w, x, y, z = torch.unbind(quats, dim=-1)
    rot = torch.stack(
        [
            1 - 2 * (y**2 + z**2),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x**2 + z**2),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x**2 + y**2),
        ],
        dim=-1,
    ).reshape(quats.shape[:-1] + (3, 3))
    matrix = rot * scales[..., None, :]
    return torch.bmm(matrix, matrix.transpose(-1, -2))


def _world_to_cam(
    means: Tensor, covars: Tensor, viewmats: Tensor
) -> Tuple[Tensor, Tensor]:
    rotation = viewmats[:, :3, :3]
    translation = viewmats[:, :3, 3]
    means_c = torch.einsum("cij,nj->cni", rotation, means) + translation[:, None, :]
    covars_c = torch.einsum("cij,njk,clk->cnil", rotation, covars, rotation)
    return means_c, covars_c


def _persp_proj(
    means: Tensor, covars: Tensor, Ks: Tensor, width: int, height: int
) -> Tuple[Tensor, Tensor]:
    camera_count, gaussian_count, _ = means.shape
    tx, ty, tz = torch.unbind(means, dim=-1)
    tz2 = tz**2

    fx = Ks[..., 0, 0, None]
    fy = Ks[..., 1, 1, None]
    tan_fovx = 0.5 * width / fx
    tan_fovy = 0.5 * height / fy

    lim_x = 1.3 * tan_fovx
    lim_y = 1.3 * tan_fovy
    tx = tz * torch.clamp(tx / tz, min=-lim_x, max=lim_x)
    ty = tz * torch.clamp(ty / tz, min=-lim_y, max=lim_y)

    zeros = torch.zeros((camera_count, gaussian_count), device=means.device, dtype=means.dtype)
    jacobian = torch.stack(
        [fx / tz, zeros, -fx * tx / tz2, zeros, fy / tz, -fy * ty / tz2],
        dim=-1,
    ).reshape(camera_count, gaussian_count, 2, 3)

    covars2d = torch.einsum(
        "...ij,...jk,...kl->...il", jacobian, covars, jacobian.transpose(-1, -2)
    )
    means2d = torch.einsum("cij,cnj->cni", Ks[:, :2, :3], means)
    means2d = means2d / tz[..., None]
    return means2d, covars2d


def frustum_culling(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    viewmats: Tensor,
    Ks: Tensor,
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
) -> Tensor:
    if viewmats.dim() != 3 or viewmats.size(0) != 1:
        raise ValueError(
            "reorder_ops.frustum_culling currently expects a single camera viewmat."
        )
    if Ks.dim() != 3 or Ks.size(0) != 1:
        raise ValueError(
            "reorder_ops.frustum_culling currently expects a single camera intrinsics matrix."
        )

    covars = _quat_scale_to_covar(quats.contiguous(), scales.contiguous())
    means_c, covars_c = _world_to_cam(means.contiguous(), covars, viewmats.contiguous())
    means2d, covars2d = _persp_proj(means_c, covars_c, Ks.contiguous(), width, height)

    covars2d = covars2d + torch.eye(2, device=means.device, dtype=means.dtype) * eps2d
    det = covars2d[..., 0, 0] * covars2d[..., 1, 1] - covars2d[..., 0, 1] * covars2d[..., 1, 0]
    det = det.clamp(min=1e-10)

    depths = means_c[..., 2]
    b = (covars2d[..., 0, 0] + covars2d[..., 1, 1]) / 2
    v1 = b + torch.sqrt(torch.clamp(b**2 - det, min=0.01))
    radius = torch.ceil(3.0 * torch.sqrt(v1))

    valid = (det > 0) & (depths > near_plane) & (depths < far_plane)
    radius[~valid] = 0.0

    inside = (
        (means2d[..., 0] + radius > 0)
        & (means2d[..., 0] - radius < width)
        & (means2d[..., 1] + radius > 0)
        & (means2d[..., 1] - radius < height)
    )
    radius[~inside] = 0.0
    return (radius.squeeze(0) > 0).nonzero(as_tuple=False).squeeze(-1)


def average_overlap(means: Tensor, bitmap: Tensor) -> Tensor:
    ensure_available()
    return _C.average_overlap(means.contiguous(), bitmap.contiguous())


__all__ = ["average_overlap", "ensure_available", "frustum_culling"]
