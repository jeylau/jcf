"""
Robust temporal smoothing filters for pose sequences,
reimplemented from https://github.com/isarandi/nlf-pipeline/blob/main/src/nlf_pipeline/run_smoothed_smplfitter.py
"""

import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Optional


def _gaussian_kernel(sigma: float, fps: float, truncate: float = 3.0) -> Tensor:
    """Create a 1D Gaussian kernel normalized to sum to 1."""
    sigma_frames = sigma * fps
    radius = int(truncate * sigma_frames + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma_frames) ** 2)
    return kernel / kernel.sum()


def robust_smooth(
    x: Tensor,
    weights: Optional[Tensor] = None,
    kernel: Optional[Tensor] = None,
    sigma: float = 0.1,
    fps: float = 30.0,
    dim: int = -2,
    eps: float = 0.1,
    n_iter: int = 10,
) -> tuple[Tensor, Tensor]:
    """Robust temporal smoothing using iteratively reweighted least squares.

    This filter downweights outliers by iteratively adjusting weights based on
    the distance from the current smoothed estimate. Points far from the smooth
    curve receive lower weights, making the filter robust to bad frames.

    Args:
        x: Input tensor with shape (..., T, D) where T is time and D is feature dim.
        weights: Optional per-point weights with shape (..., T). If None, uniform.
        kernel: Optional smoothing kernel. If None, a Gaussian kernel is created.
        sigma: Kernel width in seconds (used if kernel is None).
        fps: Frames per second (used if kernel is None).
        dim: Time dimension (default -2).
        eps: Robustness parameter. Smaller = more aggressive outlier rejection.
        n_iter: Number of IRLS iterations.

    Returns:
        Tuple of (smoothed values, updated weights).
    """
    if kernel is None:
        sigma_frames = sigma * fps
        radius = int(3.0 * sigma_frames + 0.5)
        idx = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
        kernel = torch.exp(-0.5 * (idx / sigma_frames) ** 2)
        kernel = kernel / kernel.sum()

    w = torch.ones_like(x[..., :1]) if weights is None else weights.unsqueeze(-1)
    x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))

    # Reshape for convolution: move time dim to last
    x_t = x.movedim(dim, -1)
    w_t = torch.broadcast_to(w, x.shape).movedim(dim, -1)
    shape = x_t.shape

    x_flat = x_t.reshape(-1, 1, shape[-1])
    w_flat = w_t.reshape(-1, 1, shape[-1])

    def smooth(vals: Tensor, wts: Tensor) -> Tensor:
        finite = torch.all(
            torch.logical_and(torch.isfinite(vals), torch.isfinite(wts)),
            dim=1,
            keepdim=True,
        )
        vals = torch.where(finite, vals, torch.zeros_like(vals))
        wts = torch.where(finite, wts, torch.zeros_like(wts))
        denom = F.conv1d(wts, kernel[None, None], padding="same")
        numer = F.conv1d(wts * vals, kernel[None, None], padding="same")
        # Where there is no weight in the window, output 0 rather than
        # letting nan_to_num fill with ±3.4e38, which would corrupt the
        # IRLS distance computation in subsequent iterations.
        return torch.where(
            denom > 0, numer / denom.clamp(min=1e-38), torch.zeros_like(numer)
        )

    y_flat = smooth(x_flat, w_flat)
    w_mod = w_flat

    for _ in range(n_iter):
        dist = torch.norm(
            x_flat.reshape(shape[:-1] + (1, shape[-1]))
            - y_flat.reshape(shape[:-1] + (1, shape[-1])),
            dim=-2,
            keepdim=True,
        ).reshape(-1, 1, shape[-1])
        w_mod = w_flat / (dist + eps)
        y_flat = smooth(x_flat, w_mod)

    w_out = smooth(w_flat, w_mod).reshape(shape).movedim(-1, dim)
    y_out = y_flat.reshape(shape).movedim(-1, dim)

    # Use min across features: if any coordinate was an outlier, the whole point is suspect.
    return y_out, w_out.min(dim=-1).values


def _get_default_kernels(
    fps: float,
    sigma_large: float = 0.15,
    sigma_small: float = 0.05,
    sigma_final: float = 0.04,
) -> tuple[Tensor, Tensor, Tensor]:
    """Get Gaussian smoothing kernels.

    Args:
        fps: Frame rate of the video.
        sigma_large: Kernel width for root smoothing (seconds).
        sigma_small: Kernel width for point smoothing (seconds).
        sigma_final: Kernel width for final root smoothing (seconds).
    """
    return (
        _gaussian_kernel(sigma=sigma_large, fps=fps),
        _gaussian_kernel(sigma=sigma_small, fps=fps),
        _gaussian_kernel(sigma=sigma_final, fps=fps),
    )


def smooth_nlf_poses(
    vertices: Tensor,
    joints: Tensor,
    vertex_uncertainties: Tensor,
    joint_uncertainties: Tensor,
    fitter,
    body_model,
    cam_points: Optional[Tensor] = None,
    fps: float = 30.0,
    sigma_large: float = 0.15,
    sigma_small: float = 0.05,
    sigma_final: float = 0.04,
    eps: float = 0.05,
    n_iter: int = 10,
    detect_splits: bool = True,
    split_threshold: float = 1.0,
    device: Optional[torch.device] = None,
) -> dict:
    """Smooth NLF pose estimates and refit SMPL parameters.

    This implements a multi-stage smoothing pipeline:
    1. Initial fit with shared beta (body shape) across all frames
    2. Scale correction based on median scale
    3. Robust smoothing of root joint with large kernel
    4. Robust smoothing of all points with smaller kernel
    5. Final SMPL refit with shared beta
    6. Final root smoothing for translation

    Args:
        vertices: Vertex positions (T, V, 3) or (T, N, V, 3) for N subjects, in meters.
        joints: Joint positions (T, J, 3) or (T, N, J, 3) for N subjects, in meters.
        vertex_uncertainties: Per-vertex uncertainties (T, V) or (T, N, V).
        joint_uncertainties: Per-joint uncertainties (T, J) or (T, N, J).
        fitter: SMPL body fitter (smplfitter.pt.BodyFitter).
        body_model: SMPL body model for final forward pass.
        cam_points: Camera positions (T, 3). If None, assumes origin.
        fps: Video frame rate.
        sigma_large: Gaussian kernel width for root smoothing (seconds).
        sigma_small: Gaussian kernel width for point smoothing (seconds).
        sigma_final: Gaussian kernel width for final root smoothing (seconds).
        eps: Robustness parameter.
        n_iter: Number of IRLS iterations.
        detect_splits: Whether to detect and handle discontinuities.
        split_threshold: Threshold for split detection.

    Returns:
        Dictionary with keys (shapes include N dimension if input has multiple subjects):
        - vertices: Smoothed vertices (T, [N,] V, 3)
        - joints: Smoothed joints (T, [N,] J, 3)
        - pose_rotvecs: SMPL pose parameters (T, [N,] J, 3)
        - shape_betas: SMPL shape parameters (T, [N,] num_betas)
        - trans: SMPL translation (T, [N,] 3)
    """
    # Convert numpy arrays to tensors if needed
    if not isinstance(vertices, Tensor):
        vertices = torch.from_numpy(vertices)
    if not isinstance(joints, Tensor):
        joints = torch.from_numpy(joints)
    if not isinstance(vertex_uncertainties, Tensor):
        vertex_uncertainties = torch.from_numpy(vertex_uncertainties)
    if not isinstance(joint_uncertainties, Tensor):
        joint_uncertainties = torch.from_numpy(joint_uncertainties)
    if cam_points is not None and not isinstance(cam_points, Tensor):
        cam_points = torch.from_numpy(cam_points)

    if device is not None:
        vertices = vertices.to(device)
        joints = joints.to(device)
        vertex_uncertainties = vertex_uncertainties.to(device)
        joint_uncertainties = joint_uncertainties.to(device)
        if cam_points is not None:
            cam_points = cam_points.to(device)

    # Handle multi-subject data (T, N, V, 3) by processing each subject independently
    if vertices.dim() == 4:
        N = vertices.shape[1]
        results = []
        for i in range(N):
            result_i = smooth_nlf_poses(
                vertices=vertices[:, i],
                joints=joints[:, i],
                vertex_uncertainties=vertex_uncertainties[:, i],
                joint_uncertainties=joint_uncertainties[:, i],
                fitter=fitter,
                body_model=body_model,
                cam_points=cam_points,
                fps=fps,
                sigma_large=sigma_large,
                sigma_small=sigma_small,
                sigma_final=sigma_final,
                eps=eps,
                n_iter=n_iter,
                detect_splits=detect_splits,
                split_threshold=split_threshold,
                device=device,
            )
            results.append(result_i)
        # Stack results along subject dimension
        return {
            key: torch.stack([r[key] for r in results], dim=1)
            for key in results[0].keys()
        }

    T = vertices.shape[0]
    n_verts = vertices.shape[1]  # Use actual input size, not body model (may be subset)
    n_joints = joints.shape[1]

    if cam_points is None:
        cam_points = torch.zeros(T, 3, device=vertices.device, dtype=vertices.dtype)

    # Compute weights from uncertainties
    def get_weights(uncerts: Tensor, exponent: float = 1.5) -> Tensor:
        w = uncerts**-exponent
        finite = torch.isfinite(w)
        w = torch.where(finite, w, torch.zeros_like(w))
        mean_w = w.sum(dim=(-2, -1), keepdim=True) / finite.sum(
            dim=(-2, -1), keepdim=True
        )
        return w / mean_w

    vertex_weights = get_weights(vertex_uncertainties)
    joint_weights = get_weights(joint_uncertainties)

    # Handle NaN values
    def apply_nanmask(values: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
        if values.dim() > weights.dim():
            values, weights = apply_nanmask(values, weights.unsqueeze(-1))
            return values, weights.squeeze(-1)
        finite = torch.all(
            torch.logical_and(torch.isfinite(values), torch.isfinite(weights)),
            dim=-1,
            keepdim=True,
        )
        values = torch.where(finite, values, torch.zeros_like(values))
        weights = torch.where(finite, weights, torch.zeros_like(weights))
        return values, weights

    # Detect frames with no valid data before masking
    frame_valid = torch.isfinite(vertices).all(dim=(1, 2))

    vertices, vertex_weights = apply_nanmask(vertices, vertex_weights)
    joints, joint_weights = apply_nanmask(joints, joint_weights)

    # Fill invalid frames with nearest valid geometry so the fitter's SVD
    # doesn't see degenerate (all-zero) point clouds. Weights stay at 0 for
    # smoothing (so extreme post-scale values can't contaminate neighbors)
    # and are clamped to 1e-6 only when passed to the fitter.
    invalid_idx = torch.where(~frame_valid)[0]
    if len(invalid_idx) > 0 and frame_valid.any():
        valid_idx = torch.where(frame_valid)[0]
        # Nearest valid frame for each invalid frame
        pos = torch.searchsorted(valid_idx, invalid_idx).clamp(max=len(valid_idx) - 1)
        prev = (pos - 1).clamp(min=0)
        nearest = torch.where(
            (invalid_idx - valid_idx[prev]).abs()
            < (valid_idx[pos] - invalid_idx).abs(),
            valid_idx[prev],
            valid_idx[pos],
        )
        vertices[invalid_idx] = vertices[nearest]
        joints[invalid_idx] = joints[nearest]

    # Stage 1: Initial fit with shared beta and scale correction
    reg_fac = (n_verts + n_joints) / (
        fitter.body_model.num_vertices + fitter.body_model.num_joints
    )
    fit_prelim = fitter.fit(
        vertices,
        joints,
        vertex_weights=vertex_weights.clamp(min=1e-6),
        joint_weights=joint_weights.clamp(min=1e-6),
        num_iter=3,
        beta_regularizer=10 * reg_fac,
        beta_regularizer2=0.2 * reg_fac,
        scale_regularizer=1 * reg_fac,
        final_adjust_rots=False,
        share_beta=True,
        scale_target=True,
    )

    # Normalize scale by median
    scale = fit_prelim["scale_corr"]
    scale = scale / torch.nanmedian(scale, dim=0).values

    def scale_from_cam(points: Tensor, cam: Tensor, s: Tensor) -> Tensor:
        cam = cam[:, None]
        return (points - cam) * s[:, None] + cam

    vertices_scaled = scale_from_cam(vertices, cam_points, scale[:, None])
    joints_scaled = scale_from_cam(joints, cam_points, scale[:, None])

    # Stage 2: Smooth root joint with large kernel
    kernel_large, kernel_small, kernel_final = _get_default_kernels(
        fps, sigma_large, sigma_small, sigma_final
    )
    kernel_large = kernel_large.to(vertices.device)
    kernel_small = kernel_small.to(vertices.device)
    kernel_final = kernel_final.to(vertices.device)

    if detect_splits:
        filtered_root, _, split_indices = _smooth_with_splits(
            joints_scaled[:, 0],
            joint_weights[:, 0],
            kernel_large,
            eps=eps,
            n_iter=n_iter,
            split_threshold=split_threshold,
            dim_t=0,  # Time is first dim for (T, 3)
        )
    else:
        filtered_root, _ = robust_smooth(
            joints_scaled[:, 0],
            joint_weights[:, 0],
            kernel_large,
            dim=0,  # Time is first dim
            eps=eps,
            n_iter=n_iter,
        )
        split_indices = None

    # Apply root-based scale correction
    root_dist_sq = torch.sum(
        torch.square(joints_scaled[:, 0] - cam_points), dim=-1, keepdim=True
    )
    filtered_root_distance = torch.sum(
        (filtered_root - cam_points) * (joints_scaled[:, 0] - cam_points),
        dim=-1,
        keepdim=True,
    )
    scales = filtered_root_distance / (root_dist_sq + 1e-8)
    vertices_scaled = scale_from_cam(vertices_scaled, cam_points, scales)
    joints_scaled = scale_from_cam(joints_scaled, cam_points, scales)

    # Stage 3: Smooth all points with smaller kernel
    points = torch.cat([vertices_scaled, joints_scaled], dim=1)
    weights = torch.cat([vertex_weights, joint_weights], dim=1)

    if detect_splits and split_indices is not None:
        points, new_weights, _ = _smooth_with_splits(
            points,
            weights,
            kernel_small,
            eps=eps,
            n_iter=n_iter,
            split_threshold=split_threshold,
            split_indices=split_indices,
            dim_t=0,  # Time is first dim for (T, N, 3)
            dim_n=1,  # Point dimension for min in split detection
        )
    else:
        points, new_weights = robust_smooth(
            points, weights, kernel_small, dim=0, eps=eps, n_iter=n_iter
        )

    vertices_smooth, joints_smooth = torch.split(points, [n_verts, n_joints], dim=1)
    vertex_weights, joint_weights = torch.split(new_weights, [n_verts, n_joints], dim=1)

    # Smoothing diffuses weights from valid into invalid frames via kernel overlap.
    # Restore originally-invalid frames to 0 so they don't masquerade as real
    # observations. The fitter calls below clamp to 1e-6 themselves.
    if len(invalid_idx) > 0:
        vertex_weights[invalid_idx] = 0
        joint_weights[invalid_idx] = 0

    # Stage 4: Final SMPL fit with shared beta
    fits = fitter.fit(
        vertices_smooth,
        joints_smooth,
        vertex_weights=vertex_weights.clamp(min=1e-6),
        joint_weights=joint_weights.clamp(min=1e-6),
        num_iter=3,
        beta_regularizer=10 * reg_fac,
        beta_regularizer2=0.0,
        final_adjust_rots=True,
        share_beta=True,
    )

    # Forward pass to get final mesh
    fit_result = body_model.forward(
        fits["pose_rotvecs"], fits["shape_betas"], fits["trans"]
    )
    vertices_final = fit_result["vertices"]
    joints_final = fit_result["joints"]

    # Stage 5: Final root smoothing
    if detect_splits and split_indices is not None:
        filtered_root_final, _, _ = _smooth_with_splits(
            joints_final[:, 0],
            joint_weights[:, 0],
            kernel_final,
            eps=eps,
            n_iter=n_iter,
            split_threshold=split_threshold,
            split_indices=split_indices,
            dim_t=0,
        )
    else:
        filtered_root_final, _ = robust_smooth(
            joints_final[:, 0],
            joint_weights[:, 0],
            kernel_final,
            dim=0,
            eps=eps,
            n_iter=n_iter,
        )

    root_dist_sq = torch.sum(
        torch.square(joints_final[:, 0] - cam_points), dim=-1, keepdim=True
    )
    filtered_root_distance = torch.sum(
        (filtered_root_final - cam_points) * (joints_final[:, 0] - cam_points),
        dim=-1,
        keepdim=True,
    )
    scales = (filtered_root_distance / (root_dist_sq + 1e-8))[..., None]
    offset = (scales - 1) * joints_final[:, :1]

    vertices_final = vertices_final + offset
    joints_final = joints_final + offset
    trans_final = fits["trans"] + torch.squeeze(offset, dim=1)

    # Mark invalid frames
    is_invalid = torch.all(joint_weights == 0, dim=1, keepdim=True)[..., None]
    vertices_final = torch.where(is_invalid, torch.nan, vertices_final)
    joints_final = torch.where(is_invalid, torch.nan, joints_final)

    is_invalid_2d = is_invalid.squeeze(-1)
    pose_rotvecs = torch.where(is_invalid_2d, torch.nan, fits["pose_rotvecs"])
    shape_betas = torch.where(is_invalid_2d, torch.nan, fits["shape_betas"])
    trans_final = torch.where(is_invalid_2d, torch.nan, trans_final)

    return {
        "vertices": vertices_final.cpu(),
        "joints": joints_final.cpu(),
        "pose_rotvecs": pose_rotvecs.cpu(),
        "shape_betas": shape_betas.cpu(),
        "trans": trans_final.cpu(),
    }


def _smooth_with_splits(
    x: Tensor,
    weights: Tensor,
    kernel: Tensor,
    eps: float = 0.1,
    n_iter: int = 10,
    split_threshold: float = 1.0,
    split_indices: Optional[Tensor] = None,
    dim_t: int = 0,
    dim_n: Optional[int] = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Smooth with discontinuity detection or pre-specified split points.

    Args:
        dim_t: Time dimension (default 0)
        dim_n: Point/spatial dimension for taking min in split detection (optional)
    """
    if split_indices is None:
        # Detect splits using left/right filter disagreement
        kernel_half_size = len(kernel) // 2
        center_half = kernel[kernel_half_size : kernel_half_size + 1] / 2

        zeros = kernel.new_zeros(kernel_half_size)
        left_kernel = torch.cat([kernel[:kernel_half_size], center_half, zeros])
        right_kernel = torch.cat([zeros, center_half, kernel[kernel_half_size + 1 :]])

        left_filtered = robust_smooth(
            x, weights, left_kernel, dim=dim_t, eps=eps, n_iter=n_iter
        )[0]
        right_filtered = robust_smooth(
            x, weights, right_kernel, dim=dim_t, eps=eps, n_iter=n_iter
        )[0]

        d = torch.norm(left_filtered - right_filtered, dim=-1)
        if dim_n is not None:
            d = d.min(dim=dim_n, keepdim=True).values.squeeze(dim_n)

        # Find local maxima above threshold
        # Add tiebreaker noise
        noisy_d = d + 1e-3 * split_threshold * torch.randn_like(d)
        # Pad using concatenation (F.pad replicate mode needs 2D+)
        padded = torch.cat([noisy_d[:1], noisy_d, noisy_d[-1:]])
        is_local_max = (noisy_d > padded[:-2]) & (noisy_d > padded[2:])
        is_split = is_local_max & (d > split_threshold)
        split_indices = torch.where(is_split)[0] + 1

    # Smooth each segment
    split_list = split_indices.tolist() if len(split_indices) > 0 else []
    segments_x = torch.tensor_split(x, split_list, dim=dim_t)
    # Weights have same time dimension as x
    segments_w = torch.tensor_split(
        weights, split_list, dim=0 if weights.dim() == 1 else dim_t
    )

    smoothed = []
    smoothed_weights = []
    for seg_x, seg_w in zip(segments_x, segments_w):
        s_x, s_w = robust_smooth(
            seg_x, seg_w, kernel, dim=dim_t, eps=eps, n_iter=n_iter
        )
        smoothed.append(s_x)
        smoothed_weights.append(s_w)

    w_dim = 0 if weights.dim() == 1 else dim_t
    return (
        torch.cat(smoothed, dim=dim_t),
        torch.cat(smoothed_weights, dim=w_dim),
        split_indices,
    )
