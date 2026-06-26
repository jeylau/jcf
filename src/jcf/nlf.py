import datetime
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torchvision  # noqa: F401 (required to deserialize the NLF torchscript)
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm


def track_boxes(dets):
    """dets: list of (N_t, 5) arrays. Returns (T, K) indices, -1 = missing."""
    K = max((len(d) for d in dets), default=0)
    if K == 0:
        return np.zeros((len(dets), 0), dtype=int)

    idx = np.full((len(dets), K), -1, dtype=int)
    pos = np.full((K, 4), np.nan)

    for t, det in enumerate(dets):
        if len(det) == 0:
            continue
        curr = det[:, :4]
        n = len(curr)

        # Cost: squared distance, 0 for uninitialized tracks
        cost = np.nansum((pos[:, None] - curr) ** 2, axis=2)
        cost[np.isnan(pos[:, 0])] = 0  # New tracks can grab any detection

        # Pad to square for Hungarian
        size = max(K, n)
        C = np.full((size, size), 1e9)
        C[:K, :n] = cost

        for r, c in zip(*linear_sum_assignment(C)):
            if r < K and c < n:
                idx[t, r] = c
                pos[r] = curr[c]

    return idx


class VideoDataset(torch.utils.data.IterableDataset):
    def __init__(self, video, transform=None):
        # `video` is a framepump.VideoFrames; iterating it yields HWC uint8 frames.
        self.video = video
        self.transform = transform if transform is not None else lambda x: x

    def __iter__(self):
        for frame in self.video:
            yield torch.from_numpy(self.transform(frame))


def to_device(batches, device="cuda"):
    # Pinned (B, H, W, C) uint8 batches → (B, C, H, W) fp16 in [0, 1] on device.
    # framepump yields HWC, so permute to channels-first for the model. The
    # non_blocking copy overlaps with GPU compute on the previous batch.
    for batch in batches:
        yield (
            batch.to(device, non_blocking=True)
            .permute(0, 3, 1, 2)
            .half()
            .mul_(1.0 / 255.0)
        )


def to_np(x):
    if isinstance(x, (list, tuple)):
        return [to_np(y) for y in x]
    return x.detach().cpu().numpy()


def load_model(path="models/nlf_l_multi.torchscript", device="cpu"):
    return torch.jit.load(path, map_location=device).eval()


def process_video(
    video_path: str | Path,
    output_path: str | Path,
    model,
    batch_size: int = 64,
    boxes: np.ndarray | None = None,
    extrinsics: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    show_progress: bool = False,
    device: str = "cuda",
    **detect_kwargs,
):
    """Process video for SMPL estimation.

    Args:
        video_path: Path to input video.
        output_path: Path for compressed output.
        model: NLF model.
        batch_size: Batch size for processing.
        boxes: Optional precomputed boxes (T, K, 5) in x1,y1,w,h,conf format.
            If provided, skips detection and uses estimate_smpl_batched directly.
        extrinsics: Optional (T, 4, 4) extrinsic camera matrices.
        intrinsics: Optional (T, 3, 3) intrinsic camera matrices.
        show_progress: If True, display a progress bar.
        device: CUDA device (default "cuda", e.g. "cuda:1").
        **detect_kwargs: Arguments for detect_smpl_batched (ignored if boxes provided).
    """
    import framepump

    video_path = Path(video_path)
    video = framepump.VideoFrames(video_path, dtype=np.uint8)
    nframes = len(video)
    height, width = video.imshape[:2]
    fps = video.fps

    loader = torch.utils.data.DataLoader(
        VideoDataset(video),
        num_workers=1,
        batch_size=batch_size,
        pin_memory=True,
        prefetch_factor=3,
        drop_last=False,
    )
    batches = to_device(loader, device)
    if show_progress:
        batches = tqdm(
            batches,
            total=(nframes + batch_size - 1) // batch_size,
            desc="Processing",
        )

    metadata = dict(
        video_path=video_path.name,
        created_time=datetime.datetime.now().isoformat(),
        n_frames=nframes,
        fps=fps,
        shape=[height, width],
    )

    # One ragged (varying #people per frame) array list per field; saved as a
    # single compressed .npz at the end.
    buffers = defaultdict(list)

    with torch.inference_mode():
        frame_idx = 0
        for batch in batches:
            n_images = len(batch)

            # Prepare camera matrices for this batch if provided
            camera_kwargs = {}
            if extrinsics is not None:
                camera_kwargs["extrinsic_matrix"] = torch.from_numpy(
                    extrinsics[frame_idx : frame_idx + n_images].astype(np.float32)
                ).to(batch.device)
            if intrinsics is not None:
                camera_kwargs["intrinsic_matrix"] = torch.from_numpy(
                    intrinsics[frame_idx : frame_idx + n_images].astype(np.float32)
                ).to(batch.device)

            if boxes is not None:
                # Use precomputed boxes, skip detection
                batch_boxes = list(
                    torch.from_numpy(boxes[frame_idx : frame_idx + n_images]).to(
                        batch.device
                    )
                )
                # A single all-zeros box causes a singular matrix in NLF's
                # cropping logic. Replace it with an empty box tensor.
                for i, b in enumerate(batch_boxes):
                    if b.shape[0] == 1 and not b[:, :4].any():
                        batch_boxes[i] = b[:0]
                result = model.estimate_smpl_batched(
                    batch, boxes=batch_boxes, **camera_kwargs
                )
                result["boxes"] = batch_boxes
            else:
                # Run detection
                result = model.detect_smpl_batched(
                    batch, **camera_kwargs, **detect_kwargs
                )
                if "boxes" not in result:
                    result_device = result["pose"][0].device
                    empty_boxes = torch.zeros(
                        (0, 5), dtype=torch.float32, device=result_device
                    )
                    result["boxes"] = [empty_boxes] * n_images

            frame_idx += n_images

            for (
                frame_boxes,
                poses,
                betas,
                trans,
                vertices_nonparam,
                joints_nonparam,
                vertex_uncertainties,
                joint_uncertainties,
            ) in zip(
                result["boxes"],
                result["pose"],
                result["betas"],
                result["trans"],
                result["vertices3d_nonparam"],
                result["joints3d_nonparam"],
                result["vertex_uncertainties"],
                result["joint_uncertainties"],
            ):
                buffers["boxes"].append(to_np(frame_boxes))
                buffers["poses"].append(to_np(poses))
                buffers["betas"].append(to_np(betas))
                buffers["trans"].append(to_np(trans))
                buffers["vertices"].append(to_np(vertices_nonparam))  # in mm
                buffers["joints"].append(to_np(joints_nonparam))  # in mm
                buffers["vertex_uncertainties"].append(
                    to_np(vertex_uncertainties) / 1000  # in m
                )
                buffers["joint_uncertainties"].append(
                    to_np(joint_uncertainties) / 1000  # in m
                )

    # Each field is ragged across frames (the per-frame count of detected people
    # varies), so store one object array of per-frame arrays per field. Metadata
    # rides along as a JSON string. Read back by decompress_data.
    arrays = {"metadata": np.array(json.dumps(metadata))}
    for key, frames in buffers.items():
        obj = np.empty(len(frames), dtype=object)
        obj[:] = frames
        arrays[key] = obj
    np.savez_compressed(output_path, **arrays)


def process_videos(
    video_paths: list[str | Path],
    output_dir: str | Path,
    model,
    batch_size: int = 64,
    get_camera_matrices: Callable[[str], tuple[np.ndarray, np.ndarray] | None]
    | None = None,
    device: str = "cuda",
    **detect_kwargs,
):
    """Process multiple videos, skipping those with existing output files.

    Args:
        video_paths: List of video file paths.
        output_dir: Directory for output files.
        model: NLF model.
        batch_size: Batch size for processing.
        get_camera_matrices: Optional callable that takes a video path and returns
            (extrinsics, intrinsics) arrays, or None if no camera data available.
        device: CUDA device (default "cuda", e.g. "cuda:1").
        **detect_kwargs: Arguments for detect_smpl_batched.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for video_path in tqdm(video_paths):
        video_path = Path(video_path)
        output_path = output_dir / (video_path.stem + ".npz")
        if output_path.exists():
            continue

        extrinsics, intrinsics = None, None
        if get_camera_matrices is not None:
            camera_data = get_camera_matrices(str(video_path))
            if camera_data is not None:
                extrinsics, intrinsics = camera_data

        process_video(
            video_path,
            output_path,
            model,
            batch_size,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            show_progress=False,
            device=device,
            **detect_kwargs,
        )


def decompress_data(file_path: str):
    npz = np.load(file_path, allow_pickle=True)
    metadata = json.loads(str(npz["metadata"]))
    # Each field is an object array of per-frame arrays; restore the per-frame
    # lists that the rest of this function expects.
    data = {key: list(npz[key]) for key in npz.files if key != "metadata"}

    K = max((len(b) for b in data["boxes"]), default=0)

    if K == 0:
        return {}, metadata

    idx = track_boxes(data["boxes"])
    T = len(idx)
    valid = idx >= 0
    safe_idx = np.maximum(idx, 0)

    def fill_value(dtype):
        return np.nan if np.issubdtype(dtype, np.floating) else 0

    result = {}
    for key, values in data.items():
        # Find a non-empty sample to determine canonical shape (handles shape
        # inconsistencies where empty arrays may have different shapes, e.g.,
        # poses being (0, 24, 3) when empty but (N, 72) when non-empty)
        sample = next((v for v in values if len(v) > 0), None)
        if sample is None:
            continue
        canonical_shape = sample.shape[1:]
        out = np.full(
            (T, K) + canonical_shape, fill_value(sample.dtype), dtype=sample.dtype
        )
        for t, (frame_idx, frame_data) in enumerate(zip(safe_idx, values)):
            if len(frame_data) == 0:
                continue
            if frame_data.shape[1:] != canonical_shape:
                frame_data = frame_data.reshape((len(frame_data),) + canonical_shape)
            out[t, valid[t]] = frame_data[frame_idx[valid[t]]]
        result[key] = out

    return result, metadata


def canonicalize_poses(
    poses: np.ndarray,
    trans: np.ndarray,
    face_forward: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Canonicalize SMPL poses by removing the first frame's yaw (heading).

    Removes the rotation around the vertical (Y) axis at frame 0 so that all
    sequences start with a consistent heading. Turning dynamics are preserved.
    NaN frames (no detection) are left as NaN.

    Assumes Y-vertical and the body's local +Z axis is the forward direction.
    When the subject is lying down (forward axis nearly vertical), falls back
    to the local +Y axis (head-to-toe direction) to determine heading.

    Args:
        poses: (T, P) array of pose parameters (first 3 = root axis-angle).
        trans: (T, 3) array of root translations.
        face_forward: If True, the body faces +Z at frame 0. If False (default),
            the body faces -Z (i.e., toward a camera looking along +Z).

    Returns:
        poses_canon: (T, P) canonicalized poses.
        trans_canon: (T, 3) canonicalized translations (horizontal origin at frame 0).
    """
    poses = np.array(poses)
    trans = np.array(trans)

    root_orient = poses[:, :3]
    valid = ~np.isnan(root_orient).any(axis=1)

    R_roots = Rotation.from_rotvec(root_orient[valid])
    mats = R_roots.as_matrix()

    # Project local forward (+Z) axis onto ground plane to extract yaw.
    # If the person is lying down, +Z points roughly vertical and its
    # ground-plane projection is degenerate — fall back to the +Y axis
    # (head-to-toe direction when horizontal).
    forward = mats[0, :, 2].copy()
    forward[1] = 0.0
    if np.linalg.norm(forward) < 0.3:
        forward = mats[0, :, 1].copy()
        forward[1] = 0.0
    forward /= np.linalg.norm(forward) + 1e-8
    yaw0 = np.arctan2(forward[0], forward[2])

    if not face_forward:
        yaw0 += np.pi

    R_yaw0 = Rotation.from_euler("y", yaw0)
    R_canon = (R_yaw0.inv() * R_roots).as_rotvec()

    trans_canon = np.full_like(trans, np.nan)
    trans_canon[valid] = (R_yaw0.inv().as_matrix() @ trans[valid].T).T
    origin = trans_canon[valid][0, [0, 2]]
    trans_canon[valid] -= np.array([origin[0], 0.0, origin[1]])

    poses_canon = np.copy(poses)
    poses_canon[valid, :3] = R_canon

    return poses_canon, trans_canon
