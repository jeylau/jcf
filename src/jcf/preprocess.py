"""Preprocess raw NLF .npz files into clean .npz pose features.

Per video: select track 0, smooth (shared-beta IRLS), canonicalize the root,
re-run FK, and save rot6d / joints / trans / shape / fps.

Usage:
  python -m jcf.preprocess --nlf-dir data/nlf --output-dir data/smpl_features
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from jcf.filters import smooth_nlf_poses
from jcf.nlf import canonicalize_poses, decompress_data, load_model
from jcf.rotation import axis_angle_to_matrix, matrix_to_rotation_6d


def _module_device(module: torch.nn.Module) -> torch.device:
    """Best-effort device of a (TorchScript) smplfitter module or body model."""
    for collection in (module.parameters, module.buffers):
        try:
            return next(iter(collection())).device
        except (StopIteration, AttributeError, RuntimeError, TypeError):
            continue
    return torch.device("cpu")


# Per-worker globals, initialized once per process
_fitter = None
_body_model = None


def _init_worker(model_path: str):
    global _fitter, _body_model
    model = load_model(model_path)
    _fitter = model.fitters.smpl
    _body_model = model.body_models.smpl


def _worker(args):
    nlf_path, out_path, detect_splits = args
    return preprocess_one(nlf_path, out_path, _fitter, _body_model, detect_splits)


def preprocess_one(
    nlf_path: str | Path,
    output_path: str | Path,
    fitter,
    body_model,
    detect_splits: bool = False,
) -> bool:
    """Process a single raw NLF .npz file into a clean .npz.

    Returns True if successful, False if skipped (e.g. no detections).
    """
    data, metadata = decompress_data(str(nlf_path))
    if not data:
        return False

    # FPS was recorded at NLF-extraction time and travels in the metadata.
    fps = metadata.get("fps")
    if fps is None:
        print(f"  No FPS in {nlf_path.stem}, skipping")
        return False

    # Select track 0: (T, K, ...) → (T, ...)
    vertices = data["vertices"][:, 0] / 1000  # mm → m
    joints = data["joints"][:, 0] / 1000
    v_uncert = data["vertex_uncertainties"][:, 0]
    j_uncert = data["joint_uncertainties"][:, 0]

    # Smooth and fit SMPL on the model's device (CUDA when the caller loaded the
    # NLF model on GPU; CPU for the batch worker pool).
    device = _module_device(body_model)
    result = smooth_nlf_poses(
        vertices=vertices,
        joints=joints,
        vertex_uncertainties=v_uncert,
        joint_uncertainties=j_uncert,
        fitter=fitter,
        body_model=body_model,
        fps=fps,
        detect_splits=detect_splits,
        device=device,
    )

    poses = result["pose_rotvecs"].numpy()  # (T, 72)
    betas = result["shape_betas"].numpy()  # (T, B) with shared beta
    trans = result["trans"].numpy()  # (T, 3)

    # Canonicalize root orientation
    poses_canon, trans_canon = canonicalize_poses(poses, trans)

    # Extract single shared shape (they're all the same from share_beta=True)
    # Take the first valid (non-NaN) frame
    valid_mask = ~np.isnan(betas).any(axis=1)
    if not valid_mask.any():
        return False
    shape = betas[valid_mask][0]  # (B,)

    T = len(poses_canon)

    # Re-run FK on canonical poses to get joint positions consistent with
    # the canonicalized root orientation and translation.
    poses_canon_aa = torch.from_numpy(
        np.nan_to_num(poses_canon, nan=0.0).reshape(T, 24, 3)
    ).float()
    betas_broadcast = torch.from_numpy(np.tile(shape, (T, 1))).float()
    trans_canon_t = torch.from_numpy(np.nan_to_num(trans_canon, nan=0.0)).float()

    with torch.no_grad():
        fk = body_model.forward(
            poses_canon_aa.to(device),
            betas_broadcast.to(device),
            trans_canon_t.to(device),
        )
    joints_canon = fk["joints"].cpu().numpy()[:, :24]  # first 24 standard joints

    # Restore NaN on invalid frames (propagate from original poses)
    invalid = np.isnan(poses_canon).any(axis=1)  # (T,)
    joints_canon[invalid] = np.nan

    # Convert axis-angle → 6D rotation (globally continuous representation).
    # Invalid frames are zeroed before conversion, then NaN'd back after.
    rot6d = matrix_to_rotation_6d(axis_angle_to_matrix(poses_canon_aa))  # (T, 24, 6)
    rot6d = rot6d.numpy().reshape(T, 144)
    rot6d[invalid] = np.nan

    np.savez_compressed(
        output_path,
        rot6d=rot6d.astype(np.float32),  # (T, 144)
        joints=joints_canon.astype(np.float32),  # (T, 24, 3)
        shape=shape.astype(np.float32),  # (B,)
        trans=trans_canon.astype(np.float32),  # (T, 3)
        fps=np.float32(fps),
    )
    return True


def preprocess_all(
    nlf_dir: str | Path,
    output_dir: str | Path,
    model_path: str = "models/nlf_l_multi.torchscript",
    overwrite: bool = False,
    num_workers: int = 0,
    detect_splits: bool = False,
):
    nlf_dir = Path(nlf_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nlf_files = sorted(nlf_dir.glob("*.npz"))
    if not nlf_files:
        print(f"No NLF .npz files found in {nlf_dir}")
        return

    jobs = []
    skipped = 0
    for nlf_path in nlf_files:
        out_path = output_dir / (nlf_path.stem + ".npz")
        if out_path.exists() and not overwrite:
            skipped += 1
        else:
            jobs.append((nlf_path, out_path, detect_splits))

    if num_workers == 0:
        num_workers = os.cpu_count() or 1

    failed = 0
    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(model_path,),
    ) as pool:
        futures = {pool.submit(_worker, job): job[0] for job in jobs}
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Preprocessing",
        ):
            nlf_path = futures[future]
            try:
                ok = future.result()
                if not ok:
                    failed += 1
            except Exception as e:
                print(f"Failed on {nlf_path.name}: {e}")
                failed += 1

    total = len(nlf_files)
    processed = total - skipped - failed
    print(
        f"Done: {processed} processed, {skipped} skipped, {failed} failed / {total} total"
    )


def main():
    parser = argparse.ArgumentParser(description="Preprocess NLF .npz → clean .npz")
    parser.add_argument("--nlf-dir", type=Path, default=Path("data/nlf"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/smpl_features"))
    parser.add_argument("--model-path", default="models/nlf_l_multi.torchscript")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--num-workers", type=int, default=0, help="Parallel workers (0 = all CPUs)"
    )
    parser.add_argument(
        "--detect-splits",
        action="store_true",
        help="Detect discontinuities and smooth each segment independently",
    )
    args = parser.parse_args()

    preprocess_all(
        nlf_dir=args.nlf_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        overwrite=args.overwrite,
        num_workers=args.num_workers,
        detect_splits=args.detect_splits,
    )


if __name__ == "__main__":
    main()
