import numpy as np
import torch

from jcf.rotation import rotation_6d_to_matrix

JOINT_VOCAB = {"hip": 0, "knee": 1}
SIDE_VOCAB = {"left": 0, "right": 1}


def build_text_label(activity: str, param: str) -> str:
    """Combine activity and param into a single label string."""
    if param != "none":
        return f"{activity} {param}"
    return activity


def _extract_yaw_from_rot6d(rot6d_root: np.ndarray) -> np.ndarray:
    """Extract yaw angle (rotation about Y) from a sequence of 6D root rotations.

    Converts 6D -> rotation matrix, then extracts yaw from the forward direction
    (+Z column of R projected onto the XZ ground plane).

    Args:
        rot6d_root: (T, 6) first-joint 6D rotations.

    Returns:
        yaw: (T,) yaw angles in radians.
    """
    R = rotation_6d_to_matrix(torch.from_numpy(rot6d_root).float())  # (T, 3, 3)
    # Forward direction = third column of R (where local +Z maps to in world)
    forward = R[:, :, 2].numpy()  # (T, 3)
    return np.arctan2(forward[:, 0], forward[:, 2])  # (T,)


def build_motion_features(
    rot6d: np.ndarray,
    joints: np.ndarray,
    trans: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build motion feature representation from raw pose data.

    Returns:
        feat: (T, 430) feature array.
        valid: (T,) boolean mask (False where input had NaNs).
    """
    T = len(rot6d)
    valid = ~np.isnan(rot6d).any(axis=1)

    rot6d_c = np.nan_to_num(rot6d, nan=0.0)
    joints_c = np.nan_to_num(joints, nan=0.0)
    trans_c = np.nan_to_num(trans, nan=0.0)

    root_height = trans_c[:, 1:2]
    root_yaw = np.unwrap(_extract_yaw_from_rot6d(rot6d_c[:, :6]))
    world_vel_xz = (
        np.diff(trans_c[:, [0, 2]], axis=0, prepend=trans_c[:1, [0, 2]]) * fps
    )
    cos_y = np.cos(root_yaw)
    sin_y = np.sin(root_yaw)
    root_vel_xz = np.stack(
        [
            cos_y * world_vel_xz[:, 0] + sin_y * world_vel_xz[:, 1],
            -sin_y * world_vel_xz[:, 0] + cos_y * world_vel_xz[:, 1],
        ],
        axis=-1,
    )
    root_angvel_y = np.diff(root_yaw, prepend=root_yaw[:1])[:, None] * fps
    rel_pos = (joints_c[:, 1:] - joints_c[:, :1]).reshape(T, -1)
    rel_vel = np.diff(rel_pos, axis=0, prepend=rel_pos[:1]) * fps

    # Joint angular velocity (rot6d first derivative)
    rot6d_vel = np.diff(rot6d_c, axis=0, prepend=rot6d_c[:1]) * fps  # (T, 144)

    parts = [
        root_angvel_y,  # (T, 1)
        root_vel_xz,  # (T, 2)
        root_height,  # (T, 1)
        rot6d_c,  # (T, 144)
        rel_pos,  # (T, 69)
        rel_vel,  # (T, 69)
        rot6d_vel,  # (T, 144)
    ]  # 430D

    feat = np.concatenate(parts, axis=-1)
    return feat, valid
