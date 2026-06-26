"""Inference: load a trained checkpoint and predict joint contact forces.

The public entry point is :class:`ForceModel`. It bundles the network with the
feature stats and optional text assets, so that state isn't threaded through
every call. With the V-JEPA 2 variant, leave ``activity=None`` and text
conditioning is disabled (zeroed), matching training's modality dropout; pick the
joint to read out via ``joint`` + ``side``.
"""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from jcf.features import (
    JOINT_VOCAB,
    SIDE_VOCAB,
    build_motion_features,
    build_text_label,
)
from jcf.model import ForcePredictor
from jcf.vjepa import load_vjepa_features, vjepa_frame_positions

# all-MiniLM-L6-v2 output dimension; used as the zero text embedding when no
# activity label is supplied (the intended V-JEPA 2 path).
_TEXT_EMBED_DIM = 384


class ForceResult(NamedTuple):
    """Predicted joint contact forces over a sequence (invalid frames dropped).

    Attributes:
        forces: (T_valid, 3) predicted mean forces in BW units.
        time: (T_valid,) time axis in seconds.
        sigma: (T_valid, 3) predicted std deviation (uncertainty).
    """

    forces: np.ndarray
    time: np.ndarray
    sigma: np.ndarray


class ForceModel:
    """A trained force predictor plus everything needed to run it.

    Wraps the :class:`~jcf.model.ForcePredictor` network together with the
    feature-normalisation statistics and the optional text-conditioning assets.
    Build one with :meth:`from_checkpoint`, then call :meth:`predict`.
    """

    def __init__(
        self,
        model: ForcePredictor,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        *,
        cfg: dict | None = None,
        text_vocab: dict[str, int] | None = None,
        text_embeddings: np.ndarray | None = None,
        device: str | torch.device = "cpu",
    ):
        self.model = model
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.cfg = cfg or {}
        self.text_vocab = text_vocab
        self.text_embeddings = text_embeddings
        self.device = device

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> "ForceModel":
        """Load a trained model from a checkpoint directory (or ``.pt`` file).

        The directory must contain the ``.pt`` weights and ``feat_stats.npz``.
        ``text_vocab.json`` / ``text_embeddings.npy`` are optional — they are
        only needed to condition on a curated activity label (not used by the
        V-JEPA 2 variant). Pass either the directory or the ``.pt`` file path.
        """
        checkpoint_path = Path(checkpoint_path)
        if checkpoint_path.is_dir():
            ckpt_dir = checkpoint_path
            weights_path = ckpt_dir / "model.pt"
        else:
            weights_path = checkpoint_path
            ckpt_dir = checkpoint_path.parent

        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]

        # Optional text conditioning assets
        text_vocab = None
        vocab_path = ckpt_dir / "text_vocab.json"
        if vocab_path.exists():
            with open(vocab_path) as f:
                text_vocab = json.load(f)

        text_embeddings = None
        emb_path = ckpt_dir / "text_embeddings.npy"
        if emb_path.exists():
            text_embeddings = np.load(emb_path)

        # Required feature normalisation statistics
        stats = np.load(ckpt_dir / "feat_stats.npz")
        feat_mean, feat_std = stats["mean"], stats["std"]

        model = ForcePredictor(
            num_joints=2,
            pose_dim=len(feat_mean),
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            dropout=0.0,  # disabled at inference
            use_vjepa=cfg.get("use_vjepa", False),
            use_rope=cfg.get("use_rope", False),
            use_adaln=cfg.get("use_adaln", False),
        ).to(device)

        state = ckpt["model_state_dict"]
        state.pop("pos_enc.pe", None)  # recomputed deterministically at init
        model.load_state_dict(state, strict=False)
        model.eval()

        return cls(
            model,
            feat_mean,
            feat_std,
            cfg=cfg,
            text_vocab=text_vocab,
            text_embeddings=text_embeddings,
            device=device,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        *,
        filename: str = "model.pt",
        revision: str | None = None,
        device: str | torch.device = "cpu",
        cache_dir: str | Path | None = None,
        token: str | None = None,
    ) -> "ForceModel":
        """Load a published checkpoint from the Hugging Face Hub.

        Downloads the weights, ``feat_stats.npz``, and the optional text assets
        (if the repo has them) and returns a ready model — the Hub equivalent of
        :meth:`from_checkpoint`.

        Args:
            repo_id: Hub repo, e.g. ``"jeylau/jcf"``.
            filename: Weights file within the repo (default ``"model.pt"``).
            revision: Optional git revision / tag to pin a specific version.
            token: Access token, for private or gated repos.
        """
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:  # pragma: no cover - huggingface_hub is a dep
            raise ImportError(
                "ForceModel.from_pretrained requires huggingface_hub; install it "
                "with `pip install huggingface_hub`."
            ) from e

        # Pull just the checkpoint assets into a local snapshot dir, then reuse
        # the on-disk loader (which handles the optional text assets itself).
        local_dir = snapshot_download(
            repo_id,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            allow_patterns=["*.pt", "*.npz", "*.json", "*.npy"],
        )
        return cls.from_checkpoint(Path(local_dir) / filename, device=device)

    @torch.no_grad()
    def predict(
        self,
        npz_path: str | Path,
        joint: str,
        side: str,
        *,
        vjepa_path: str | Path | None = None,
        activity: str | None = None,
        param: str = "none",
    ) -> ForceResult:
        """Predict forces for a full SMPL sequence (no cropping, no padding).

        Args:
            npz_path: Preprocessed pose features (.npz) with rot6d, joints,
                trans, shape, fps.
            joint: One of "hip", "knee".
            side: Implant side, "left" or "right".
            vjepa_path: V-JEPA 2 .h5 features for this sequence (optional, used
                only when the model was trained with use_vjepa).
            activity: Optional activity label. If None (default), text
                conditioning is disabled (zeroed) — the intended path for the
                V-JEPA model. If given, the model must have been loaded with
                text_vocab + text_embeddings.

        Returns:
            A :class:`ForceResult` with invalid frames already dropped.
        """
        npz = np.load(npz_path)
        shape = npz["shape"]  # (B,)
        fps = float(npz["fps"])

        feat, valid = build_motion_features(
            npz["rot6d"], npz["joints"], npz["trans"], fps
        )
        T = len(feat)
        feat = (feat - self.feat_mean) / self.feat_std

        pose_t = torch.from_numpy(feat).float().unsqueeze(0).to(self.device)
        shape_t = torch.from_numpy(shape).float().unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(valid).unsqueeze(0).to(self.device)
        text_emb_t = self._text_embedding(activity, param)

        joint_id = torch.tensor([JOINT_VOCAB[joint]], device=self.device)
        side_id = torch.tensor([SIDE_VOCAB[side]], device=self.device)

        vjepa_t = vjepa_mask_t = vjepa_fpos_t = None
        if self.model.use_vjepa and vjepa_path is not None:
            vjepa_t, vjepa_mask_t, vjepa_fpos_t = self._load_vjepa(vjepa_path, T)

        mu_t, log_var_t = self.model(
            pose_t,
            shape_t,
            text_emb_t,
            joint_id,
            side_id,
            mask_t,
            vjepa_t,
            vjepa_mask_t,
            vjepa_fpos_t,
        )
        pred = mu_t.squeeze(0).cpu().numpy()  # (T, 3)
        sigma = np.sqrt(np.exp(log_var_t.squeeze(0).cpu().numpy()))  # (T, 3)
        time = np.arange(T) / fps

        # Discard invalid frames — model outputs are meaningless there.
        return ForceResult(forces=pred[valid], time=time[valid], sigma=sigma[valid])

    def _text_embedding(self, activity: str | None, param: str) -> torch.Tensor:
        """Resolve the (1, 384) text-conditioning embedding for this call.

        Default (activity=None) zeros it out, matching the V-JEPA variant
        trained with text modality dropout.
        """
        if activity is not None:
            if self.text_vocab is None or self.text_embeddings is None:
                raise ValueError(
                    "activity given but text_vocab/text_embeddings missing. "
                    "Load a checkpoint with text assets, or leave activity=None "
                    "to run without text (V-JEPA 2 mode)."
                )
            label = build_text_label(activity, param)
            emb = self.text_embeddings[self.text_vocab.get(label, 0)]
        else:
            emb = np.zeros(_TEXT_EMBED_DIM, dtype=np.float32)
        return torch.from_numpy(emb).float().unsqueeze(0).to(self.device)

    def _load_vjepa(
        self, vjepa_path: str | Path, num_frames: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load and pack V-JEPA tokens + their frame positions for one sequence."""
        data = load_vjepa_features(vjepa_path)
        features = data["features"]  # (num_clips, 32, hidden_dim)
        flat = features.reshape(-1, features.shape[-1])  # (V, hidden_dim)

        # Absolute frame position of each temporal token (full sequence, no crop)
        positions = np.clip(
            vjepa_frame_positions(data["clip_timestamps"]), 0, num_frames - 1
        )

        vjepa_t = torch.from_numpy(flat).float().unsqueeze(0).to(self.device)
        vjepa_mask_t = torch.ones(1, len(flat), dtype=torch.bool, device=self.device)
        vjepa_fpos_t = torch.tensor(
            positions, dtype=torch.long, device=self.device
        ).unsqueeze(0)
        return vjepa_t, vjepa_mask_t, vjepa_fpos_t
