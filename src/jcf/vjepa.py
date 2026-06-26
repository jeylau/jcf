"""V-JEPA 2 video feature extraction and loading.

Frozen V-JEPA 2 features let the force model run without curated activity
labels. Features are stored as ``.h5``.
"""

from pathlib import Path

import h5py
import numpy as np
import torch


def load_vjepa_features(h5_path: str | Path) -> dict:
    """Load VJEPA2 features from an h5 file.

    Returns:
        dict with keys: features, clip_timestamps, source_video, total_frames, num_clips.
    """
    with h5py.File(h5_path, "r") as f:
        return {
            "features": f["features"][:],  # (num_clips, 32, hidden_dim)
            "clip_timestamps": f["clip_timestamps"][:],  # (num_clips, 2)
            "source_video": f.attrs["source_video"],
            "total_frames": int(f.attrs["total_frames"]),
            "num_clips": int(f.attrs["num_clips"]),
        }


def vjepa_frame_positions(
    clip_timestamps: np.ndarray,
    num_temporal_tokens: int = 32,
    tubelet_size: int = 2,
) -> np.ndarray:
    """Absolute frame index of each temporal V-JEPA token.

    Each clip contributes ``num_temporal_tokens`` temporal tokens, in order;
    token ``t`` summarises a ``tubelet_size``-frame tubelet, and we return the
    frame at the tubelet's centre. The result aligns one-to-one with the rows of
    ``features.reshape(-1, hidden_dim)``, so it can be used to position-encode the
    flattened token stream.

    Args:
        clip_timestamps: (num_clips, 2) [start, end] frame index per clip.

    Returns:
        (num_clips * num_temporal_tokens,) int array of frame-centre positions.
    """
    positions = []
    for clip_start, _ in clip_timestamps:
        for t in range(num_temporal_tokens):
            positions.append(clip_start + t * tubelet_size + tubelet_size // 2)
    return np.asarray(positions)


class VJEPAExtractor:
    """Frozen V-JEPA 2 feature extractor: load the model once, reuse for videos.

    Build with :meth:`load`, then call :meth:`extract` (or :meth:`extract_many`)::

        vjepa = VJEPAExtractor.load(dtype=torch.float16)
        vjepa.extract("trial.mp4", "trial.h5")
    """

    def __init__(self, model, processor, config: dict, device: str | torch.device):
        self.model = model
        self.processor = processor
        self.config = config
        self.device = device

    @classmethod
    def load(
        cls,
        model_id: str = "facebook/vjepa2-vitl-fpc64-256",
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        compile_model: bool = False,
    ) -> "VJEPAExtractor":
        """Load the V-JEPA 2 model and processor.

        Args:
            model_id: HF model identifier.
            device: Device to load on (auto-detect if None).
            dtype: torch dtype (e.g. torch.float16, torch.bfloat16; None = default).
        """
        from transformers import AutoModel, AutoVideoProcessor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        load_kwargs = {}
        if dtype is not None:
            load_kwargs["dtype"] = dtype

        model = AutoModel.from_pretrained(model_id, **load_kwargs).to(device).eval()
        if compile_model:
            model = torch.compile(model, mode="reduce-overhead")

        processor = AutoVideoProcessor.from_pretrained(model_id)

        config = {
            "tubelet_size": getattr(model.config, "tubelet_size", 2),
            "patch_size": getattr(model.config, "patch_size", 16),
            "hidden_size": getattr(model.config, "hidden_size", 1024),
            "image_size": getattr(model.config, "image_size", 224),
            "frames_per_clip": 64,  # fixed for this model variant
            "dtype": dtype,
            "device_type": device.split(":")[0]
            if isinstance(device, str)
            else device.type,
        }
        return cls(model, processor, config, device)

    def extract(
        self,
        video_path: str | Path,
        output_path: str | Path,
        batch_size: int = 4,
    ) -> str | Path:
        """Extract V-JEPA 2 features from one video and save to ``.h5``."""
        import framepump

        model, processor, config, device = (
            self.model,
            self.processor,
            self.config,
            self.device,
        )
        video_path = Path(video_path)

        frames = framepump.VideoFrames(video_path, dtype=np.uint8)  # HWC uint8
        total_frames = len(frames)

        clip_len = config["frames_per_clip"]
        tubelet_size = config["tubelet_size"]
        hidden_dim = config["hidden_size"]
        patch_size = config["patch_size"]
        image_size = config["image_size"]

        # Expected output shape
        temporal_tokens = clip_len // tubelet_size  # 64/2 = 32
        spatial_patches = (image_size // patch_size) ** 2

        clip_starts = list(range(0, total_frames, clip_len))

        all_features = []
        timestamps = []

        for batch_start in range(0, len(clip_starts), batch_size):
            batch_clip_starts = clip_starts[batch_start : batch_start + batch_size]

            all_frame_lists = []
            batch_timestamps = []

            for start in batch_clip_starts:
                end = min(start + clip_len, total_frames)
                clip = list(frames[start:end])  # decode just this clip (HWC frames)
                if len(clip) < clip_len:
                    clip = clip + [clip[-1]] * (clip_len - len(clip))  # pad w/ last
                all_frame_lists.append(clip)
                batch_timestamps.append([start, end])

            inputs = processor(all_frame_lists, return_tensors="pt").to(device)

            dtype = config.get("dtype")
            device_type = config.get("device_type", "cuda")

            if dtype is not None and device_type in ["cuda", "cpu"]:
                with (
                    torch.no_grad(),
                    torch.autocast(device_type=device_type, dtype=dtype),
                ):
                    outputs = model.get_vision_features(**inputs)
                    b = outputs.shape[0]
                    tokens = outputs.view(
                        b, temporal_tokens, spatial_patches, hidden_dim
                    )
                    pooled = tokens.float().mean(dim=2)  # (B, 32, D)
            else:
                with torch.no_grad():
                    outputs = model.get_vision_features(**inputs)
                    b = outputs.shape[0]
                    tokens = outputs.view(
                        b, temporal_tokens, spatial_patches, hidden_dim
                    )
                    pooled = tokens.mean(dim=2)  # (B, 32, D)

            all_features.append(pooled.cpu().numpy())
            timestamps.extend(batch_timestamps)

        all_features = np.concatenate(all_features, axis=0)

        with h5py.File(output_path, "w") as f:
            f.create_dataset("features", data=all_features, dtype=np.float32)
            f.create_dataset(
                "clip_timestamps", data=np.array(timestamps), dtype=np.int32
            )
            f.attrs["source_video"] = video_path.name
            f.attrs["total_frames"] = total_frames
            f.attrs["num_clips"] = len(all_features)

        return output_path

    def extract_many(
        self, video_paths: list[str | Path], output_dir: str | Path
    ) -> list[dict]:
        """Extract features for many videos — one ``.h5`` each."""
        from tqdm import tqdm

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for video_path in tqdm(video_paths, desc="Extracting features"):
            video_path = Path(video_path)
            output_path = output_dir / f"{video_path.stem}.h5"
            try:
                self.extract(video_path, output_path)
                results.append(
                    {"video": video_path.name, "output": output_path, "status": "ok"}
                )
            except Exception as e:
                results.append(
                    {"video": video_path.name, "error": str(e), "status": "failed"}
                )
        return results
