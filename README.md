# From Pixels to Newtons: Predicting In Vivo Joint Contact Forces from Monocular Video

Predicting instantaneous 3D hip and knee joint contact forces from an
uncalibrated monocular video—no markers, force plates, EMG, subject-specific
imaging, or musculoskeletal model.

This repository accompanies the paper _"From Pixels to Newtons: Predicting In Vivo Joint Contact Forces from Monocular Video"_
([arXiv](https://arxiv.org/abs/2606.06631)).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jeylau/jcf/blob/main/notebooks/demo.ipynb)
Run the full video → forces pipeline end to end, no local setup.

## Highlights

- **Forces from video alone.** No markers, force plates, EMG, imaging, or
  musculoskeletal simulation in the loop.
- **Laboratory-grade accuracy.** Matches subject-specific musculoskeletal
  simulations under leave-one-subject-out cross-validation on the _in vivo_
  OrthoLoad database (26 patients, 25 activities): hip 0.32 ± 0.08 BW,
  knee 0.23 ± 0.03 BW RMSE—validated against instrumented-implant recordings.
- **Generalizes zero-shot.** Rivals or outperforms prior published methods on an
  independent instrumented cohort, with no retraining.
- **No activity labels needed.** Frozen V-JEPA 2 features replace curated
  activity annotations at no loss in accuracy.
- **Inverse design.** A generative motion prior, steered by the predictor's
  gradients, proposes biomechanically plausible motion variants with reduced
  peak loading.

## Usage

Install from GitHub (not yet on PyPI):

```bash
pip install git+https://github.com/jeylau/jcf.git
```

Prediction is a single call on a preprocessed pose sequence:

```python
from jcf import ForceModel

model = ForceModel.from_pretrained(
    "jeylau/jcf"
)  # downloads weights from the Hugging Face Hub
result = model.predict("trial.npz", joint="knee", side="right")

result.time  # (T,) seconds
result.forces  # (T, 3) joint contact force in bodyweight (BW) units
result.sigma  # (T, 3) predicted uncertainty (std. dev.)
```

The call above is pose-only; for the accuracy reported in the paper, condition on
V-JEPA 2 features (`vjepa_path=...`) or an activity label (`activity=...`)—see the Colab notebook.

`trial.npz` is a preprocessed SMPL sequence. The full path from a raw video—pose estimation, smoothing, and optional V-JEPA 2 features—is in the
[Colab notebook](https://colab.research.google.com/github/jeylau/jcf/blob/main/notebooks/demo.ipynb).
Producing it locally needs a CUDA GPU and the third-party NLF pose estimator
([isarandi/nlf](https://github.com/isarandi/nlf)).

## Status

Released: inference (`ForceModel`), pretrained weights on the Hugging Face Hub, and an
end-to-end Colab demo. **The current pipeline assumes a roughly static camera.**
Moving cameras were handled in the paper's pipeline but are not
supported in this repo yet.

- [x] Inference (`ForceModel`) + weights on the Hub
- [x] End-to-end Colab demo (video → forces, with OrthoLoad ground truth)
- [ ] Camera pose estimation (Depth Anything 3) for moving cameras
- [ ] Inverse design (gradient-steered generative motion prior)
- [ ] OrthoLoad dataset curation utilities
- [ ] Training code

## Citation

If you use this code, data, or models, please cite:

```bibtex
@article{lauer2026pixels,
  title   = {From Pixels to Newtons: Predicting In Vivo Joint Contact Forces from Monocular Video},
  author  = {Jessy Lauer},
  journal = {arXiv preprint arXiv:2606.06631},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The trained model weights
are licensed separately under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(noncommercial use only), in keeping with the terms of the OrthoLoad data they
were trained on.

## Contact

jlauer@rowland.harvard.edu
