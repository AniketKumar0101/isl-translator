# Changelog

## v1.0.0 — 2026-10-22

First public open-source release.

- Transformer encoder (2 layers, 128-dim) over MediaPipe hand landmarks, 17 ISL signs.
- Trained on 358 real INCLUDE dataset videos; **70.1% test accuracy** on the signer-independent held-out split (47/67, chance = 5.9%).
- Streamlit demo: video upload with top-3 predictions, confidence display, and browser speech output.
- Live webcam mode (streamlit-webrtc) with smoothing, confidence gating (min 0.55), and anti-latch protection so shaky guesses show as "unsure" instead of a wrong answer.
- Per-class bias correction for over-predicted raised-hand signs (`she`, `good morning`, `good night`): zero `she` false positives on the test set, 90.6% accuracy on shown predictions.
- Anonymous usage analytics (prediction counts only, no images or personal data).
- Apache-2.0 licensed; dataset attribution in `DATASET_ATTRIBUTION.md`.
