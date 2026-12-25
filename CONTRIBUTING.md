# Contributing to ISL Translator

Thank you for helping make Indian Sign Language more accessible. Contributions of all sizes are welcome — code, data, documentation, testing with real signers, and feedback from the deaf and hard-of-hearing community are especially valuable.

## Ways to contribute

- **Report a bug** — open an issue with steps to reproduce, your OS/Python version, and what you expected.
- **Request a sign** — open a "Sign request" issue. New vocabulary needs example videos; if you can record or source ISL clips (with permission), say so.
- **Improve the model** — better accuracy, more signs, signer-independent evaluation.
- **Improve docs** — setup help, translations, accessibility notes.
- **Test with signers** — if you sign ISL or work with people who do, real-world feedback is the most valuable contribution of all.

## Development setup

```bash
git clone https://github.com/AniketKumar0101/isl-translator.git
cd isl-translator
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py             # video-upload + live demo
```

## Making a change

1. Fork the repo and create a branch: `git checkout -b fix/short-description`
2. Keep changes focused — one fix or feature per pull request.
3. If you change the model or vocabulary, update `config.yaml`, the README model card, and report test accuracy on the held-out split (`python src/evaluate.py`). Honest numbers matter here: report per-sign recall, not just the headline accuracy.
4. Never commit raw dataset videos. The INCLUDE dataset is CC-BY-4.0 from Zenodo — see `DATASET_ATTRIBUTION.md`.
5. Open a pull request describing what changed and how you tested it.

## Code style

- Python 3.10+, type hints where practical.
- Keep the confidence/uncertainty display honest — never show a low-confidence guess as a certain answer. This is an accessibility tool; wrong-but-confident output is worse than "unsure".

## Community

Be kind and assume good faith. See `CODE_OF_CONDUCT.md`. Maintainer: Aniket Kumar (@AniketKumar0101).
