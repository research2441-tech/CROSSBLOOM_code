# CROSSBLOOM: cross-crop flower-stage transfer and pollination dose policy

This folder holds the code for the manuscript *Label-Free Cross-Crop Transfer of Flower-Stage Recognition and Pollination Dose Policy with Foundation-Model Stage Prototypes and a Value-of-Information Bound on Active Labelling*. It covers the procedural six-crop flower-stage benchmark, frozen foundation-model feature extraction, the CROSSBLOOM transfer model, the baselines, nine active labelling rules and every experiment, table and figure.

## Files

| File | Purpose |
|---|---|
| `render.py` | Procedural renderer: six crops (apple, pear, cherry, almond, peach, kiwifruit), five stages (bud, balloon, open, ageing, petal fall), continuous phenological clock, nuisance factors and four shift modes (dark, blur, occlusion, scale). |
| `featurize.py` | Renders the benchmark (1600 images per crop, plus 300 per crop for each shift) and extracts frozen DINOv2-S/14 (CLS + mean token) and CLIP ViT-B/32 features with ONNX Runtime. |
| `crossbloom.py` | Crop utilities and Bayes dose, value captured, EVPI, the stage subspace, Bayesian stage prototypes, the label-weighted pool with a target probe (`CrossBloom`), baselines (linear probes, CORAL) and the acquisition rules (random, entropy, margin, core-set, k-means, BADGE, EVPI, DF-AL). |
| `exp_c.py` | Experiment drivers: `hp_select` (nested hyperparameter selection), `zeroshot` (CLIP prompts), `e1` (transfer against budget), `e2` (label equivalence against number of source crops), `e3` (active labelling), `e4` (dose policy transfer), `e5` (imaging shifts), `timing`. |
| `diag_al.py`, `conf_c.py`, `evpi_c.py` | Diagnostics: boundary proximity of selected labels, confusion matrices, predicted EVPI against realised regret. |
| `analyze_c.py` | Aggregates results into `numbers_c.json`, with Wilcoxon, Holm, rank-biserial, Friedman and bootstrap intervals. |
| `figs_c.py` | Draws all grayscale figures into `figs/`. |

## Models

Download these ONNX files into `models/`:

- `dino_small.onnx` from `https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model.onnx`
- `clip_vision_model.onnx`, `clip_text_model.onnx` and `clip_tokenizer.json` from `https://huggingface.co/Xenova/clip-vit-base-patch32` (files `onnx/vision_model.onnx`, `onnx/text_model.onnx`, `tokenizer.json`)

## Reproduce

```bash
pip install -r requirements.txt
python featurize.py                 # main benchmark
for s in dark blur occlusion scale; do python featurize.py $s; done
python exp_c.py hp_select zeroshot e1 e2 e3 e4 e5 timing
python diag_al.py; python conf_c.py; python evpi_c.py
python analyze_c.py
python figs_c.py arch samples utility curves equiv matrix space al policy shift conf evpi
```

All randomness is seeded. Feature extraction takes about 30 minutes on two CPU cores; the experiments take a few hours, most of it in the decision-focused active labelling runs.

## Notes

- Images are rendered, not photographed; the agronomic utilities are stylised (see the manuscript, Section IV-A).
- No network weights are trained; every model operates on frozen features.

## License

MIT
