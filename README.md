# SkinSense — source code notice

Student research project (NUS Skin Cancer). Non-commercial. **Not a medical device**: it cannot diagnose or rule
out melanoma.

## What is in this archive

- `website/edge/`: the on-device web page (HTML, JavaScript, and the model settings `model/model.json`). The ONNX
  model file itself is served alongside the page at `/model/skinsense-run6.onnx`.
- `training/`: the Python scripts used to build the splits, train, select checkpoints and evaluate the model, plus
  pinned package versions (`requirements-train.lock.txt`).
- `audit/`: the scripts used to audit the datasets.

The archive contains no images, patient data or row-level records. The datasets must be obtained from their
original sources.

## Licences

- **Model and code built with Ultralytics YOLO: AGPL-3.0.** Ultralytics states that models trained with its
  software are covered by AGPL-3.0. This archive is the corresponding source for the model served by this site.
  Licence text: https://www.gnu.org/licenses/agpl-3.0.txt
- **ONNX Runtime Web**: MIT licence (Microsoft), loaded from jsDelivr.
- **Training data** (not included):
  - HAM10000 (Tschandl, Rosendahl & Kittler, 2018; Harvard Dataverse, doi:10.7910/DVN/DBW86T): CC BY-NC 4.0.
  - ISIC Archive images, including PAD-UFES-20 (Pacheco et al., 2020) and Memorial Sloan Kettering normal-skin
    images: CC-BY, CC-BY-NC or CC-0 per image.

  Because of the CC BY-NC terms, the model may not be used commercially.

## Measured performance (held-out test set, run once)

- Dermoscopy: AUROC 0.919; melanoma caught 149/155; harmless lesions correctly not flagged 816/1,329.
- Clinical camera close-ups: AUROC 0.905; melanoma caught 72/79; harmless lesions not flagged 922/1,157.
- Normal skin: 0/191 flagged as melanoma.

Not tested: melanoma on darker skin (none in the data), hands or nails specifically, or real-world phone use.
