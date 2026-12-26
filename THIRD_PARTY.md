# Third-party material in this repository

| What | Where | Source | License |
|---|---|---|---|
| ResNet-18 weights, first three stages | `models/*/features.onnx` | [timm/resnet18.a1_in1k](https://huggingface.co/timm/resnet18.a1_in1k), exported to ONNX without other changes | Apache-2.0, text in `licenses/Apache-2.0.txt` |
| Barlow Semi Condensed, the typeface of the pages | `inspection/pages/assets/*.woff2` | [Fontsource](https://fontsource.org/fonts/barlow-semi-condensed), by Jeremy Tribby | SIL Open Font License 1.1, text in `licenses/OFL-1.1-Barlow.txt` |
| Svelte's runtime, compiled into the pages | `inspection/pages/assets/*.js` | [svelte.dev](https://svelte.dev) | MIT, text in `licenses/MIT-Svelte.txt` |

The weights were trained by their authors on ImageNet. No ImageNet picture is included here.

Building the pages uses Vite, which brings lightningcss (MPL-2.0). It is a build tool: none of it is in this repository or in the built pages.

VisA (Zou et al., "SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation", ECCV 2022, CC BY 4.0) was used for one experiment. None of its pictures is in this repository, only the counts in `eval/results/visa-pcb1.json` and `eval/results/visa/`.

The Metal Surface Defect Dataset (Lin Wu et al., "A dataset for surface defect detection on complex structured parts based on photometric stereo", Scientific Data 12, 2025; data: https://doi.org/10.57760/sciencedb.10794, CC BY 4.0) was used for the experiment on real castings. None of its pictures is in this repository. `data/splits/castings.csv` lists their names with a split made here and the kinds of defect they were marked with; `eval/results/castings*` holds scores and counts.

DINOv2 ViT-S/14 (Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", 2023; Apache-2.0) was used in that experiment and in one on VisA. Its weights are not in this repository. `training/vit.py` is an implementation written here that loads them.

The method of the anomaly check follows PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022). The code is written for this project.

Why not Ultralytics YOLO, which many job posts name: it is AGPL-3.0, and its publisher states that models trained with it are too. That does not fit an MIT repository, or a client who wants to keep their own code private.
