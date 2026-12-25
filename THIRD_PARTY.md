# Third-party material in this repository

| What | Where | Source | License |
|---|---|---|---|
| ResNet-18 weights, first three stages | `models/*/features.onnx` | [timm/resnet18.a1_in1k](https://huggingface.co/timm/resnet18.a1_in1k), exported to ONNX without other changes | Apache-2.0, text in `licenses/Apache-2.0.txt` |

The weights were trained by their authors on ImageNet. No ImageNet picture is included here.

The method of the anomaly check follows PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022). The code is written for this project.

Why not Ultralytics YOLO, which many job posts name: it is AGPL-3.0, and its publisher states that models trained with it are too. That does not fit an MIT repository, or a client who wants to keep their own code private.
