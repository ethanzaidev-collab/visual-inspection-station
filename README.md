# Visual Inspection Station

Looks at one photo of a stamped plate at a time and decides: pass, reject, or send to a person.

> This is a personal demo project on synthetic data. Every picture is drawn by a program in this repository; none comes from a factory. The numbers it produces describe how the system does on these drawings, not on a real line.

Work in progress. What runs today: the picture generator, training, the inspection pipeline, a command line and an HTTP interface. Results on the held-out test split will be published here once the pipeline is frozen; until then there are none.

## Run it

Python 3.11 or newer. No GPU, no API key, no account.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m inspection.cli data/samples/*.png
```

The HTTP interface:

```bash
python -m inspection.api          # prints a key for this run; listens on 127.0.0.1:8280
curl -H "X-API-Key: <the key>" --data-binary @data/samples/scratch-0.png http://127.0.0.1:8280/api/inspections
```

## How a verdict is reached

1. **Locate.** Edges are found by geometry, the plate is straightened, and every hole is measured in millimetres.
2. **Known defects.** A small network trained from scratch marks scratches, edge chips and stains.
3. **Anything unusual.** The part is compared with features of good parts. This needs no example of a defect.
4. **Rules.** Code, not a model, applies the acceptance limits in `config/part.json` and the thresholds stored with the model. A finding that is uncertain, or too close to a limit, goes to a person. So does anything that looks like no good part.

## Train a model

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # the CPU build
pip install -r requirements-train.txt
python -m training.run --name v2
```

This needs one pretrained file, timm's `resnet18.a1_in1k` (Apache-2.0, 47 MB); the command says where to get it if it is missing.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## License

MIT, see `LICENSE`. The feature extractor inside `models/*/features.onnx` is derived from timm's `resnet18.a1_in1k` weights (Apache-2.0, trained on ImageNet); see `THIRD_PARTY.md`.
