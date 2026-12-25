# Visual Inspection Station

Looks at one photo of a stamped plate at a time and decides: pass, reject, or send to a person.

> This is a personal demo project on synthetic data. Every picture is drawn by a program in this repository; none comes from a factory. The numbers it produces describe how the system does on these drawings, not on a real line.

Work in progress. Everything described here runs. Results on the held-out test split will be published once the pipeline is frozen; until then there are none, and the numbers the pages show come from the validation parts the limits were chosen on.

## Run it

Python 3.11 or newer. No GPU, no API key, no account.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m inspection.api --demo
```

Open http://127.0.0.1:8280, pick the supervisor, and start the belt. A simulated camera draws a new part every two seconds. The demo listens on this computer only, because anyone who can open it can sign in as anyone.

Without the pages:

```bash
python -m inspection.cli data/samples/*.png
```

For real use, leave out `--demo`, add people with `python -m inspection.accounts add "Name" --role reviewer`, and give cameras a key through `INSPECT_API_KEYS` (see `.env.example`). `docs/api.md` describes the HTTP interface.

## How a verdict is reached

1. **Is the picture usable?** Too dark, too noisy, or taken from the wrong place: nothing is decided, a person looks.
2. **Locate.** Edges are found by geometry, the plate is straightened, and every hole is measured in millimetres.
3. **Known defects.** A small network trained from scratch marks scratches, edge chips and stains.
4. **Anything unusual.** The part is compared with features and colours of good parts. This needs no example of a defect.
5. **Rules.** Code, not a model, applies the acceptance limits in `config/part.json` and the thresholds stored with the model. A finding that is uncertain, or too close to a limit, goes to a person. So does anything that looks like no good part.

## What happens when things change

* **The light or the camera changes.** Eight numbers from every picture are followed with a control chart. When they shift, the station says so, becomes stricter, and has a person look at one in four parts it would pass, until the pictures are normal again.
* **Someone moves the limits.** Two limits can be moved: how clean a part must look to pass, and how sure the station must be to reject. The page shows what that would have done on parts whose condition is known. Who changed what, and when, is in the log.
* **A model is retrained from the reviews.** The new version is compared with the one in use on the same 1,020 parts. If it misses one defect more, passes one unknown defect more, or rejects one good part more, it cannot be put in use. Those parts are a split of their own, not the test split.

## Train a model

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # the CPU build
pip install -r requirements-train.txt
python -m training.run --name v2
```

A first training needs one pretrained file, timm's `resnet18.a1_in1k` (Apache-2.0, 47 MB); the command says where to get it if it is missing. Retraining from reviews, on the Models page, does not need it.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The pages are built from `web/` with `npm ci && npm run build`. The result is committed, so that nothing but Python is needed to run the station.

## License

MIT, see `LICENSE`. The feature extractor inside `models/*/features.onnx` is derived from timm's `resnet18.a1_in1k` weights (Apache-2.0, trained on ImageNet); see `THIRD_PARTY.md`.
