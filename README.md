# Visual Inspection Station

[![tests](https://github.com/ethanzaidev-collab/visual-inspection-station/actions/workflows/tests.yml/badge.svg)](https://github.com/ethanzaidev-collab/visual-inspection-station/actions/workflows/tests.yml)

Looks at one photo of a stamped plate at a time and decides: pass, reject, or send to a person.

> This is a personal demo project on synthetic data. The station knows one part, and every picture of that part is drawn by a program in this repository. Its numbers describe how it does on these drawings, not on a real line. How far that is from real metal was tried in a separate experiment, on photographs of [real castings](#real-defects-on-real-castings) from a public dataset. The result is clearly worse.

On 5,600 drawn test parts that were locked away until the pipeline was finished, and used once: **none of 2,000 known defects was passed, none of 3,000 good parts was rejected, 4.1% of good parts were sent to a person, and 10 of 600 defects of kinds it had never been shown were passed.** The details, and what they do not say, are under [Results](#results).

## Demo

[![A dent, a kind of defect the model was never shown, marked as an unknown anomaly and sent to a person](docs/images/line-unknown-defect.jpg)](docs/demo.mp4)

**[Watch the demo (1 min 46 s)](docs/demo.mp4).** Recorded from the running station; only the wait for training is cut short. What was arranged for it is in [docs/demo_video_script.md](docs/demo_video_script.md).

| The light changed, and the station noticed | What each limit costs | A worse model is refused |
|---|---|---|
| ![Alarm on the line page](docs/images/line-light-dimmed.jpg) | ![The two limits and the counts behind them](docs/images/limits.jpg) | ![Comparison of two models](docs/images/model-refused.jpg) |

## How a verdict is reached

1. **Is the picture usable?** Too dark, too noisy, or taken from the wrong place: nothing is decided, a person looks.
2. **Locate.** Edges are found by geometry, the plate is straightened, and every hole is measured in millimetres.
3. **Known defects.** A small network trained from scratch marks scratches, edge chips and stains.
4. **Anything unusual.** The part is compared with features and colours of good parts. This needs no example of a defect.
5. **Rules.** Code, not a model, applies the acceptance limits in `config/part.json` and the thresholds stored with the model. A finding that is uncertain, or too close to a limit, goes to a person. So does anything that looks like no good part.

## What happens when things change

* **The light or the camera changes.** Eight numbers from every picture are followed with a control chart. When they shift, the station says so, becomes stricter, and has a person look at one in four parts it would pass, until the pictures are normal again.
* **Someone moves the limits.** Two limits can be moved: how clean a part must look to pass, and how sure the station must be to reject. The page shows what that would have done on parts whose condition is known. Who changed what, and when, is in the log.
* **A model is retrained from the reviews.** The new version is compared with the one in use on the same 1,020 parts. If it misses one defect more, passes one unknown defect more, or rejects one good part more, it cannot be put in use. Those parts are a split of their own, not the test split. It must not miss or wrongly reject more of the 1,750 validation parts either.

## What can go wrong, and what stops it

* **A model is fooled.** Models only say where something looks odd. Code decides, holes are measured, and a part that looks unlike the good ones goes to a person. That catches most defects no model was shown, not all: ten of 600 got through, see [Results](#results).
* **A person teaches it something wrong.** Twelve pitted parts were marked "released as good" and a model was trained from them. The gate refused it: it passed 2 unknown defects where the old one passed none (`eval/poisoned_reviews.py`). The gate can only catch what its 1,020 parts show.
* **Somebody hides a decision.** Reviews, limits, model changes and log entries can only be added. Each log entry carries the hash of the one before, so an edit in the database file shows. Someone who can rewrite the whole file can also rebuild the chain.
* **A stranger gets in.** Apart from signing in and a health check, every route needs a role or a key. The table of who may do what is written down twice, in the code and in the tests, and has to cover every route.
* **A hostile upload.** Size, format and pixel count are checked before anything is unpacked. File names are never used.

Review of this code found, among others, and fixed: good parts rejected wholesale under strong noise; a long faint scratch passed as two short ones; loosened limits making it easier for a worse model to pass the gate; a server error from oversized part numbers; a line page that recomputed the whole shift twice a second; and the exporter writing the builder's file paths into the model files. The tests were tried by breaking the code on purpose in 38 places. Six of those went unnoticed at first. One was a condition that did nothing and was removed; the other five now have tests. While filming the demo, a retrained model passed the gate although it missed one validation scratch more than the old one; the gate now looks at those parts too.

## Results

All numbers are for model v1 at its calibrated limits. "Passed" means shipped without a person looking.

### The sealed test split

The split was fixed before any model was trained. Training and calibration code refuses to open it. The code was committed, the test was run once on commit `8d92e07`, and nothing was changed afterwards to improve the result.

| | Count | Share | 95% interval |
|---|---|---|---|
| Known defects passed | 0 of 2,000 | 0% | 0 to 0.19% |
| Good parts rejected | 0 of 3,000 | 0% | 0 to 0.13% |
| Good parts sent to a person | 124 of 3,000 | 4.1% | 3.5 to 4.9% |
| Known defects sent to a person | 58 of 2,000 | 2.9% | 2.3 to 3.7% |
| Defects it was never shown, passed | 10 of 600 | 1.7% | 0.9 to 3.0% |

| Defect | Rejected | To a person | Passed |
|---|---|---|---|
| Scratch | 387 | 13 | 0 of 400 |
| Edge chip | 357 | 43 | 0 of 400 |
| Missing hole | 400 | 0 | 0 of 400 |
| Stain | 398 | 2 | 0 of 400 |
| Hole size | 400 | 0 | 0 of 400 |
| *Never shown:* crack | 124 | 25 | 1 of 150 |
| *Never shown:* rust | 117 | 32 | 1 of 150 |
| *Never shown:* swarf | 19 | 131 | 0 of 150 |
| *Never shown:* dent | 33 | 109 | **8 of 150** |

Shallow dents are the weak spot: they only bend the light a little.

**What these numbers do not say.** Training, validation and test parts come from the same drawing program. Real parts vary in ways it does not draw. The parts also leave a gap around each acceptance limit, because nobody could label a part inside it reliably: about 10% either way for scratches and stains, and wider for hole sizes (drawn within 0.18 mm or beyond 0.45 mm, with the limit at 0.3 mm) and edge chips (none below 1.3 mm, with the limit at 1 mm). Parts that close to a limit are common in a real plant and are not in these numbers. Expect worse on a real line, and measure it there.

Check them yourself, without the pictures: `python -m eval.replay_sealed` judges the stored measurements again. CI does so on every push and fails if a change to the rules would change a number.

### Worse pictures

450 parts of their own (200 good, 150 with a known defect, 100 with an unknown one), drawn again under five disturbances at five strengths, each picture judged alone. Across all 26 settings no known defect was passed, and one good part was rejected.

| Disturbance | Works as usual up to | Stops judging, sends everything to a person, from |
|---|---|---|
| Light | 0.8 to 1.25 times the usual | 0.6 times. At 1.5 times about a third is not judged |
| Blur | 0.6 px | 1.2 px |
| Rotation | 4° | 10°. At 6° half is not judged |
| Shift | 20 px (5 mm) | 60 px. At 35 px three quarters are not judged |
| Noise | 0.01 of full scale | 0.02 |

Between the tested strengths nothing was measured. Every row: `eval/results/robustness-v1.json`.

### Real defects on real castings

The plate above is drawn. This is what happens on real metal: photographs of aluminium castings from the [Metal Surface Defect Dataset](https://doi.org/10.57760/sciencedb.10794) (Wu et al., 2025, CC BY 4.0), with eight kinds of defect marked by its authors. Two finders learned from the defects of 753 parts: small heads on a frozen DINOv2-S, and a ResNet-18 trained in all its layers. Limits were chosen on 215 other parts. Then the code was committed (`75b6578`) and the sealed parts were judged once.

**At 5% false alarms they found 67% of the defective pictures and 86% of the defective parts. On parts photographed a month later, 50% and 73%.**

| | 322 parts from the same weeks | 221 parts a month later |
|---|---|---|
| Area under the ROC curve | 0.920 | 0.862 |
| Limit for 2% false alarms: defective pictures found | 381 of 706 (54%) | 200 of 549 (36%) |
| ... good pictures flagged | 25 of 1124 (2%) | 11 of 830 (1%) |
| Limit for 5% false alarms: defective pictures found | 474 of 706 (67%) | 273 of 549 (50%) |
| ... good pictures flagged | 55 of 1124 (5%) | 37 of 830 (4%) |
| Limit for 10% false alarms: defective pictures found | 558 of 706 (79%) | 363 of 549 (66%) |
| ... good pictures flagged | 108 of 1124 (10%) | 69 of 830 (8%) |
| Defective parts with at least one defect found, at 5% | 270 of 314 (86%) | 151 of 206 (73%) |
| Found ones pointed at in the right place, at 5% | 394 of 474 (83%) | 237 of 273 (87%) |
| Learning from good pictures only, DINOv2-S: found | 32 of 706 (5%) | 70 of 549 (13%) |
| ... good pictures flagged | 24 of 1124 (2%) | 126 of 830 (15%) |
| Learning from good pictures only, ResNet-18: found | 39 of 706 (6%) | 32 of 549 (6%) |
| ... good pictures flagged | 11 of 1124 (1%) | 76 of 830 (9%) |

| Defect | Found, same weeks | Found, a month later |
|---|---|---|
| Inclusion | 236 of 320 | 135 of 191 |
| Dent | 47 of 159 | 79 of 206 |
| Parting line crack | 127 of 137 | 35 of 62 |
| Mould scuffing | 35 of 44 | 1 of 8 |
| Pockmarks | 18 of 19 | 12 of 35 |
| Stamp collapse | 26 of 31 | 0 of 32 |
| Cut marks | 5 of 17 | 23 of 28 |
| Misrun | 2 of 3 | 1 of 1 |

What to take from it:

* **Real defects are much harder than drawn ones.** Many kinds are mostly found in the first column. Dents, which only bend the light, are mostly missed; they were the weak spot on the drawn plate too. This version should not pass or reject castings alone.
* **A month matters.** The same code and limits judged both columns; the parts, and perhaps the light and the moulds, had changed. "Stamp collapse" went from 26 of 31 to 0 of 32. A line needs the drift alarm, regular checks on known parts, and retraining.
* **Good parts alone are not enough here.** The comparison with good parts, which does fairly well on VisA below, fails on these rough, curved surfaces with either feature network: an area under the curve of 0.61 and 0.63 for the same weeks, and below 0.5, no better than guessing, a month later. This kind of part needs marked defects.

How the test was kept honest: the published split has pictures of 327 parts on both sides, so it was replaced by one that keeps every part on one side. The published boxes lack their lower edge, so "the right place" means inside the columns of a box and below its upper edge, which is generous. One of the 9,239 pictures arrived damaged and is left out. Nearly every part in this dataset has some defect, so the share of good *parts* that would be stopped cannot be measured. Every score is in `eval/results/castings.csv.gz`; `python -m eval.castings` counts them again, and so does CI. The trained finders are not in the repository, `training/castings.py` makes them.

### Other real objects, learning from good ones only

The comparison with good parts, which needs no defects to learn from, was also tried on [VisA](https://github.com/amazon-science/spot-diff) (Zou et al., 2022, CC BY 4.0), photographs of twelve kinds of object, learning from normal pictures only. The method was adapted on two kinds of circuit board, committed (`ac76ba0`), and run once on the other ten.

**On the ten it had not seen, it noticed 643 of 1,000 defective objects (61 to 67%) and flagged 9 of 762 normal ones (0.6 to 2.2%; it aims for 2%).** False alarms stay where they should. Defects do not all show: from 95 of 100 on chewing gum to 26 of 100 on small loose macaroni. So this check alone is not enough for a line. It is a net under the trained defect network, and whether it holds has to be measured on your parts.

| Object | Good pictures | AUROC | Defective noticed | Normal flagged |
|---|---|---|---|---|
| candle | 900 | 0.947 | 63 of 100 | 0 of 100 |
| capsules | 542 | 0.897 | 41 of 100 | 1 of 60 |
| cashew | 450 | 0.908 | 61 of 100 | 0 of 50 |
| chewinggum | 453 | 0.985 | 95 of 100 | 0 of 50 |
| fryum | 450 | 0.953 | 67 of 100 | 0 of 50 |
| macaroni1 | 900 | 0.905 | 28 of 100 | 3 of 100 |
| macaroni2 | 900 | 0.780 | 26 of 100 | 1 of 100 |
| pcb3 | 905 | 0.975 | 80 of 100 | 3 of 101 |
| pcb4 | 904 | 0.996 | 90 of 100 | 1 of 101 |
| pipe_fryum | 450 | 0.998 | 92 of 100 | 0 of 50 |
| **The 10 it had not seen** | | 0.935 | 643 of 1000 (64.3%) | 9 of 762 (1.2%) |
| pcb1 | 904 | 0.972 | 87 of 100 | 6 of 100 |
| pcb2 | 901 | 0.946 | 77 of 100 | 4 of 100 |
| The two it was adapted on | | 0.959 | 164 of 200 (82.0%) | 10 of 200 (5.0%) |

**How many good pictures does it take?** For each of the ten kinds, so many good pictures were drawn at random, five times over.

| Good pictures | AUROC | Defective noticed | Middle half of the runs | Normal flagged | Promised at most |
|---|---|---|---|---|---|
| 1 | 0.796 | no limit can be set | | | |
| 5 | 0.869 | 65% | 41% to 92% | 13.3% | 16.7% |
| 10 | 0.890 | 59% | 36% to 80% | 5.6% | 9.1% |
| 20 | 0.902 | 55% | 32% to 77% | 4.0% | 4.8% |
| 50 | 0.918 | 48% | 18% to 69% | 0.7% | 2.0% |
| 100 | 0.927 | 57% | 34% to 81% | 1.6% | 2.0% |

Telling good from bad improves slowly after 10 to 20 pictures. The limit is the weak point: with so few pictures it depends on which ones were drawn, and below about 50 a false-alarm rate of 2% cannot be promised at all. "Promised at most" is what the method guarantees when new pictures resemble the old ones; the measured rates kept it on average.

**A stronger feature network helps on these.** With 200 good pictures each, DINOv2-S instead of ResNet-18 noticed 883 instead of 742 of the 1,200 defective objects, at 2.4% instead of 2.2% false alarms (`eval/results/visa-features.json`). That is a development result: the network's layer and score were chosen on these same pictures. The station still uses ResNet-18: on 8 threads it reads a picture in 0.03 seconds, DINOv2-S in 0.35.

An earlier version was reported here on pcb1 alone: 90 of 100 noticed, 8 flagged (`eval/results/visa-pcb1.json`). That was a kind it does well on, and said too little. Since then the limit is found without setting pictures aside, and pcb1 counts as a kind the method was adapted on. Raw results are in `eval/results/visa/`; `python -m eval.visa` prints these tables.

### Time

One part after the other, 300 parts, AMD Ryzen 9 7950X 16-Core Processor:

| Threads | Median | 95% within |
|---|---|---|
| 1 | 126 ms | 138 ms |
| 4 | 90 ms | 101 ms |
| 8 | 91 ms | 106 ms |

The computer was in everyday use at the time; a second run gave medians within 2% of these. Training v1 took about 15 minutes on the same processor, a retraining from reviews about four. No graphics card was used, and no other hardware was tried.

## What leaves this machine

Nothing. The station makes no outgoing connection, and the pages load nothing from elsewhere. Pictures, records and trained models stay in the data folder (`var/`).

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

## Known limits

* One part, one camera position, one kind of light, all of them drawn.
* On real castings, a third of the defective pictures was missed at 5% false alarms, and half of them a month later. Those finders are an experiment beside the station, not part of it.
* On other real objects, the comparison with good parts missed about a third of the defects, and most of them on some kinds of object.
* Shallow dents get through (8 of 150). Asking for one step more care would have passed 1 of the 600 unknown defects instead of 10, and sent 12% of good parts to a person instead of 4%.
* Nothing protects against pictures made to fool it.
* Pictures and records are kept forever. There is no clean-up, and no limit on how much a machine with a key can send.
* A stranger who knows a name can lock it out for up to 15 minutes at a time by guessing passwords.
* No real camera, PLC or factory system was connected.
* Written for one station and one SQLite file, not for a plant.

## Adapting it to your parts

What changes, from least to most work:

1. **Acceptance limits.** `config/part.json` holds the longest scratch, the largest stain, the deepest chip and the hole tolerance. Changing them needs no new model as long as the defects stay the same kind. Measure again afterwards: the test parts were drawn around the present limits.
2. **Another flat plate with holes.** Size, corner radius and hole positions are in the same file. The models have to be trained again.
3. **Your own photographs.** This is the real work, and it is not done here. The training code takes its pictures from the drawing program, which knows the outline of every defect. For a real line that has to be replaced by a loader for photographs of good parts, and of defects with their outlines marked. Good parts under the final light and camera come first, because the comparison with good parts needs no defects: at least 50, better a few hundred ([why](#other-real-objects-learning-from-good-ones-only)). Rough or curved surfaces need marked defects from the start ([why](#real-defects-on-real-castings)).
4. **Another shape.** Finding and straightening the part assumes a rectangular plate, lighter than the belt. Other shapes need their own `inspection/locate.py`.
5. **Your line.** A camera or controller sends each picture to one HTTP address and gets the verdict back ([docs/api.md](docs/api.md)). Moving the part off the belt is up to the controller.

Before any part is judged for real, run it next to the present inspection for a while and compare.

## Project layout

```
inspection/   what runs at the station: locate, measure, find, decide, keep, serve. pages/ is the built interface
config/       the part, the limits, training settings, shifts, the simulated camera
models/v1/    the model that comes with it, its thresholds and what it measured on the validation parts
synth/        draws the parts, and builds the fixed splits
training/     trains, exports and calibrates a model, or retrains one from reviews
eval/         the sealed test, robustness, timing, real castings and other real photographs. results/ has the raw numbers
data/         sample pictures, and the list and hash of every part in every split
web/          source of the interface (Svelte)
tests/        automated tests
tools/        license check, samples, the demo recording
docs/         HTTP interface, demo video
```

## License

MIT, see `LICENSE`. The feature extractor inside `models/*/features.onnx` is derived from timm's `resnet18.a1_in1k` weights (Apache-2.0, trained on ImageNet); see `THIRD_PARTY.md`.
