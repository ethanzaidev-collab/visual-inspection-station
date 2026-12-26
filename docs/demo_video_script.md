# Demo video

The recorded video is `docs/demo.mp4` (1 min 46 s, 1920x1080, no sound, captions on screen). A script drove the real station in Chrome and saved what the browser painted. The only edit: the wait for training, a little over two minutes, is cut to a second and a half. The end card says so.

## What it shows

| Time | On screen | Caption |
|---|---|---|
| 0:00 | Three invented people to sign in as | One photo of every part. Pass, reject, or ask a person. |
| 0:03 | The operator starts the belt | Each photo gets a verdict in about a tenth of a second. |
| 0:11 | A missing hole, rejected and marked | Reject says what is wrong, where, and why. |
| 0:19 | A scratch of 6.1 mm where 6 mm is allowed | Too close to the limit to call? It asks a person instead of guessing. |
| 0:26 | A dent, marked as an unknown anomaly | The model was never shown one. It does not pass; it is flagged as unknown. |
| 0:31 | The light is dimmed, the alarm comes up | It notices by itself, turns stricter, and has a person look at 1 in 4 parts it would pass. |
| 0:44 | The reviewer scraps two parts | Every decision is recorded under her name, and the station can learn from it. |
| 0:55 | The supervisor moves a limit both ways, then saves it | The cost first, on 5,600 drawn test parts. Looser: more unknown defects get through. Stricter: more parts for people. |
| 1:08 | Training from 14 reviews, then old against new | The new model missed one validation defect more, so it is refused. |
| 1:22 | Shift report, then the log | Yield, defects, work for people. Who changed what, and when. |
| 1:31 | One `curl` command and its answer | One request per photo. |
| 1:38 | End card | The four counts of the sealed test, the repository, how it was recorded |

## What was arranged

* Before the recording, `tools/demo/prepare.py` sent 160 parts through the HTTP interface and answered the 12 that came up for review, so that the shift is not empty and there are enough reviews to train from. The reviewer's answers there are what the program had drawn.
* The missing hole, the scratch at the limit and the dent were asked for with "Put a part on the belt". The other parts came as they came. The dent is one the station notices: on the sealed test it passed 8 of 150 dents, mostly shallow ones.
* Whether the new model would be refused was not arranged. In a rehearsal the same training gave a model that passed the gate, although the page showed that it missed one validation scratch more. The gate was made stricter before this recording, and now refuses it.
* The dark panel at the end is drawn by the recording script. The command in it was really run at that moment, on `data/samples/hole_size-0.png`, and the text under it is its output.

The numbers on screen were counted again from the station's database (parts, yield, defects by kind, reviews) and by judging the stored test measurements again at the three positions of the limit.

## If you record it again

```bash
export INSPECT_API_KEYS="line-1:$(python -c 'import secrets; print(secrets.token_hex(16))')"
export INSPECT_DATA=runs/film/data DEMO_TESTS=316     # an empty folder, and the number of tests for the end card
python -m inspection.api --demo &
python -m tools.demo.prepare
python tools/demo/record.py runs/film/take            # needs playwright, Chrome, curl and jq
python tools/demo/sheet.py runs/film/take             # one still per caption, look at it first
python tools/demo/build.py runs/film/take docs/demo.mp4   # needs imageio-ffmpeg
```

Training needs the packages in `requirements-train.txt`. Keep the caption about the new model true: the script chooses it by what the gate said.
