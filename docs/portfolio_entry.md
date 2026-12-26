# Portfolio entry

The fields are kept within the limits of a typical portfolio form: a title of up to 70 characters, a role of up to 100, a description of up to 600, and up to five skills. The numbers come from the README; keep them, and the test count, in step with it.

## Title

Visual Inspection Station: Finds Defects, Asks When Unsure

(58 characters)

## Your role

Computer Vision Developer (personal demo project, built end to end)

(67 characters)

## Description

Checks a photo of every part on the line: pass, reject, or ask a person. Defects are marked and measured; code, not a model, applies your limits. Most defects of types it never saw are flagged for a person. If light or camera drifts, it raises an alarm and gets stricter. Reviews retrain it, and a worse model is refused. Sealed test on 5,600 synthetic parts: 0 of 2,000 known defects missed, 0 of 3,000 good parts rejected, 4.1% sent to a person, 10 of 600 unseen defects passed. Runs on a normal PC, no GPU or cloud. 328 automated tests. Personal demo, synthetic data.

(570 characters, plain text)

## Skills to tag

Computer Vision, Python, PyTorch, Image Processing, Machine Learning

Pick the closest names the form offers.

## Content, in this order

1. Cover image: `docs/images/line-unknown-defect.jpg` (a defect the model was never shown, marked and sent to a person).
2. Demo video: `docs/demo.mp4` (1 min 46 s, 5 MB, captions on screen, no sound). If the form does not take the file, put it on YouTube and add the link.
3. `docs/images/line-light-dimmed.jpg`
4. `docs/images/limits.jpg`
5. `docs/images/model-refused.jpg`
6. Link: https://github.com/ethanzaidev-collab/visual-inspection-station

The images are 1920 pixels wide; check in the preview what the cover's crop leaves out.

## Longer description

Too long for the portfolio form. For a proposal, a cover letter or a profile that allows more.

**Problem.** A factory that wants a camera to replace tired eyes fears four things: defects that slip through, good parts thrown away, a system that gets worse unnoticed when a lamp ages or a camera is knocked, and a new kind of defect that is waved through because nobody trained for it. An accuracy figure answers none of them.

**Solution.** I built an inspection station for a stamped plate with five holes. A small network trained from scratch marks scratches, chips and stains; holes are measured in millimetres; and a comparison with good parts catches what looks like neither. Code applies the acceptance limits and gives one of three verdicts. Whatever is uncertain, too close to a limit, or unlike any good part goes to a person, whose decision is recorded under their name. Control charts watch every picture: when the light or the camera changes, the station raises an alarm, turns stricter and has a person spot-check parts it would pass. A supervisor moves the limits while seeing what each position costs. Reviews can retrain the model, and the new one is refused if it misses one defect more than the old. Roles, a tamper-evident log, shift reports and one HTTP call for a camera are included.

**Result.** On 5,600 drawn test parts, locked away until the pipeline was finished and used once: 0 of 2,000 known defects missed (95% interval up to 0.19%), 0 of 3,000 good parts rejected (up to 0.13%), 4.1% of good parts sent to a person, and 10 of 600 defects of kinds it was never shown passed, 8 of them shallow dents. About a tenth of a second per part on a desktop processor. Real parts are harder, and I measured by how much: on photographs of real aluminium castings (a public dataset, whole parts held out), finders trained on marked defects caught 86% of the defective parts and 67% of the defective pictures at 5% false alarms, and 73% and 50% on parts made a month later. Learning from good parts alone, the usual shortcut, hardly worked on those castings.

**Stack.** Python, PyTorch, ONNX Runtime, NumPy, SciPy, FastAPI, SQLite, Svelte, TypeScript.

This is a personal demo project. The parts are drawn by a program, the company and the people are invented, and a real line would do worse than these numbers until the system is trained and measured on its own pictures.
