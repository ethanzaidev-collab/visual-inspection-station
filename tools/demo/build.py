"""Turn a take into docs/demo.mp4: real timing everywhere, except that waits marked in the take are cut to a moment.

python tools/demo/build.py runs/film/take1 docs/demo.mp4
"""

import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

KEEP = 1.5  # seconds left of each wait
take, out = Path(sys.argv[1]), Path(sys.argv[2])
d = json.loads((take / "frames.json").read_text())
F, M = d["frames"], d["marks"]


def on_film(a: float, b: float) -> float:
    """Length of the stretch a..b on the film."""
    length = b - a
    for m in M:
        wait = m["to"] - m["from"]
        overlap = max(0.0, min(b, m["to"]) - max(a, m["from"]))
        if overlap and wait > KEEP:
            length -= overlap * (1 - KEEP / wait)
    return length


lines, total = ["ffconcat version 1.0"], 0.0
for this, following in zip(F, F[1:], strict=False):
    span = on_film(this["t"], following["t"])
    if span <= 0:
        continue
    lines += [f"file '{(take / 'frames' / this['file']).resolve()}'", f"duration {span:.4f}"]
    total += span
lines.append(f"file '{(take / 'frames' / F[-1]['file']).resolve()}'")
(take / "list.txt").write_text("\n".join(lines) + "\n")
print(f"recorded {F[-1]['t'] - F[0]['t']:.1f}s -> film {total:.1f}s; waits: {[round(m['to'] - m['from'], 1) for m in M]}")
for n in d["notes"]:
    if "caption" in n:
        at = max(0.0, on_film(F[0]["t"], n["t"]))
        print(f"{int(at // 60)}:{int(at % 60):02d}  {n['caption']}")
if "--times" not in sys.argv:
    out.parent.mkdir(parents=True, exist_ok=True)
    colours = "scale=1920:1080:in_color_matrix=bt601:out_color_matrix=bt709:in_range=pc:out_range=tv,format=yuv420p"
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0"]
    command += ["-i", str(take / "list.txt"), "-t", f"{total:.3f}", "-vf", f"fps=30,crop=1920:1080:0:0,{colours}"]
    command += ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    command += [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        "-an",
        "-map_metadata",
        "-1",
        str(out),
    ]
    subprocess.run(command, check=True)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")
