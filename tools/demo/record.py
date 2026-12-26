"""Record the demo: drive the real station in Chrome and save every frame the browser paints, with timings.

    python tools/demo/record.py runs/film/take1

Needs Playwright, Chrome, curl and jq. See docs/demo_video_script.md for what has to be running.
"""

import asyncio
import base64
import contextlib
import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

URL = os.environ.get("DEMO_URL", "http://127.0.0.1:8280")
TESTS = os.environ["DEMO_TESTS"]
KEY = os.environ["INSPECT_API_KEYS"].split(",")[0].split(":", 1)[1]
OUT = Path(sys.argv[1])
(OUT / "frames").mkdir(parents=True, exist_ok=True)
frames, marks, notes = [], [], []

STYLE = """
#film-caption{position:fixed;top:0;left:0;right:0;height:64px;display:flex;align-items:center;justify-content:center;background:#17211f;
  color:#c9d2ce;font:400 24px/1.25 "Barlow Semi Condensed",sans-serif;z-index:100000;padding:0 32px;text-align:center}
#film-caption span{transition:opacity .2s}
#film-caption b{color:#fff;font-weight:600}
body{padding-top:64px}
main{min-height:calc(100vh - 64px) !important}
.frame{min-height:calc(100vh - 64px) !important}
nav{top:64px !important;height:calc(100vh - 64px) !important}
.page{--rest:416px !important}
.page:has(.alarm){--rest:542px !important}
#film-hand{position:fixed;left:0;top:0;width:26px;height:26px;margin:-3px 0 0 -3px;z-index:100002;pointer-events:none;transition:transform .12s}
#film-hand.down{transform:scale(.8)}
#film-shell{position:fixed;right:0;top:64px;bottom:0;width:700px;background:#101614;color:#dfe7e3;z-index:99999;padding:30px 32px;
  font:400 18px/1.55 "DejaVu Sans Mono",monospace;white-space:pre-wrap;overflow-wrap:anywhere}
#film-shell i{font-style:normal;color:#8fb8a5}
#film-card{position:fixed;inset:0;background:#f2f5f3;z-index:100001;display:flex;flex-direction:column;justify-content:center;padding:0 150px;
  opacity:0;transition:opacity .5s;font-family:"Barlow Semi Condensed",sans-serif;color:#17211f}
#film-card h1{font-size:62px;margin:0 0 4px}
#film-card p{font-size:25px;margin:0}
#film-card p.lead{color:#5c6966;margin-bottom:28px}
#film-card table{width:auto;margin:0 0 30px;font-size:25px}
#film-card td{padding:11px 34px 11px 0}
#film-card td:first-child{font-weight:600;font-size:31px;text-align:right;white-space:nowrap}
#film-card p.link{font-weight:600;font-size:28px;margin-bottom:12px}
#film-card p.small{font-size:19px;color:#5c6966;max-width:1050px}
"""

PROPS = """() => {
  const add = (id, inner) => { const e = document.createElement('div'); e.id = id; e.innerHTML = inner; document.body.appendChild(e); };
  add('film-caption', '<span></span>');
  add('film-hand', '<svg viewBox="0 0 26 26"><path d="M3 3v18l5-4.6 3.2 7 3.4-1.6-3.2-6.8h6.8z" fill="#fff" stroke="#111" stroke-width="1.6"/></svg>');
  const hand = document.getElementById('film-hand');
  addEventListener('mousemove', e => { hand.style.left = e.clientX + 'px'; hand.style.top = e.clientY + 'px'; }, true);
  addEventListener('mousedown', () => hand.classList.add('down'), true);
  addEventListener('mouseup', () => hand.classList.remove('down'), true);
}"""


async def main():
    async with async_playwright() as p:
        # The window is higher than the picture by what headless Chrome keeps for itself; build.py crops to 1920 x 1080.
        browser = await p.chromium.launch(
            channel="chrome",
            args=[
                "--hide-scrollbars",
                "--force-color-profile=srgb",
                "--force-device-scale-factor=1.3333333",
                "--window-size=1440,897",
            ],
        )
        context = await browser.new_context(no_viewport=True, color_scheme="light")
        page = await context.new_page()
        problems = []
        page.on("pageerror", lambda e: problems.append(str(e)))
        await page.goto(URL, wait_until="networkidle")
        await page.add_style_tag(content=STYLE)
        await page.evaluate(PROPS)
        print("window", await page.evaluate("[innerWidth, innerHeight, devicePixelRatio]"), flush=True)

        cdp = await context.new_cdp_session(page)

        async def on_frame(event):
            name = f"{len(frames):06d}.jpg"
            (OUT / "frames" / name).write_bytes(base64.b64decode(event["data"]))
            frames.append({"file": name, "t": time.time()})
            with contextlib.suppress(Exception):
                await cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})

        cdp.on("Page.screencastFrame", lambda e: asyncio.ensure_future(on_frame(e)))
        at = [720.0, 640.0]

        async def pause(seconds):
            await page.wait_for_timeout(int(seconds * 1000))

        async def caption(text):
            notes.append({"t": time.time(), "caption": text})
            await page.evaluate(
                """(t) => { const c = document.querySelector('#film-caption span'); c.style.opacity = 0;
                setTimeout(() => { c.innerHTML = t; c.style.opacity = 1; }, 200); }""",
                text,
            )

        async def move(x, y, steps=16):
            await page.mouse.move(x, y, steps=steps)
            at[:] = [x, y]

        async def point(what):
            """Move the hand onto something, the way a person would."""
            box = await page.locator(what).first.bounding_box()
            await move(box["x"] + min(box["width"] / 2, 90), box["y"] + box["height"] / 2)

        async def click(what):
            await point(what)
            await pause(0.15)
            await page.mouse.down()
            await pause(0.08)
            await page.mouse.up()

        async def get(path):
            return await page.evaluate("p => fetch(p).then(r => r.json())", path)

        async def go(name, wait):
            await click(f"nav a:has-text('{name}')")
            await page.wait_for_selector(wait)

        async def sign_in(name):
            if await page.get_by_text("Sign out").count():
                await click("text=Sign out")
                await page.wait_for_selector(f"text={name}")
                await pause(0.5)
            await click(f"li button:has-text('{name}')")
            await page.wait_for_selector("nav")

        async def show(kind, words, text):
            """Ask for one part, let the belt bring it, stop the belt on it, and only then say what it shows."""
            await point("select")
            await page.select_option("select", kind)
            await point("button:has-text('Stop the belt')")
            for _ in range(200):
                part = (await get("/api/line"))["parts"][0]
                if words in part["headline"]:
                    break
                await pause(0.05)
            else:
                raise SystemExit(f"{kind}: no part with '{words}' came")
            await page.wait_for_selector(f"h2:has-text('Part {part['id']}')")
            await caption(text)
            await click("button:has-text('Stop the belt')")
            notes.append({"t": time.time(), "part": part["id"], "verdict": part["verdict"], "headline": part["headline"]})
            print(kind, part["id"], part["verdict"], part["headline"], flush=True)

        async def drag(what, zone, share):
            """Pull a limit until it stands at this share of the strip."""
            strip = await page.locator(".track").bounding_box()
            edge = await page.locator(zone).bounding_box()
            x = edge["x"] + (edge["width"] if what == "input.l" else 0)
            y = strip["y"] + strip["height"] * 0.8
            await move(x, y)
            await page.mouse.down()
            await move(strip["x"] + strip["width"] * share, y, steps=34)
            await page.mouse.up()

        # --- the film

        await move(860, 700)
        await caption("<b>Visual Inspection Station</b>: one photo of every part. Pass, reject, or ask a person.")
        await pause(0.5)
        await cdp.send(
            "Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": 2000, "maxHeight": 1300, "everyNthFrame": 1}
        )
        await pause(3.2)
        await sign_in("Ines Halvard")
        await caption("The operator starts the belt. Each photo gets a verdict in <b>about a tenth of a second</b>.")
        await pause(0.6)
        await click("button:has-text('Start the belt')")
        await pause(5.0)
        await show("missing_hole", "missing", "<b>Reject</b> says what is wrong, where, and why.")
        await pause(3.8)
        await caption("Good parts pass without anybody looking.")
        await click("button:has-text('Start the belt')")
        await show(
            "scratch_at_limit", "too close", "Too close to the limit to call? It <b>asks a person</b> instead of guessing."
        )
        await pause(4.0)
        await caption("The belt runs on.")
        await click("button:has-text('Start the belt')")
        await show(
            "dent", "Unknown anomaly", "A dent. <b>The model was never shown one.</b> It does not pass; it is flagged as unknown."
        )
        await pause(4.6)

        await caption("Now the light gets weaker.")
        await click("button:has-text('Start the belt')")
        await click("label:has-text('Dim the light')")
        await page.wait_for_selector(".alarm", timeout=60000)
        await caption("It <b>notices by itself</b>, turns stricter, and has a person look at 1 in 4 parts it would pass.")
        await pause(6.5)
        await click("label:has-text('Dim the light')")
        await click("button:has-text('Stop the belt')")
        await pause(0.6)

        await sign_in("Mara Quint")
        await caption("The reviewer sees what the station saw, and decides.")
        await go("Reviews", ".bench")
        await pause(2.6)
        await click("button.bad")
        await page.wait_for_selector(".done")
        await caption("Every decision is <b>recorded under her name</b>, and the station can learn from it.")
        await pause(2.6)
        await click("button.bad")
        await pause(2.0)

        await sign_in("Theo Brandvik")
        await caption("How strict should it be? See the cost first, on <b>5,600 drawn test parts it had never seen</b>.")
        await go("Pass and reject", ".track")
        await pause(3.2)
        await caption("Looser: less work for people, but <b>more unknown defects get through</b>.")
        await drag("input.l", ".zone.p", 0.42)
        await pause(3.2)
        await caption("Stricter: more parts for people to look at, <b>fewer surprises shipped</b>.")
        await drag("input.l", ".zone.p", 0.225)
        await pause(2.6)
        notes.append({"t": time.time(), "limits": await page.inner_text(".numbers")})
        await click("button:has-text('Use these limits')")
        await page.wait_for_selector("text=In use from the next part on")
        await pause(1.6)

        await caption("Retrain from the reviews. The new model must <b>prove it is not worse</b> before it may be used.")
        await go("Models", "button:has-text('Train a new version')")
        await pause(1.4)
        await click("button:has-text('Train a new version')")
        began = time.time()
        await pause(3.0)
        while any(j["state"] == "running" for j in (await get("/api/models"))["jobs"]):
            await pause(1.0)
        await page.wait_for_selector("button:has-text('Compare')")
        marks.append({"from": began + 1.5, "to": time.time() - 0.3, "what": "training"})
        await pause(0.8)
        await click("button:has-text('Compare')")
        await page.wait_for_selector(".outcome")
        c = await get("/api/models/v2/comparison")
        notes.append({"t": time.time(), "allowed": c["allowed"], "reasons": c["reasons"]})
        print("v2 allowed:", c["allowed"], c["reasons"], "trained in", round(time.time() - began), "s", flush=True)
        if c["allowed"]:
            await caption("Same 1,020 parts, old against new: <b>not worse, so it may be used</b>.")
        else:
            one = len(c["reasons"]) == 1 and "misses more defects: 1 instead of 0" in c["reasons"][0]
            why = "One missed defect more is enough" if one else "Worse than the old one"
            await caption(f"{why}: <b>the new model is refused</b>. The old one stays in use.")
        await pause(6.0)

        await caption("The shift in numbers: yield, defects, work for people. <b>One click exports it.</b>")
        await go("Shift report", "h1:has-text('Shift report')")
        await pause(4.0)
        await caption("Who changed what, and when. Entries can only be added, and <b>an edited one shows</b>.")
        await go("Log", "h1:has-text('Log')")
        await pause(3.4)

        await caption("Your own camera or program needs <b>one request</b> per photo.")
        await go("Line", ".belt")
        shown = 'curl -s -H "X-API-Key: $KEY" \\\n  --data-binary @part.png \\\n  http://127.0.0.1:8280/api/inspections \\\n  | jq "{verdict, headline, milliseconds}"'
        await page.evaluate(
            "() => { const e = document.createElement('div'); e.id = 'film-shell'; e.innerHTML = '<i>$ </i><span></span>'; document.body.appendChild(e); }"
        )
        for n in range(4, len(shown) + 4, 4):
            await page.evaluate("t => document.querySelector('#film-shell span').textContent = t", shown[:n])
            await pause(0.03)
        await pause(0.5)
        # The command on the screen, run for real. part.png is one of the committed samples.
        done = await asyncio.create_subprocess_shell(
            shown.replace("@part.png", "@data/samples/hole_size-0.png"),
            env={**os.environ, "KEY": KEY},
            stdout=subprocess.PIPE,
        )
        answer = (await done.communicate())[0].decode()
        notes.append({"t": time.time(), "curl": answer})
        await page.evaluate(
            "t => document.querySelector('#film-shell').insertAdjacentHTML('beforeend', t)", "\n\n" + html.escape(answer)
        )
        await pause(5.0)

        test = json.loads(Path("eval/results/test-v1.json").read_text())["results"]
        rows = [
            ("missed_defects", "known defects missed"),
            ("false_rejects", "good parts rejected"),
            ("good_to_review", "good parts sent to a person"),
            ("unknown_passed", "defects of kinds it was never shown, passed"),
        ]
        table = "".join(f"<tr><td>{test[k]['count']} of {test[k]['of']:,}</td><td>{text}</td></tr>" for k, text in rows)
        await page.evaluate(
            """(inner) => { const d = document.createElement('div'); d.id = 'film-card'; d.innerHTML = inner; document.body.appendChild(d);
            document.getElementById('film-hand').style.display = 'none'; requestAnimationFrame(() => d.style.opacity = 1); }""",
            f"""<h1>Visual Inspection Station</h1><p class="lead">Measured once, on 5,600 test parts locked away until the station was finished:</p>
            <table>{table}</table><p class="link">github.com/ethanzaidev-collab/visual-inspection-station</p>
            <p class="small">All parts are drawn by a program, so expect worse on a real line. Model v1: a small U-Net trained from scratch and a
            memory of good parts on ResNet-18 features. No GPU, no cloud. {TESTS} automated tests. Recorded live; the wait for training is
            shortened.</p>""",
        )
        await pause(7.0)
        await cdp.send("Page.stopScreencast")
        await page.wait_for_timeout(400)
        frames.append({"file": frames[-1]["file"], "t": time.time()})  # holds the last picture until the end
        (OUT / "frames.json").write_text(json.dumps({"frames": frames, "marks": marks, "notes": notes}, indent=1))
        await browser.close()
    print(len(frames), "frames,", round(frames[-1]["t"] - frames[0]["t"], 1), "s recorded; page errors:", problems)


asyncio.run(main())
