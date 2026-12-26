<script lang="ts">
  import { onMount } from "svelte";
  import { call, clock, count, get, kindName, message, percent, type Camera, type Line, type Me, type Part } from "../lib/api";
  import Picture from "../lib/Picture.svelte";
  import Stamp from "../lib/Stamp.svelte";
  let { me }: { me: Me } = $props();
  const KEEP = 12;
  let line = $state<Line | null>(null);
  let parts = $state<Part[]>([]);
  let held = $state<number | null>(null);
  let problem = $state("");
  let wish = $state("");
  const part = $derived(parts.find((p) => p.id === held) ?? parts[0]);
  const runs = $derived(me.may.includes("run the line"));

  async function look() {
    try {
      const now = await get<Line>(`/api/line?after=${parts[0]?.id ?? 0}&limit=${KEEP}`);
      line = now;
      parts = [...now.parts, ...parts].slice(0, KEEP);
      if (held !== null && !parts.some((p) => p.id === held)) held = null;
      problem = "";
    } catch (e) {
      problem = message(e);
    }
  }
  async function camera(change: Partial<Camera>) {
    try {
      const c = await call<Camera>("POST", "/api/camera", change);
      if (line) line.camera = c;
    } catch (e) {
      problem = message(e);
    }
  }
  async function next() {
    try {
      await call("POST", "/api/camera/next", { kind: wish });
      wish = "";
    } catch (e) {
      problem = message(e);
    }
  }
  onMount(() => {
    let on = true, timer: ReturnType<typeof setTimeout>;
    const loop = async () => {
      await look();
      if (on) timer = setTimeout(loop, 500);
    };
    loop();
    return () => ((on = false), clearTimeout(timer));
  });
</script>

<div class="page">
  <header>
    <h1>Line</h1>
    {#if line?.camera && runs}
      <div class="camera">
        <button class={line.camera.running ? "" : "main"} onclick={() => camera({ running: !line!.camera!.running })}>
          {line.camera.running ? "Stop the belt" : "Start the belt"}
        </button>
        <label><input type="checkbox" checked={line.camera.dim} onchange={(e) => camera({ dim: e.currentTarget.checked })} /> Dim the light</label>
        <label><input type="checkbox" checked={line.camera.moved} onchange={(e) => camera({ moved: e.currentTarget.checked })} /> Knock the camera</label>
        <select bind:value={wish} onchange={next} disabled={!line.camera.running} aria-label="Put a chosen part on the belt">
          <option value="" disabled>Put a part on the belt</option>
          {#each line.camera.kinds as k}<option value={k}>{kindName(k)}</option>{/each}
        </select>
      </div>
    {/if}
  </header>
  {#if problem}<p class="problem" role="alert">{problem}</p>{/if}

  {#if line?.drift.active}
    <section class="alarm" role="status">
      {#if line.drift.causes.length}
        <h2>The pictures have changed</h2>
        <p>
          Not as it was when the model was calibrated: {line.drift.causes.join(", ")}. Check the light and the camera mount. Until this is over
          the station is stricter, and a person looks at 1 in 4 parts that would pass.
        </p>
      {:else}
        <h2>The pictures look normal again</h2>
        <p>
          Normal for {line.drift.calm_parts} of the 20 parts it takes to end this. Until then the station stays stricter, and a person looks at
          1 in 4 parts that would pass.
        </p>
      {/if}
    </section>
  {/if}

  {#if part}
    <section class="now">
      <Picture {part} />
      <div class="say">
        <div class="head">
          <Stamp {part} />
          <div>
            <h2>Part {count(part.id)}</h2>
            <p class="steel">{clock(part.received_at)}, judged in {Math.round(part.milliseconds.total ?? 0)} ms</p>
            {#if part.tightened}<p class="review">Judged with extra care</p>{/if}
          </div>
        </div>
        <p class="why">{part.headline}</p>
        {#if part.findings.length > 1 || (part.findings.length === 1 && part.verdict === "pass")}
          <ul>
            {#each part.findings.filter((f) => f.reason !== part.headline) as f}<li>{f.reason}</li>{/each}
          </ul>
        {/if}
        {#if part.review}<p>{part.review.by} decided: {part.review.good ? "good" : `defective, ${kindName(part.review.kind).toLowerCase()}`}.</p>{/if}
        {#if held !== null}<p><button onclick={() => (held = null)}>Back to the newest part</button></p>{/if}
      </div>
    </section>
    <ol class="belt" aria-label="Latest parts">
      {#each parts as p (p.id)}
        <li>
          <button class={{ on: p.id === part.id }} onclick={() => (held = p.id === parts[0]?.id ? null : p.id)} aria-label="Part {p.id}, {p.headline}">
            <img src="/api/inspections/{p.id}/picture" alt="" width="112" height="84" />
            <Stamp part={p} size="small" />
          </button>
        </li>
      {/each}
    </ol>
  {:else if line}
    <section class="sheet empty">
      <h2>No parts yet</h2>
      <p>{line.camera ? (runs ? "Start the belt to see parts come in." : "An operator has to start the belt.") : "Parts appear here once a camera sends pictures."}</p>
    </section>
  {/if}

  {#if line}
    <section class="shift sheet" aria-label="This shift">
      <h2>This {line.shift.shift} shift</h2>
      <dl>
        <div><dt>Inspected</dt><dd>{count(line.shift.inspected)}</dd></div>
        <div><dt>Passed</dt><dd class="pass">{count(line.shift.station.pass)}</dd></div>
        <div><dt>Rejected</dt><dd class="fail">{count(line.shift.station.fail)}</dd></div>
        <div><dt>Sent to a person</dt><dd class="review">{count(line.shift.station.review)}</dd></div>
        <div><dt>Still waiting</dt><dd>{count(line.shift.waiting)}</dd></div>
        <div><dt>Yield</dt><dd>{percent(line.shift.yield)}</dd></div>
        <div><dt>Time per part</dt><dd>{line.shift.milliseconds ? `${Math.round(line.shift.milliseconds.median)} ms` : "none yet"}</dd></div>
      </dl>
    </section>
  {/if}
</div>

<style>
  header { display: flex; flex-wrap: wrap; gap: 14px 28px; align-items: center; justify-content: space-between; }
  .camera { display: flex; flex-wrap: wrap; gap: 10px 20px; align-items: center; }
  .camera label { display: flex; gap: 7px; align-items: center; cursor: pointer; }
  .camera input { width: 19px; height: 19px; accent-color: var(--act); }
  .alarm { background: var(--hold); color: #fff; padding: 14px 22px 16px; }
  /* The picture gives way so that the belt and the shift's numbers stay on the screen without scrolling. */
  .page { --rest: 352px; }
  .page:has(.alarm) { --rest: 478px; }
  .now { display: grid; grid-template-columns: min(63.6%, max(420px, (100svh - var(--rest)) * 4 / 3)) minmax(0, 1fr); background: var(--sheet); }
  .say { padding: 26px 28px; display: grid; gap: 16px; align-content: start; }
  .head { display: flex; gap: 20px; align-items: center; }
  .why { font-size: 25px; line-height: 1.25; font-weight: 500; min-height: 63px; }
  .say ul { color: var(--steel); display: grid; gap: 4px; }
  .belt { display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 6px; background: var(--belt); padding: 9px; overflow: hidden; }
  @media (max-width: 760px) { .belt { grid-template-columns: repeat(6, minmax(0, 1fr)); } }
  .belt button { position: relative; display: block; width: 100%; padding: 0; border: 0; border-radius: 0; outline-offset: -3px; }
  .belt button.on { box-shadow: 0 0 0 3px #fff; }
  .belt img { display: block; width: 100%; height: auto; }
  .belt :global(.stamp) { position: absolute; right: 4px; bottom: 4px; }
  .empty { text-align: center; padding: 90px 20px; display: grid; gap: 6px; }
  .shift { display: flex; flex-wrap: wrap; gap: 8px 40px; align-items: center; padding-block: 16px; }
  dl { display: flex; flex-wrap: wrap; gap: 8px 38px; flex: 1; }
  dt { color: var(--steel); font-size: 15px; }
  dd { font-size: 24px; font-weight: 600; line-height: 1.15; }
  @media (max-width: 1000px) { .now { grid-template-columns: minmax(0, 1fr); } }
</style>
