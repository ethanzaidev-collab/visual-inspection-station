<script lang="ts">
  import { onMount } from "svelte";
  import { call, clock, count, duration, get, kindName, message, moment, percent, type Me, type Measured, type Share } from "../lib/api";
  let { me }: { me: Me } = $props();
  type Model = {
    name: string; in_use: boolean; used_before: boolean; parent: string | null; trained_on: { parts: number; reviewed?: number };
    validation: Measured; unknown_stand_ins: Share; training_seconds: number;
  };
  type Job = { id: number; model: string; base: string; who: string; started_at: string; ended_at: string | null; state: string; message: string; reviewed: number };
  type All = { models: Model[]; jobs: Job[]; reviewed: number; needed: number; cannot_train: string | null; progress: Record<string, unknown>[] };
  type Comparison = {
    base: string; allowed: boolean; reasons: string[]; old: Measured; new: Measured; parts: number;
    changed: { id: string; kind: string; old: string; new: string }[];
  };
  let all = $state<All | null>(null), compared = $state<{ name: string; c: Comparison } | null>(null);
  let problem = $state(""), said = $state(""), busy = $state(false);
  const c = $derived(compared?.c);
  const running = $derived(all?.jobs.find((j) => j.state === "running"));
  const last = $derived(all?.jobs[0]);
  const ROWS = [
    ["missed_defects", "Defective parts passed"], ["unknown_passed", "Never-shown defects passed"],
    ["false_rejects", "Good parts rejected"], ["good_to_review", "Good parts sent to a person"],
  ] as const;
  const STEP: Record<string, string> = {
    "reviewed parts": "Read the reviewed parts", data: "Collected the training parts", segmenter: "Trained the defect finder",
    "good looks added": "Added looks people called good", bank: "Updated the good-part memory", calibration: "Calibrated and measured",
  };
  const steps = $derived((all?.progress ?? []).filter((p) => p.step).map((p) => STEP[String(p.step)] ?? String(p.step)));
  const epochs = $derived((all?.progress ?? []).filter((p) => p.epoch).length);

  async function look() {
    try {
      all = await get<All>("/api/models");
    } catch (e) {
      problem = message(e);
    }
  }
  async function act(f: () => Promise<void>) {
    busy = true;
    problem = said = "";
    try {
      await f();
    } catch (e) {
      problem = message(e);
    }
    await look();
    busy = false;
  }
  const train = () => act(async () => void (await call("POST", "/api/models")));
  const compare = (name: string) => act(async () => void (compared = { name, c: await get<Comparison>(`/api/models/${name}/comparison`) }));
  const use = (name: string) =>
    act(async () => {
      await call("POST", `/api/models/${name}/use`);
      compared = null;
      said = `${name} judges every part from now on. The change is in the log.`;
    });
  onMount(() => {
    look();
    const timer = setInterval(() => busy || look(), 2000);
    return () => clearInterval(timer);
  });
</script>

<div class="page">
  <h1>Models</h1>
  {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
  {#if said}<p class="pass" role="status">{said}</p>{/if}
  {#if all}
    <section class="sheet train">
      <div>
        <h2>Learn from the reviews</h2>
        {#if running}
          <p>
            Training {running.model} from {running.base} with {count(running.reviewed)} reviewed parts, started {clock(running.started_at)}.
            {steps.length ? `${steps[steps.length - 1]}.` : "Starting."}{epochs ? ` ${epochs} ${epochs === 1 ? "round" : "rounds"} of training done.` : ""}
          </p>
        {:else}
          <p>
            People have reviewed {count(all.reviewed)} parts. Training makes a new version from them. It is compared with the one in use on
            the same parts and can only replace it if it is not worse.
          </p>
          {#if last?.state === "failed"}<p class="problem">{last.model} was not finished. {last.message}</p>{/if}
          {#if all.cannot_train}<p class="steel">{all.cannot_train}</p>{/if}
        {/if}
      </div>
      {#if me.may.includes("train")}<button class="main" disabled={busy || !!all.cannot_train} onclick={train}>Train a new version</button>{/if}
    </section>

    {#if compared && c}
      <section class="sheet">
        <h2>{compared.name} against {c.base}, both on the same {count(c.parts)} parts</h2>
        <p class="outcome {c.allowed ? 'pass' : 'fail'}">{c.allowed ? `${compared.name} is not worse. It may be used.` : `${compared.name} may not be used.`}</p>
        {#each c.reasons as r}<p>{r}</p>{/each}
        <table>
          <thead><tr><th></th><th class="n">{c.base}, in use</th><th class="n">{compared.name}</th></tr></thead>
          <tbody>
            {#each ROWS as [k, text]}
              <tr>
                <td>{text}</td><td class="n">{c.old[k].count} of {count(c.old[k].of)}</td>
                <td class={['n', { pass: c.new[k].count < c.old[k].count }, { fail: c.new[k].count > c.old[k].count }]}>{c.new[k].count} of {count(c.new[k].of)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
        {#if c.changed.length}
          <details>
            <summary>{count(c.changed.length)} parts are judged differently</summary>
            <table>
              <tbody>{#each c.changed.slice(0, 100) as p}<tr><td>{p.id}</td><td>{kindName(p.kind)}</td><td>{p.old}</td><td>{p.new}</td></tr>{/each}</tbody>
            </table>
          </details>
        {/if}
        <div class="act">
          {#if me.may.includes("change settings") && c.allowed}<button class="main" disabled={busy} onclick={() => use(compared!.name)}>Use {compared.name}</button>{/if}
          <button onclick={() => (compared = null)}>Close</button>
        </div>
      </section>
    {/if}

    <section class="sheet">
      <h2>Versions</h2>
      <table>
        <thead>
          <tr><th>Version</th><th>Made from</th><th class="n">Missed</th><th class="n">False rejects</th><th class="n">Good to a person</th><th class="n">Training</th><th></th></tr>
        </thead>
        <tbody>
          {#each [...all.models].reverse() as m}
            <tr>
              <td><b>{m.name}</b>{#if m.in_use}<span class="use">in use</span>{/if}</td>
              <td>{count(m.trained_on.parts)} drawn parts{m.parent ? `, ${m.trained_on.reviewed} reviewed ones, on top of ${m.parent}` : ""}</td>
              <td class="n">{m.validation.missed_defects.count} of {count(m.validation.missed_defects.of)}</td>
              <td class="n">{m.validation.false_rejects.count} of {count(m.validation.false_rejects.of)}</td>
              <td class="n">{percent(m.validation.good_to_review.share)}</td>
              <td class="n">{duration(m.training_seconds)}</td>
              <td class="n">
                {#if !m.in_use}
                  <button disabled={busy} onclick={() => compare(m.name)}>Compare</button>
                  {#if m.used_before && me.may.includes("change settings")}<button disabled={busy} onclick={() => use(m.name)}>Bring back</button>{/if}
                {/if}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
      <p class="steel small">Measured on validation parts at the calibrated limits.</p>
    </section>

    {#if all.jobs.length}
      <section class="sheet">
        <h2>Training runs</h2>
        <table>
          <tbody>
            {#each all.jobs as j}
              <tr>
                <td>{moment(j.started_at)}</td><td>{j.who}</td><td>{j.model} from {j.base}, {count(j.reviewed)} reviewed parts</td>
                <td>{j.state === "running" ? "Running" : j.message}</td>
                <td class="n">{j.ended_at ? duration((+new Date(j.ended_at) - +new Date(j.started_at)) / 1000) : ""}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </section>
    {/if}
  {/if}
</div>

<style>
  .train { display: flex; gap: 20px 40px; align-items: center; justify-content: space-between; flex-wrap: wrap; }
  .train div { max-width: 78ch; flex: 1 1 380px; }
  .outcome { font-size: 23px; font-weight: 600; margin: 8px 0; }
  .use { margin-left: 10px; color: var(--pass); font-weight: 600; }
  .act { display: flex; gap: 10px; margin-top: 18px; }
  details { margin-top: 14px; }
  summary { cursor: pointer; }
  .small { margin-top: 12px; }
  table { margin-top: 8px; }
  .sheet { overflow-x: auto; }
</style>
