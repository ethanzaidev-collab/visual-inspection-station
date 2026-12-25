<script lang="ts">
  import { onMount } from "svelte";
  import { count, duration, get, kindName, message, moment, percent, type Verdict } from "../lib/api";
  type Data = {
    day: string; shift: string; from: string; to: string; shifts: string[]; inspected: number; station: Record<Verdict, number>;
    good: number; defective: number; waiting: number; yield: number | null; defects: Record<string, number>; reviewed: number;
    reviewed_by: Record<string, number>; review_wait_seconds: number | null; released_by_a_person: number; overruled: number;
    tightened: number; drift: { from: string; to: string | null; causes: string[] }[]; models: string[];
    milliseconds: { median: number; p95: number } | null;
  };
  let r = $state<Data | null>(null), day = $state(""), shift = $state(""), problem = $state("");
  const query = $derived(`?day=${day}&shift=${shift}`);
  const most = $derived(r ? Math.max(1, ...Object.values(r.defects)) : 1);
  async function look(q = "") {
    problem = "";
    try {
      r = await get<Data>(`/api/report${q}`);
      day = r.day;
      shift = r.shift;
    } catch (e) {
      problem = message(e);
    }
  }
  onMount(() => look());
</script>

<div class="page">
  <header>
    <h1>Shift report</h1>
    {#if r}
      <div class="pick">
        <label>Day <input type="date" bind:value={day} onchange={() => day && look(query)} /></label>
        <label>Shift <select bind:value={shift} onchange={() => look(query)}>{#each r.shifts as s}<option>{s}</option>{/each}</select></label>
        <a class="button" href="/api/report.csv{query}" download>Download every part as CSV</a>
      </div>
    {/if}
  </header>
  {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
  {#if r && r.inspected === 0}
    <section class="sheet empty"><h2>No parts in this shift</h2><p>It runs from {moment(r.from)} to {moment(r.to)}. Pick another day or shift above.</p></section>
  {:else if r}
    <section class="sheet flow">
      <p class="lead">
        <b>{count(r.inspected)}</b> parts inspected, <b class="pass">{count(r.good)}</b> good, <b class="fail">{count(r.defective)}</b> defective{r.waiting ? "," : "."}
        {#if r.waiting}<b class="review">{count(r.waiting)}</b> still waiting for a person.{/if}
        {#if r.yield !== null}Yield <b>{percent(r.yield)}</b>.{/if}
      </p>
      <div class="split" aria-hidden="true">
        <i style="flex:{r.good};background:var(--pass)"></i><i style="flex:{r.waiting};background:var(--hold)"></i><i style="flex:{r.defective};background:var(--fail)"></i>
      </div>
    </section>
    <div class="two">
      <section class="sheet">
        <h2>Defects</h2>
        {#if Object.keys(r.defects).length}
          <ul class="bars">
            {#each Object.entries(r.defects) as [k, n]}
              <li><span>{kindName(k)}</span><i style="width:{(n / most) * 100}%"></i><b>{count(n)}</b></li>
            {/each}
          </ul>
        {:else}<p>None found.</p>{/if}
      </section>
      <section class="sheet">
        <h2>Work for people</h2>
        <dl>
          <dt>Sent to a person</dt><dd>{count(r.station.review)}</dd>
          <dt>Reviewed</dt><dd>{count(r.reviewed)}{#each Object.entries(r.reviewed_by) as [n, c]}<span class="steel">{n} {count(c)}</span>{/each}</dd>
          <dt>Released as good after review</dt><dd>{count(r.released_by_a_person)}</dd>
          <dt>Station overruled by a person</dt><dd>{count(r.overruled)}</dd>
          <dt>Usual wait for a review</dt><dd>{r.review_wait_seconds === null ? "none yet" : duration(r.review_wait_seconds)}</dd>
        </dl>
      </section>
      <section class="sheet">
        <h2>The station</h2>
        <dl>
          <dt>Decided alone</dt><dd>{count(r.station.pass + r.station.fail)}</dd>
          <dt>Time per part</dt><dd>{r.milliseconds ? `${Math.round(r.milliseconds.median)} ms, 95% within ${Math.round(r.milliseconds.p95)} ms` : ""}</dd>
          <dt>Model</dt><dd>{r.models.join(", ")}</dd>
          <dt>Judged with extra care</dt><dd>{count(r.tightened)}</dd>
        </dl>
      </section>
      <section class="sheet">
        <h2>Changed pictures</h2>
        {#each r.drift as d}
          <p>{moment(d.from)} {d.to ? `to ${moment(d.to)}` : "and still going on"}: {d.causes.join(", ")}</p>
        {:else}<p>The pictures looked normal all shift.</p>{/each}
      </section>
    </div>
  {/if}
</div>

<style>
  header { display: flex; flex-wrap: wrap; gap: 14px 28px; align-items: center; justify-content: space-between; }
  .pick { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; }
  .pick label { display: flex; gap: 8px; align-items: center; }
  .button { border: 1.5px solid var(--act); color: var(--act); padding: 7px 15px; font-weight: 500; text-decoration: none; border-radius: 3px; }
  .button:hover { background: #24474f16; }
  .lead { font-size: 25px; line-height: 1.35; }
  .lead b { font-weight: 700; }
  .split { display: flex; height: 26px; gap: 3px; margin-top: 16px; }
  .two { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }
  .two h2 { margin-bottom: 12px; }
  .bars { display: grid; gap: 9px; }
  .bars li { display: grid; grid-template-columns: 150px 1fr 40px; gap: 12px; align-items: center; }
  .bars i { background: var(--fail); height: 20px; display: block; min-width: 3px; }
  .bars b { text-align: right; }
  dl { display: grid; grid-template-columns: auto 1fr; gap: 9px 22px; }
  dt { color: var(--steel); }
  dd { font-weight: 600; text-align: right; }
  dd span { display: block; font-weight: 400; font-size: 15px; }
  .empty { text-align: center; padding: 80px 20px; display: grid; gap: 6px; }
  @media (max-width: 1000px) { .two { grid-template-columns: 1fr; } .bars li { grid-template-columns: 110px 1fr 36px; } }
</style>
