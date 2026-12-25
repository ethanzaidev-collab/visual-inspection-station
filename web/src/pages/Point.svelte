<script lang="ts">
  import { onMount } from "svelte";
  import { call, count, get, kindName, message, moment, percent, range, type Me, type Measured } from "../lib/api";
  let { me }: { me: Me } = $props();
  type Setting = {
    care: number; certainty: number; ranges: { care: [number, number]; certainty: [number, number] }; model: string; tightened: boolean;
    measured: Measured; history: { id: number; at: string; who: string; care: number; certainty: number }[];
  };
  let set = $state<Setting | null>(null);
  let care = $state(0), certainty = $state(1), shown = $state<Measured | null>(null), problem = $state(""), said = $state("");
  let asked = 0;
  const may = $derived(me.may.includes("change settings"));
  const moved = $derived(set !== null && (care !== set.care || certainty !== set.certainty));
  const at = (v: number, [lo, hi]: [number, number]) => (v - lo) / (hi - lo);
  // The green zone shrinks as more care is asked for, the red one as more certainty is.
  const left = $derived(set ? 44 - 34 * at(care, set.ranges.care) : 30);
  const right = $derived(set ? 56 + 34 * at(certainty, set.ranges.certainty) : 70);

  async function load() {
    try {
      set = await get<Setting>("/api/operating-point");
      care = set.care;
      certainty = set.certainty;
      shown = set.measured;
    } catch (e) {
      problem = message(e);
    }
  }
  async function preview() {
    said = "";
    const mine = ++asked;
    try {
      const m = await get<Measured>(`/api/operating-point/preview?care=${care}&certainty=${certainty}`);
      if (mine === asked) shown = m;
    } catch (e) {
      problem = message(e);
    }
  }
  async function save() {
    problem = "";
    try {
      await call("PUT", "/api/operating-point", { care, certainty });
      await load();
      said = "In use from the next part on. The change is in the log.";
    } catch (e) {
      problem = message(e);
    }
  }
  const back = () => {
    if (!set) return;
    care = set.care;
    certainty = set.certainty;
    preview();
  };
  onMount(load);
</script>

<div class="page">
  <h1>Pass and reject</h1>
  <p class="intro">
    What the station may decide alone, and what goes to a person. Move a limit to see what it would have done on
    {shown ? count(shown.false_rejects.of + shown.missed_defects.of + shown.unknown_passed.of) : ""} parts whose condition is known.
  </p>
  {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
  {#if set && shown}
    <section class="sheet">
      <div class="track" style="--left:{left}%;--right:{right}%">
        <div class="zone p"><b>Pass</b></div>
        <div class="zone r"><b>A person decides</b></div>
        <div class="zone f"><b>Reject</b></div>
        <input class="l" type="range" dir="rtl" min={set.ranges.care[0]} max={set.ranges.care[1]} step="0.1" bind:value={care} oninput={preview} disabled={!may}
          aria-label="How clean a part must look to pass" aria-valuetext="{shown.missed_defects.count} defects missed" />
        <input class="h" type="range" min={set.ranges.certainty[0]} max={set.ranges.certainty[1]} step="0.1" bind:value={certainty} oninput={preview} disabled={!may}
          aria-label="How sure the station must be to reject" aria-valuetext="{shown.false_rejects.count} good parts rejected" />
      </div>
      <div class="numbers">
        <div>
          <p class="big pass">{percent(shown.missed_defects.share, 2)}</p>
          <p><b>of parts with a known defect passed</b></p>
          <p class="steel">{count(shown.missed_defects.count)} of {count(shown.missed_defects.of)}, likely between {range(shown.missed_defects)}</p>
          <p class={{ problem: shown.unknown_passed.count > 0 }}>{count(shown.unknown_passed.count)} of {count(shown.unknown_passed.of)} with a defect it was never shown</p>
        </div>
        <div>
          <p class="big review">{percent(shown.good_to_review.share, 1)}</p>
          <p><b>of good parts sent to a person</b></p>
          <p class="steel">
            {count(shown.good_to_review.count)} of {count(shown.good_to_review.of)}, and {count(shown.defective_to_review.count)} of {count(shown.defective_to_review.of)} defective ones
          </p>
        </div>
        <div>
          <p class="big fail">{percent(shown.false_rejects.share, 2)}</p>
          <p><b>of good parts rejected</b></p>
          <p class="steel">{count(shown.false_rejects.count)} of {count(shown.false_rejects.of)}, likely between {range(shown.false_rejects)}</p>
        </div>
      </div>
      <div class="act">
        {#if may}
          <button class="main" disabled={!moved} onclick={save}>Use these limits</button>
          <button disabled={!moved} onclick={back}>Undo</button>
        {:else}<p class="steel">Only a supervisor can move the limits.</p>{/if}
        {#if said}<p class="pass" role="status">{said}</p>{/if}
        {#if set.tightened}<p class="review">While the pictures differ from normal, the station adds one step of care by itself.</p>{/if}
      </div>
    </section>

    <div class="two">
      <section class="sheet">
        <h2>By kind of defect</h2>
        <table>
          <thead><tr><th>Defect</th><th class="n">Rejected</th><th class="n">To a person</th><th class="n">Passed</th></tr></thead>
          <tbody>
            {#each Object.entries(shown.per_defect) as [k, d]}
              <tr><td>{kindName(k)}</td><td class="n">{d.rejected}</td><td class="n">{d.to_review}</td><td class={['n', { problem: d.passed.count > 0 }]}>{d.passed.count} of {d.passed.of}</td></tr>
            {/each}
            <tr><th colspan="4" scope="rowgroup" class="group">Defects it was never shown</th></tr>
            {#each Object.entries(shown.per_unknown) as [k, d]}
              <tr><td>{kindName(k)}</td><td class="n">{d.rejected}</td><td class="n">{d.to_review}</td><td class={["n", { problem: d.passed.count > 0 }]}>{d.passed.count} of {d.passed.of}</td></tr>
            {/each}
          </tbody>
        </table>
        <p class="steel small">
          {#if shown.measured_on === "test"}
            Model {set.model} on test parts it had never seen. The calibrated limits were not chosen on them. Limits you pick by looking at these
            numbers are, so expect slightly worse from those.
          {:else}
            Model {set.model} on the validation parts its limits were calibrated on, so expect slightly worse on new parts. It has had no run on the test parts.
          {/if}
        </p>
      </section>
      <section class="sheet">
        <h2>Who changed the limits</h2>
        {#if set.history.length}
          <table>
            <thead><tr><th>When</th><th>Who</th><th class="n">Care</th><th class="n">Certainty</th></tr></thead>
            <tbody>{#each set.history as h}<tr><td>{moment(h.at)}</td><td>{h.who}</td><td class="n">{h.care.toFixed(1)}</td><td class="n">{h.certainty.toFixed(1)}</td></tr>{/each}</tbody>
          </table>
        {:else}<p>Nobody has. The limits are the ones found when the model was calibrated.</p>{/if}
      </section>
    </div>
  {/if}
</div>

<style>
  .intro { max-width: 68ch; font-size: 18px; }
  .track { position: relative; height: 92px; color: #fff; }
  .zone { position: absolute; inset-block: 0; display: grid; align-items: center; padding: 0 18px; overflow: hidden; }
  .zone b { font-size: 21px; font-weight: 600; white-space: nowrap; }
  .p { left: 0; width: var(--left); background: var(--pass); }
  .r { left: var(--left); right: calc(100% - var(--right)); background: #e7d3ac; color: #4a2d00; justify-content: center; text-align: center; }
  .f { left: var(--right); right: 0; background: var(--fail); justify-content: end; }
  /* Each input spans exactly the stretch its limit can move over, plus half a thumb at either end. */
  .track input { position: absolute; top: -9px; height: 110px; margin: 0; padding: 0; background: none; border: 0; appearance: none; cursor: grab; }
  .l { left: calc(10% - 9px); width: calc(34% + 18px); }
  .h { left: calc(56% - 9px); width: calc(34% + 18px); }
  .track input::-webkit-slider-runnable-track { height: 110px; background: none; }
  .track input::-moz-range-track { height: 110px; background: none; }
  .track input::-webkit-slider-thumb { appearance: none; width: 18px; height: 110px; background: var(--ink); border: 0; border-radius: 3px; }
  .track input::-moz-range-thumb { width: 18px; height: 110px; background: var(--ink); border: 0; border-radius: 3px; }
  .track input:disabled { cursor: default; opacity: 1; }
  .track input:disabled::-webkit-slider-thumb { width: 6px; }
  .numbers { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-top: 26px; }
  .numbers > :nth-child(2) { text-align: center; }
  .numbers > :nth-child(3) { text-align: right; }
  .big { font-size: 52px; font-weight: 600; line-height: 1.05; }
  .act { display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center; margin-top: 24px; padding-top: 18px; border-top: 1.5px solid var(--rule); }
  .two { display: grid; grid-template-columns: 1.35fr 1fr; gap: 22px; align-items: start; }
  .two .small { margin-top: 12px; max-width: 70ch; }
  .two table { margin-top: 8px; }
  .group { padding-top: 16px; color: var(--ink); font-weight: 600; }
  @media (max-width: 1000px) { .two, .numbers { grid-template-columns: 1fr; } .numbers > * { text-align: left !important; } }
</style>
