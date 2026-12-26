<script lang="ts">
  import { onMount } from "svelte";
  import { call, count, get, kindName, message, moment, type Part } from "../lib/api";
  import Picture from "../lib/Picture.svelte";
  import Stamp from "../lib/Stamp.svelte";
  type Waiting = { parts: Part[]; count: number; kinds: string[] };
  let queue = $state<Waiting | null>(null);
  let chosen = $state<number | null>(null);
  let done = $state<Part | null>(null);
  let kind = $state(""), note = $state(""), marks = $state(true), busy = $state(false), problem = $state("");
  const part = $derived(queue?.parts.find((p) => p.id === chosen) ?? queue?.parts[0]);

  async function look() {
    try {
      queue = await get<Waiting>("/api/reviews/waiting");
    } catch (e) {
      problem = message(e);
    }
  }
  // Start from what the station suspects, so that a person corrects it instead of typing it.
  $effect(() => {
    const guess = part?.findings.find((f) => f.outcome !== "allowed")?.kind ?? "other";
    kind = queue?.kinds.includes(guess) ? guess : "other";
    note = "";
  });
  async function decide(p: Part, good: boolean, replaces: number | null) {
    busy = true;
    problem = "";
    try {
      done = await call<Part>("POST", `/api/inspections/${p.id}/review`, { good, kind: good ? null : kind, note, replaces });
      chosen = null;
    } catch (e) {
      problem = message(e);
    }
    await look();
    busy = false;
  }
  onMount(() => {
    look();
    const timer = setInterval(() => busy || look(), 2000);
    return () => clearInterval(timer);
  });
</script>

<div class="page">
  <header>
    <h1>Reviews</h1>
    {#if queue}<p class="steel">{queue.count === 0 ? "Nothing is waiting" : `${count(queue.count)} waiting, oldest first`}</p>{/if}
  </header>
  {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
  {#if done?.review}
    <section class="done sheet" role="status">
      <Stamp part={done} size="small" />
      <p>Part {count(done.id)}: {done.review.good ? "released as good" : `scrapped, ${kindName(done.review.kind).toLowerCase()}`}. Recorded for {done.review.by}.</p>
      <button class="quiet" onclick={() => ((chosen = null), (done = null))}>Close</button>
    </section>
  {/if}

  {#if part && queue}
    <section class="bench">
      <div class="shown"><Picture {part} {marks} /></div>
      <div class="say">
        <div>
          <h2>Part {count(part.id)}</h2>
          <p class="steel">Arrived {moment(part.received_at)}</p>
        </div>
        <p class="why">{part.headline}</p>
        <label class="marks"><input type="checkbox" bind:checked={marks} /> Show the marks</label>
        <button class="good" disabled={busy} onclick={() => decide(part, true, part.review?.id ?? null)}>Release as good</button>
        <fieldset>
          <legend>Or scrap it because of</legend>
          <div class="kinds">
            {#each queue.kinds as k}
              <label class={{ on: kind === k }}><input type="radio" name="kind" value={k} bind:group={kind} />{kindName(k)}</label>
            {/each}
          </div>
          <label class="note">Note, if it helps <input bind:value={note} maxlength="300" /></label>
          <button class="bad" disabled={busy} onclick={() => decide(part, false, part.review?.id ?? null)}>Scrap as {kindName(kind).toLowerCase()}</button>
        </fieldset>
      </div>
    </section>
    {#if queue.parts.length > 1}
      <ol aria-label="Waiting parts">
        {#each queue.parts.slice(0, 40) as p (p.id)}
          <li>
            <button class={{ on: p.id === part.id }} onclick={() => (chosen = p.id)} aria-label="Part {p.id}, {p.headline}">
              <img src="/api/inspections/{p.id}/picture" alt="" width="112" height="84" loading="lazy" /><span>{count(p.id)}</span>
            </button>
          </li>
        {/each}
      </ol>
    {/if}
  {:else if queue}
    <section class="sheet empty">
      <h2>Nothing to review</h2>
      <p>Parts the station cannot decide about appear here by themselves.</p>
    </section>
  {/if}
</div>

<style>
  header { display: flex; gap: 6px 20px; align-items: baseline; flex-wrap: wrap; }
  .done { display: flex; gap: 14px; align-items: center; padding-block: 10px; }
  .done p { flex: 1; }
  .bench { display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(330px, 1fr); background: var(--sheet); }
  .shown { background: var(--belt); display: grid; align-items: center; }
  .say { padding: 24px 28px; display: grid; gap: 14px; align-content: start; }
  .why { font-size: 23px; line-height: 1.25; font-weight: 500; }
  .marks { display: flex; gap: 7px; align-items: center; justify-self: start; }
  .marks input { width: 18px; height: 18px; accent-color: var(--act); }
  .good, .bad { padding: 12px; font-size: 19px; font-weight: 600; width: 100%; }
  fieldset { border: 0; border-top: 1.5px solid var(--rule); padding: 12px 0 0; margin: 4px 0 0; display: grid; gap: 12px; }
  legend { padding: 0 10px 0 0; color: var(--steel); }
  .kinds { display: flex; flex-wrap: wrap; gap: 7px; }
  .kinds label { border: 1.5px solid var(--rule); padding: 5px 11px; cursor: pointer; border-radius: 3px; }
  .kinds label.on { border-color: var(--fail); color: var(--fail); font-weight: 600; }
  .kinds label:has(:focus-visible) { outline: 3px solid #2d7f92; outline-offset: 2px; }
  .kinds input { position: absolute; opacity: 0; pointer-events: none; }
  .note { display: grid; gap: 4px; color: var(--steel); }
  .note input { color: var(--ink); }
  ol { display: grid; grid-template-columns: repeat(auto-fill, minmax(104px, 1fr)); gap: 6px; }
  ol button { position: relative; padding: 0; border: 0; display: block; width: 100%; border-radius: 0; }
  ol button.on { box-shadow: 0 0 0 3px var(--act); }
  ol img { display: block; width: 100%; height: auto; }
  ol span { position: absolute; left: 0; bottom: 0; background: var(--belt); color: #fff; padding: 1px 7px; font-size: 15px; }
  .empty { text-align: center; padding: 90px 20px; display: grid; gap: 6px; }
  @media (max-width: 1000px) { .bench { grid-template-columns: minmax(0, 1fr); } }
</style>
