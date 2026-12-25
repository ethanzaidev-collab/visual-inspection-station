<script lang="ts">
  import { onMount } from "svelte";
  import { count, get, kindName, message, moment, percent } from "../lib/api";
  type Entry = { id: number; at: string; who: string; action: string; detail: Record<string, any> };
  let entries = $state<Entry[]>([]), total = $state(0), intact = $state(true), more = $state(true), problem = $state("");
  async function look(before?: number) {
    try {
      const a = await get<{ entries: Entry[]; intact: boolean; count: number }>(`/api/log${before ? `?before=${before}` : ""}`);
      entries = before ? [...entries, ...a.entries] : a.entries;
      more = a.entries.length === 100;
      total = a.count;
      intact = a.intact;
    } catch (e) {
      problem = message(e);
    }
  }
  const point = (p: { care: number; certainty: number }) => `care ${p.care}, certainty ${p.certainty}`;
  function tell(e: Entry): string {
    const d = e.detail;
    switch (e.action) {
      case "part reviewed":
      case "review changed":
        return `Part ${d.part}: ${d.result}${d.kind ? `, ${kindName(d.kind).toLowerCase()}` : ""}${d.note ? `. “${d.note}”` : ""}`;
      case "operating point changed":
        return `From ${point(d.old)} to ${point(d.new)}. Expected to pass ${percent(d.expected.missed_defects, 2)} of defective parts and reject ${percent(d.expected.false_rejects, 2)} of good ones.`;
      case "model put in use":
      case "model brought back":
        return `${d.new} instead of ${d.old}`;
      case "model refused":
        return `${d.model}. ${d.reasons.join(" ")}`;
      case "drift noticed":
        return `At part ${d.part}: ${d.causes.join(", ")}`;
      case "drift over":
        return `At part ${d.part}`;
      case "training started":
        return `${d.model} from ${d.base}, ${d.reviewed_parts} reviewed parts`;
      case "account added":
        return `${d.name}, ${d.role}`;
      case "account closed":
        return d.name;
      case "simulated camera changed":
        return [
          d.running === undefined ? "" : d.running ? "Belt started" : "Belt stopped",
          d.dim === undefined ? "" : d.dim ? "Light dimmed" : "Light back to normal",
          d.moved === undefined ? "" : d.moved ? "Camera knocked out of place" : "Camera back in place",
        ].filter(Boolean).join(". ");
      default:
        return d.message ?? Object.entries(d).map(([k, v]) => `${k}: ${v === true ? "on" : v === false ? "off" : v}`).join(", ");
    }
  }
  onMount(() => look());
</script>

<div class="page">
  <h1>Log</h1>
  {#if problem}<p class="problem" role="alert">{problem}</p>{:else}
    <p class={intact ? "" : "problem"}>
      {intact ? `${count(total)} entries. Each is chained to the one before, and the chain is unbroken.` : `The chain breaks at entry ${total}. Someone has changed the file outside the station.`}
    </p>
    <section class="sheet">
      <table>
        <thead><tr><th>When</th><th>Who</th><th>What</th><th>Details</th></tr></thead>
        <tbody>
          {#each entries as e (e.id)}
            <tr><td class="t">{moment(e.at)}</td><td class="t">{e.who}</td><td class="t">{e.action[0]!.toUpperCase() + e.action.slice(1)}</td><td class="d">{tell(e)}</td></tr>
          {/each}
        </tbody>
      </table>
      {#if more}<p><button onclick={() => look(entries[entries.length - 1]?.id)}>Show older entries</button></p>{/if}
    </section>
  {/if}
</div>

<style>
  .t { white-space: nowrap; }
  .d { overflow-wrap: anywhere; }
  .sheet { overflow-x: auto; }
  .sheet p { margin-top: 16px; }
</style>
