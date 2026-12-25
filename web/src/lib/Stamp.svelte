<script lang="ts">
  // A square stamp was set by the station, a round one by a person. The colour says how it was judged.
  import type { Part } from "./api";
  let { part, size = "big" }: { part: Part; size?: "big" | "small" } = $props();
  const state = $derived(part.review ? (part.review.good ? "pass" : "fail") : part.verdict);
  const word = $derived({ pass: "Pass", fail: "Reject", review: "Review" }[state]);
  const by = $derived(part.review ? part.review.by : state === "review" ? "waiting for a person" : "by the station");
  const initials = $derived(part.review ? part.review.by.split(" ").map((w) => w[0]).join("") : "");
</script>

<span class={['stamp', state, size, { round: part.review }]} title="{word}, {by}">
  <strong>{size === "small" ? { pass: "P", fail: "R", review: "?" }[state] : word}</strong>
  {#if size === "big"}<small>{part.review ? initials : state === "review" ? "waiting" : "station"}</small>{/if}
</span>

<style>
  .stamp { display: inline-grid; place-content: center; text-align: center; border: 3px double currentColor; line-height: 1; background: #f2f5f3; }
  .big { width: 118px; height: 118px; border-width: 7px; }
  .big strong { font-size: 30px; font-weight: 700; }
  .big small { font-size: 16px; margin-top: 5px; font-weight: 500; }
  .small { width: 28px; height: 28px; border: 2.5px solid currentColor; }
  .small strong { font-size: 16px; font-weight: 700; }
  .round { border-radius: 50%; }
</style>
