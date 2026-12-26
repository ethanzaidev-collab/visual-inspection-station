<script lang="ts">
  import { kindName, type Part } from "./api";
  let { part, marks = true }: { part: Part; marks?: boolean } = $props();
  const W = 448, H = 336;
  const share = (v: number, of: number) => `${(v / of) * 100}%`;
  type Mark = { outcome: string; name: string; place: string; low: boolean; left: boolean };
  // Two names on the same spot cannot be read. The first one stays; the list beside the picture has them all.
  const boxes = $derived.by(() => {
    const names: { x: number; y: number; wide: number }[] = [];
    return (marks ? part.findings : []).flatMap((f): Mark[] => {
      if (!f.box) return [];
      const [x0, y0, x1, y1] = f.box;
      const place = `left:${share(x0 - 4, W)};top:${share(y0 - 4, H)};width:${share(x1 - x0 + 8, W)};height:${share(y1 - y0 + 8, H)}`;
      const low = y0 < 40, left = x0 > W * 0.7;
      let name = f.outcome === "allowed" ? "" : kindName(f.kind);
      const wide = name.length * 8 + 14, high = 26;
      const x = left ? x1 + 4 - wide : x0 - 4, y = low ? y1 + 4 : y0 - 4 - high;
      if (names.some((n) => x < n.x + n.wide && n.x < x + wide && Math.abs(y - n.y) < high)) name = "";
      else if (name) names.push({ x, y, wide });
      return [{ outcome: f.outcome, name, place, low, left }];
    });
  });
</script>

<figure>
  <img src="/api/inspections/{part.id}/picture" alt="Part {part.id}, straightened" width={W} height={H} />
  {#each boxes as b}
    <span class={["mark", b.outcome, { low: b.low }]} style={b.place}>
      {#if b.name}<em class={{ left: b.left }}>{b.name}</em>{/if}
    </span>
  {/each}
</figure>

<style>
  figure { position: relative; background: var(--belt); aspect-ratio: 448 / 336; overflow: hidden; }
  img { display: block; width: 100%; height: 100%; }
  .mark { position: absolute; border: 2px solid #ffc04d; }
  .mark.reject { border-color: #ff6a50; }
  .mark.allowed { border: 1.5px dashed #ffffff90; }
  em {
    position: absolute; bottom: 100%; left: -2px; font-style: normal; font-weight: 600; font-size: 15px; line-height: 1; padding: 4px 6px;
    white-space: nowrap; background: #ffc04d; color: #1f1500;
  }
  em.left { left: auto; right: -2px; }
  .low em { bottom: auto; top: 100%; }
  .reject em { background: #ff6a50; color: #240500; }
</style>
