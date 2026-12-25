<script lang="ts">
  import { onMount, type Component } from "svelte";
  import { call, get, message, onSignedOut, type Me } from "./lib/api";
  import Line from "./pages/Line.svelte";
  import Log from "./pages/Log.svelte";
  import Models from "./pages/Models.svelte";
  import Point from "./pages/Point.svelte";
  import Report from "./pages/Report.svelte";
  import Reviews from "./pages/Reviews.svelte";
  import SignIn from "./pages/SignIn.svelte";

  const PAGES: { id: string; name: string; needs: string; page: Component<{ me: Me }> | Component }[] = [
    { id: "line", name: "Line", needs: "see parts", page: Line },
    { id: "reviews", name: "Reviews", needs: "review", page: Reviews },
    { id: "limits", name: "Pass and reject", needs: "see settings", page: Point },
    { id: "models", name: "Models", needs: "see settings", page: Models },
    { id: "report", name: "Shift report", needs: "see parts", page: Report },
    { id: "log", name: "Log", needs: "read the log", page: Log },
  ];
  let me = $state<Me | null>(null);
  let problem = $state("");
  let where = $state(location.hash.slice(2));
  const mine = $derived(PAGES.filter((p) => me?.may.includes(p.needs)));
  const here = $derived(mine.find((p) => p.id === where) ?? mine[0]);

  const Page = $derived(here?.page as Component<{ me: Me }>);

  async function who() {
    try {
      me = await get<Me>("/api/session");
      problem = "";
    } catch (e) {
      problem = message(e);
    }
  }
  async function leave() {
    await call("DELETE", "/api/session").catch(() => {});
    location.hash = "";
    await who();
  }
  onMount(() => {
    onSignedOut(who);
    who();
  });
</script>

<svelte:window onhashchange={() => (where = location.hash.slice(2))} />

{#if problem}
  <main class="page"><p class="problem">{problem}</p><p><button onclick={who}>Try again</button></p></main>
{:else if me && !me.name}
  <SignIn {me} done={who} />
{:else if me && here}
  <div class="frame">
    <nav aria-label="Pages">
      <p class="maker"><b>Tarnbrook Stampings</b><span>Plate MP-96, station 1</span></p>
      <ul>
        {#each mine as p}
          <li><a href="#/{p.id}" aria-current={p === here ? "page" : undefined}>{p.name}</a></li>
        {/each}
      </ul>
      <div class="me">
        <p><b>{me.name}</b><span>{me.role}</span></p>
        <button class="quiet" onclick={leave}>Sign out</button>
      </div>
    </nav>
    <main>
      {#key here.id}<Page {me} />{/key}
    </main>
  </div>
{/if}

<style>
  .frame { display: grid; grid-template-columns: 212px minmax(0, 1fr); min-height: 100vh; }
  nav { background: var(--sheet); border-right: 1.5px solid var(--rule); padding: 26px 0 20px; display: flex; flex-direction: column; position: sticky; top: 0; height: 100vh; }
  .maker, .me { padding: 0 22px; }
  .maker b, .maker span, .me b, .me span { display: block; line-height: 1.3; }
  .maker span, .me span { color: var(--steel); font-size: 15px; }
  ul { margin: 28px 0; flex: 1; }
  a { display: block; padding: 9px 22px; color: inherit; text-decoration: none; font-size: 18px; border-left: 5px solid transparent; padding-left: 17px; }
  a:hover { background: #24474f12; }
  a[aria-current] { font-weight: 600; border-left-color: var(--act); background: #24474f14; }
  .me button { margin: 6px 0 0 -6px; }
  @media (max-width: 760px) {
    .frame { grid-template-columns: minmax(0, 1fr); }
    nav { position: static; height: auto; padding: 14px 0 0; border-right: 0; border-bottom: 1.5px solid var(--rule); }
    ul { display: flex; overflow-x: auto; margin: 12px 0 0; }
    a { white-space: nowrap; border-left: 0; border-bottom: 4px solid transparent; padding: 8px 14px; }
    a[aria-current] { border-bottom-color: var(--act); }
    .me { display: flex; justify-content: space-between; order: -1; padding: 0 14px 8px; }
    .maker { padding: 0 14px; }
  }
</style>
