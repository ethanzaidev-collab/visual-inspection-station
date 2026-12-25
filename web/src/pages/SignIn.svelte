<script lang="ts">
  import { call, message, type Me } from "../lib/api";
  let { me, done }: { me: Me; done: () => void } = $props();
  let name = $state(""), password = $state(""), problem = $state(""), busy = $state(false);
  const DOES: Record<string, string> = {
    operator: "Runs the line and sees every verdict.",
    reviewer: "Decides on the parts the station is unsure about.",
    supervisor: "Sets the limits, trains models, reads the log.",
  };
  async function enter(path: string, body: unknown) {
    busy = true;
    problem = "";
    try {
      await call("POST", path, body);
      done();
    } catch (e) {
      problem = message(e);
      password = "";
    }
    busy = false;
  }
</script>

<main>
  <div class="sheet">
    <h1>Inspection station</h1>
    {#if me.demo}
      <p class="steel">A demo with drawn parts and invented people. Pick someone to be.</p>
      <ul>
        {#each me.demo_people as p}
          <li>
            <button disabled={busy} onclick={() => enter("/api/session/demo", { role: p.role })}>
              <b>{p.name}, {p.role}</b><span>{DOES[p.role]}</span>
            </button>
          </li>
        {/each}
      </ul>
    {:else}
      <form onsubmit={(e) => (e.preventDefault(), enter("/api/session", { name, password }))}>
        <label>Name <input bind:value={name} autocomplete="username" required /></label>
        <label>Password <input bind:value={password} type="password" autocomplete="current-password" required /></label>
        <button class="main" disabled={busy}>Sign in</button>
      </form>
    {/if}
    {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
  </div>
</main>

<style>
  main { min-height: 100vh; display: grid; place-content: center; padding: 20px; }
  .sheet { width: min(460px, 92vw); display: grid; gap: 16px; padding: 34px; }
  ul, form { display: grid; gap: 10px; }
  li button { width: 100%; text-align: left; padding: 12px 16px; }
  li b, li span { display: block; }
  li b { font-weight: 600; font-size: 19px; }
  li span { color: var(--steel); font-weight: 400; }
  label { display: grid; gap: 4px; }
</style>
