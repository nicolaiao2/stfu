<script lang="ts">
  import { game } from '../lib/game.svelte';
  import Glass from './Glass.svelte';
  import Meter from './Meter.svelte';
  import MicHelp from './MicHelp.svelte';
  import SettingsFields from './SettingsFields.svelte';
  import Tag from './Tag.svelte';
</script>

<main class="stage">
  <section class="hero">
    <h1 aria-label="STFU, Stille Tid For Undervisning"><Tag n={1} subtitle="Stille Tid For Undervisning" /></h1>
    <div class="glass"><Glass /></div>
  </section>

  <section class="paper form">
    <h2>Klar for litt ro?</h2>
    <SettingsFields />
    <div class="mic">
      <h3>Hvor går lydgrensen?</h3>
      {#if game.mic === 'on'}
        <p>Snakk som vanlig, og dra grensa til like over det du synes er greit.</p>
        <Meter />
      {:else if game.mic === 'off' || game.mic === 'starting'}
        <p>Sett maskinen der den skal stå. Lyden måles derfra, og blir aldri tatt opp eller lagret.</p>
        <button class="btn" disabled={game.mic === 'starting'} onclick={() => game.startMic()}>Slå på mikrofonen</button>
      {/if}
      <MicHelp />
    </div>
    <button class="start" onclick={() => game.start()}>Start</button>
  </section>
</main>

<style>
  .stage { grid-template-columns: minmax(0, 1fr) minmax(0, 32rem); height: auto; min-height: 100vh; align-items: center; }
  .hero { display: grid; grid-template-rows: auto minmax(0, 1fr); height: 91vh; position: sticky; top: 4vh; }
  .glass { min-height: 0; }
  .form { padding: 1.9rem 1.8rem 1.6rem; display: grid; gap: 1rem; rotate: 0.6deg; z-index: 1; }
  h2 { font: 2.1rem/1 var(--marker); rotate: -1.5deg; }
  h3 { font: 1.3rem/1.1 var(--marker); }
  .mic { display: grid; gap: 0.6rem; border-top: 3px dashed rgb(0 0 0 / 0.3); padding-top: 1rem; }
  .mic p { font-size: 0.9rem; line-height: 1.4; }
  .mic .btn { justify-self: start; }
  .start {
    font: 2.2rem/1 var(--block); color: var(--ink); background: var(--pink); border: 4px solid var(--ink);
    border-radius: 0.8rem; padding: 0.7rem; box-shadow: 0.3rem 0.35rem 0 var(--ink); transition: translate 0.1s, box-shadow 0.1s;
  }
  .start:hover { background: var(--yellow); }
  .start:active { translate: 0.2rem 0.25rem; box-shadow: 0.1rem 0.1rem 0 var(--ink); }
  @media (max-width: 800px) {
    .stage { grid-template-columns: minmax(0, 1fr); padding: 4vh 4vw 5vh; }
    .hero { height: auto; position: static; }
    .glass { display: none; }
  }
</style>
