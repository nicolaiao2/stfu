<script lang="ts">
  import { game } from '../lib/game.svelte';
  import { breakEndsAt, formatClock, formatTime } from '../lib/session';
  import Digits from './Digits.svelte';
  import Glass from './Glass.svelte';

  const session = $derived(game.session!);
  const end = $derived(breakEndsAt(session, game.settings));
  const over = $derived(game.now >= end);
  const verdict = $derived(
    session.spills === 0 ? 'Null søl. Dere er legender.'
      : game.water <= 0 ? 'Glasset er tomt. Dere klarte det umulige.'
        : `${session.spills} søl kostet dere ${formatTime(session.addedMs)} av pausen.`,
  );
</script>

<main class="stage">
  <section>
    <h1 class="sticker-text">{over ? 'Ferdig!' : 'Pause!'}</h1>
    <p class="label">{over ? 'Pausen er over' : `Inn igjen klokka ${formatClock(end)}`}</p>
    {#if !over}<div class="timer"><Digits value={formatTime(end - game.now)} /></div>{/if}
    <p class="verdict paper">{verdict}</p>
    <button class="btn" onclick={() => game.reset()}>Ny økt</button>
  </section>
  <section class="glass"><Glass mood="party" /></section>
</main>

<style>
  section { display: flex; flex-direction: column; align-items: flex-start; justify-content: center; gap: 1.6rem; z-index: 1; min-width: 0; }
  .glass { z-index: 0; min-height: 0; }
  h1 { font-size: min(12vw, 26vh); color: var(--yellow); rotate: -4deg; filter: drop-shadow(0.05em 0.06em 0 var(--pink)); animation: slam 0.6s cubic-bezier(0.2, 1.6, 0.4, 1) both; }
  @keyframes slam { from { scale: 2.6; opacity: 0; rotate: 12deg; } }
  .label { font: clamp(1.6rem, 3vw, 4rem)/1 var(--marker); text-shadow: 0.06em 0.07em 0 var(--ink); }
  .timer { font-size: min(11vw, 24vh); --shade: #0a84ff; }
  .verdict { font: 1.6rem/1.25 var(--marker); padding: 1.3rem 1.5rem 1rem; rotate: 1deg; max-width: 34rem; }
  .btn { font-size: 1.2rem; }
  @media (max-width: 800px) and (orientation: portrait) {
    .stage { height: 100dvh; min-height: 0; grid-template-rows: auto minmax(0, 1fr); padding: 1.6rem 5vw 1rem; }
    section { gap: 1.1rem; }
    h1 { font-size: min(17vw, 14dvh); }
    .timer { font-size: min(24vw, 17dvh); }
    .verdict { font-size: 1.2rem; }
  }
  @media (max-height: 500px) and (orientation: landscape) {
    section { gap: 0.8rem; }
    h1 { font-size: 19dvh; }
    .label { font-size: 1.4rem; }
    .timer { font-size: 19dvh; }
    .verdict { font-size: 1rem; padding: 0.8rem 1rem 0.6rem; }
    .btn { font-size: 1rem; padding: 0.3rem 0.8rem; }
  }
</style>
