<script lang="ts">
  import { fade, fly } from 'svelte/transition';
  import { game } from '../lib/game.svelte';
  import { breakEndsAt, endsAt, formatClock, formatTime } from '../lib/session';
  import Digits from './Digits.svelte';
  import Glass from './Glass.svelte';
  import Meter from './Meter.svelte';
  import MicHelp from './MicHelp.svelte';
  import SettingsFields from './SettingsFields.svelte';
  import Tag from './Tag.svelte';

  const session = $derived(game.session!);
  const left = $derived(formatTime(endsAt(session) - game.now));
  let open = $state(false);
  let spraying = $state(false);

  $effect(() => {
    if (!game.lastSpill) return;
    spraying = true;
    const timer = setTimeout(() => (spraying = false), 3000);
    return () => clearTimeout(timer);
  });

  function quit() {
    if (confirm('Vil du avslutte økta?')) game.reset();
  }
</script>

<main class="stage">
  <section class="info">
    <p class="label">Pause om</p>
    {#key game.lastSpill?.n}
      <div class={["timer", { hit: game.lastSpill }]} style:--chars={Math.max(5, left.length)}><Digits value={left} /></div>
    {/key}
    <p class="facts">
      <span>Pause kl. <b>{formatClock(endsAt(session))}</b></span>
      <span>Pausen varer <b>{formatTime(breakEndsAt(session, game.settings) - endsAt(session))}</b></span>
      <span class={{ bad: session.addedMs > 0 }}>Straff <b>+{formatTime(session.addedMs)}</b></span>
    </p>
    {#if game.water <= 0}<p class="empty">Tomt glass. Maks straff er nådd!</p>{/if}

    <div class="bottom">
      <MicHelp />
      {#if game.mic === 'on'}<Meter />{/if}
      <div class="controls">
        <button class={["btn", { on: !game.listening }]} aria-pressed={!game.listening} onclick={() => game.toggleListening()}>
          {game.listening ? 'Pause lytting' : 'Lytt igjen'}
        </button>
        <button class="btn" aria-pressed={game.settings.sound} onclick={() => game.update({ sound: !game.settings.sound })}>Lyd: {game.settings.sound ? 'på' : 'av'}</button>
        <button class="btn" aria-expanded={open} onclick={() => (open = !open)}>Innstillinger</button>
        <button class="btn" onclick={quit}>Avslutt</button>
      </div>
    </div>
  </section>

  <section class="glass"><Glass roomy /></section>
</main>

{#if spraying && game.lastSpill}
  {#key game.lastSpill.n}
    <div class="spray" out:fade={{ duration: 350 }}><Tag n={game.lastSpill.n} /></div>
    <div class="plus sticker-text">+{game.lastSpill.seconds} s</div>
  {/key}
{/if}
<p class="sr" role="status">{game.lastSpill ? `Søl nummer ${game.lastSpill.n}. ${game.lastSpill.seconds} sekunder lagt til.` : ''}</p>

{#if open}
  <aside class="paper" transition:fly={{ x: 500, duration: 250 }} aria-label="Innstillinger">
    <h2>Innstillinger</h2>
    <SettingsFields />
    <button class="btn" onclick={() => (open = false)}>Ferdig</button>
  </aside>
{/if}

<style>
  .info { display: flex; flex-direction: column; align-items: flex-start; min-width: 0; z-index: 1; }
  .label { font: clamp(1.8rem, 3.6vw, 5rem)/1 var(--marker); color: var(--yellow); rotate: -3deg; text-shadow: 0.06em 0.07em 0 var(--ink); margin-bottom: 0.5rem; }
  .timer { font-size: min(calc(51vw / (var(--chars) * 0.66)), 36vh); }
  .hit { animation: hit 0.6s 1.35s cubic-bezier(0.3, 1.8, 0.5, 1) both; transform-origin: 40% 60%; }
  @keyframes hit { 0% { scale: 1; rotate: 0deg; } 25% { scale: 1.12; rotate: -3deg; } 100% { scale: 1; rotate: 0deg; } }
  .facts { display: flex; flex-wrap: wrap; gap: 0.7rem; margin-top: 1.4rem; font-size: 1.25rem; color: var(--ink); }
  .facts span { background: #fff; border: 3px solid var(--ink); border-radius: 0.4rem; padding: 0.25rem 0.7rem; rotate: -1deg; }
  .facts span:nth-child(2) { rotate: 1.2deg; background: var(--cyan); }
  .facts .bad { background: var(--pink); }
  .empty { font: 1.7rem var(--marker); color: var(--yellow); margin-top: 1rem; text-shadow: 0.06em 0.07em 0 var(--ink); }
  .bottom { margin-top: auto; padding-top: 1.2rem; width: 100%; display: grid; gap: 1.2rem; }
  .controls { display: flex; flex-wrap: wrap; gap: 0.7rem; }
  .glass { min-height: 0; }

  .spray { position: fixed; left: 2vw; top: 36vh; width: min(58vw, 108vh); pointer-events: none; z-index: 3; }
  .plus {
    position: fixed; left: 28vw; top: 27vh; translate: -50% -50%; font-size: 9vw; z-index: 4; color: var(--yellow);
    pointer-events: none; animation: plus 1.5s both;
  }
  @keyframes plus {
    0%, 38% { opacity: 0; transform: translate(20vw, 52vh) scale(0.2); }
    55% { opacity: 1; transform: translate(20vw, 50vh) scale(1) rotate(-6deg); }
    72% { opacity: 1; transform: translate(20vw, 50vh) scale(1) rotate(-6deg); }
    100% { opacity: 0; transform: translate(0, 0) scale(0.45); }
  }

  aside { position: fixed !important; z-index: 5; right: 2vw; top: 5vh; width: min(32rem, 94vw); max-height: 90vh; padding: 1.9rem 1.6rem 1.4rem; display: grid; gap: 1rem; rotate: 0.5deg; }
  aside h2 { font: 1.8rem/1 var(--marker); }
  @media (max-width: 800px), (max-height: 500px) {
    aside { top: 1.2rem; max-height: calc(100dvh - 2rem); overflow-y: auto; }
    aside::before, aside::after { display: none; }
  }
  /* Phone held upright: the glass stands in the top right corner, on top of a full-width timer. */
  @media (max-width: 800px) and (orientation: portrait) {
    .stage {
      height: 100dvh; min-height: 0; gap: 0 2vw; padding: 1rem 4vw;
      grid-template: 'label glass' auto 'facts glass' minmax(min-content, 17rem) 'timer timer' auto 'empty empty' auto 'bottom bottom' 1fr / auto minmax(0, 1fr);
    }
    .info { display: contents; }
    .info > * { z-index: 1; }
    .label { grid-area: label; font-size: 1.9rem; margin: 0.4rem 0 0; }
    .facts { grid-area: facts; flex-direction: column; align-items: flex-start; align-self: center; gap: 0.5rem; margin: 0; font-size: 1rem; }
    .timer { grid-area: timer; justify-self: center; margin-top: 0.8rem; font-size: min(calc(90vw / (var(--chars) * 0.66)), 20dvh); }
    .empty { grid-area: empty; font-size: 1.3rem; margin-top: 0.6rem; }
    .bottom { grid-area: bottom; align-self: end; margin: 0; padding-top: 0.6rem; gap: 1rem; }
    .controls { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
    .glass { grid-area: glass; }
    .spray { width: 96vw; top: 51vh; }
    .plus { left: 50vw; top: 48vh; font-size: 18vw; white-space: nowrap; }
    @keyframes plus {
      0%, 38% { opacity: 0; transform: translate(12vw, -14vh) scale(0.2); }
      55%, 72% { opacity: 1; transform: translate(12vw, -16vh) scale(1) rotate(-6deg); }
      100% { opacity: 0; transform: translate(0, 0) scale(0.45); }
    }
  }
  /* Phone on its side */
  @media (max-height: 500px) and (orientation: landscape) {
    .stage { grid-template-columns: minmax(0, 1.7fr) minmax(0, 1fr); }
    .label { font-size: 1.4rem; margin-bottom: 0.3rem; }
    .timer { font-size: min(calc(54vw / (var(--chars) * 0.66)), 27dvh); }
    .facts { flex-wrap: nowrap; gap: 0.5rem; margin-top: 0.7rem; font-size: 0.85rem; white-space: nowrap; }
    .facts span { padding: 0.1rem 0.4rem; }
    .empty { font-size: 1.1rem; margin-top: 0.4rem; }
    .bottom { padding-top: 0; gap: 0.7rem; }
    .bottom :global(.meter) { height: 2.2rem; margin-top: 1.2rem; }
    .controls { flex-wrap: nowrap; gap: 0.5rem; }
    .controls .btn { font-size: 0.85rem; padding: 0.4rem 0.6rem; white-space: nowrap; }
  }
  .sr { position: absolute; top: 0; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
</style>
