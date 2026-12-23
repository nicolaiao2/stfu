<script lang="ts">
  import { paintWall } from './lib/wall';
  import { endsAt, formatTime } from './lib/session';
  import { game } from './lib/game.svelte';
  import Setup from './components/Setup.svelte';
  import Lesson from './components/Lesson.svelte';
  import Break from './components/Break.svelte';

  let wall: HTMLCanvasElement;
  let resized = $state(0);
  let fontsReady = $state(false);

  const fonts = ['"Rubik Wet Paint"', '"Sedgwick Ave Display"'].map((f) => document.fonts.load(`40px ${f}`));
  Promise.allSettled(fonts).then(() => (fontsReady = true));

  $effect(() => {
    void resized;
    void fontsReady;
    paintWall(wall, game.session?.spills ?? 0);
  });

  const title = $derived(
    game.phase === 'class' && game.session
      ? `${formatTime(endsAt(game.session) - game.now)} til pause`
      : game.phase === 'break' ? 'Pause!' : 'STFU – Stille Tid For Undervisning',
  );
</script>

<svelte:head><title>{title}</title></svelte:head>
<svelte:window onresize={() => resized++} />

<canvas class="wall" bind:this={wall} aria-hidden="true"></canvas>

{#if game.phase === 'setup'}
  <Setup />
{:else if game.phase === 'class'}
  <Lesson />
{:else}
  <Break />
{/if}

<style>
  .wall { position: fixed; inset: 0; width: 100vw; height: 100vh; z-index: -1; }
</style>
