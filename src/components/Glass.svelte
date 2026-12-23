<script lang="ts">
  import { onMount } from 'svelte';
  import { game } from '../lib/game.svelte';
  import { Scene, type Mood } from '../lib/scene';

  let { mood = 'normal', roomy = false }: { mood?: Mood; roomy?: boolean } = $props();
  let slot: HTMLDivElement;
  let canvas: HTMLCanvasElement;

  onMount(() => {
    const scene = new Scene(canvas, matchMedia('(prefers-reduced-motion: reduce)').matches);
    let seen = game.lastSpill?.n ?? 0;
    let last = performance.now();
    let raf = requestAnimationFrame(function draw(t) {
      const spills = game.lastSpill?.n ?? 0;
      if (spills > seen) scene.spill();
      seen = spills;
      scene.mood = mood;
      scene.roomy = roomy;
      scene.water = game.water;
      scene.heat = Math.min(1, game.heat);
      scene.level = Math.max(0, (game.db + 60) / 60);
      scene.setBox(slot.getBoundingClientRect());
      scene.frame(Math.max(0, t - last) / 1000);
      last = t;
      raf = requestAnimationFrame(draw);
    });
    return () => cancelAnimationFrame(raf);
  });
</script>

<div class="slot" bind:this={slot} role="img" aria-label={`Glasset er ${Math.round(game.water * 100)} % fullt`}></div>
<canvas bind:this={canvas} aria-hidden="true"></canvas>

<style>
  .slot { width: 100%; height: 100%; min-height: 20rem; }
  canvas { position: fixed; inset: 0; width: 100vw; height: 100vh; height: 100dvh; pointer-events: none; }
  @media (max-width: 800px), (max-height: 500px) {
    .slot { min-height: 0; }
  }
</style>
