<script lang="ts">
  import { game } from '../lib/game.svelte';
  import { LIMITS } from '../lib/session';

  const [min, max] = LIMITS.thresholdDb;
  const share = (db: number) => Math.min(1, Math.max(0, (db - min) / (max - min)));
  const loud = $derived(game.db > game.settings.thresholdDb);
</script>

<div class={["meter", { loud, idle: !game.listening }]} style:--level={share(game.db)} style:--peak={share(game.peakDb)} style:--limit={share(game.settings.thresholdDb)}>
  <div class="track"><div class="paint"></div><div class="peak"></div></div>
  <div class="limit" aria-hidden="true"><span>GRENSE</span></div>
  <input
    type="range" {min} {max} step="1" value={game.settings.thresholdDb}
    aria-label="Støygrense"
    aria-valuetext={`${Math.round(share(game.settings.thresholdDb) * 100)} %`}
    oninput={(e) => game.update({ thresholdDb: e.currentTarget.valueAsNumber })}
  />
</div>

<style>
  .meter { position: relative; height: 3.4rem; margin-top: 1.7rem; }
  .track {
    position: absolute; inset: 0; overflow: hidden;
    background: #1c1729; border: 4px solid var(--ink); border-radius: 0.8rem;
    outline: 4px solid #fff;
  }
  .paint {
    position: absolute; inset: 0.3rem;
    background: linear-gradient(90deg, var(--green), var(--cyan) 35%, var(--yellow) 60%, var(--orange) 78%, var(--pink));
    mask: repeating-linear-gradient(105deg, #000 0 0.75rem, transparent 0.75rem 1rem);
    clip-path: inset(0 calc(100% - var(--level) * 100%) 0 0);
  }
  .peak { position: absolute; top: 0.3rem; bottom: 0.3rem; width: 5px; background: #fff; left: calc(var(--peak) * 100% - 5px); }
  .limit {
    position: absolute; top: -0.6rem; bottom: -0.6rem; width: 0.7rem; translate: -50% 0;
    left: calc(var(--limit) * 100%);
    background: #fff; border: 3px solid var(--ink); border-radius: 0.4rem; pointer-events: none;
  }
  .limit span {
    position: absolute; bottom: calc(100% - 0.1rem); left: 50%; translate: -50% 0; rotate: -3deg;
    font: 0.85rem var(--block); color: var(--ink); background: var(--yellow);
    border: 3px solid var(--ink); border-radius: 0.3rem; padding: 0 0.4rem;
  }
  .loud .limit, .loud .limit span { background: var(--pink); }
  .idle .paint, .idle .peak { opacity: 0.25; }
  /* The invisible thumb is what a finger must hit on iOS. The input sticks out half a thumb on each side, so its centre follows the limit marker. */
  input {
    --thumb: 3rem;
    position: absolute; inset: -1.7rem calc(var(--thumb) / -2) -0.6rem; width: calc(100% + var(--thumb)); height: calc(100% + 2.3rem);
    margin: 0; opacity: 0; cursor: ew-resize; appearance: none; touch-action: pan-y;
  }
  input::-webkit-slider-runnable-track { height: 100%; }
  input::-webkit-slider-thumb { appearance: none; width: var(--thumb); height: 100%; }
  input::-moz-range-thumb { width: var(--thumb); height: 100%; border: 0; }
  .meter:has(input:focus-visible) .limit { outline: 4px solid var(--cyan); outline-offset: 2px; }
</style>
