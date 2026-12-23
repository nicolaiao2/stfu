<script lang="ts">
  import { game } from '../lib/game.svelte';
  import { formatClock, LIMITS, shortestBreakMs } from '../lib/session';

  const s = $derived(game.settings);
  const minutes = $derived(Math.max(1, Math.ceil((game.plannedEnd - game.now - 500) / 60_000)));
  const spills = $derived(Math.ceil((s.maxExtraMin * 60) / s.spillSec));
  const shortestBreak = $derived(shortestBreakMs(s, game.session?.addedMs));
  let clockError = $state(false);

  type NumberKey = 'breakMin' | 'spillSec' | 'maxExtraMin' | 'holdSec' | 'cooldownSec';

  function change(key: NumberKey, input: HTMLInputElement) {
    if (Number.isFinite(input.valueAsNumber)) game.update({ [key]: input.valueAsNumber });
    // The stored value can be limited or unchanged, so show what is actually used.
    input.value = String(game.settings[key]);
  }

  function changeMinutes(input: HTMLInputElement) {
    game.setMinutes(input.valueAsNumber);
    clockError = false;
    input.value = String(minutes);
  }

  function changeClock(input: HTMLInputElement) {
    clockError = !game.setClock(input.value);
    if (clockError) input.value = formatClock(game.plannedEnd);
  }
</script>

{#snippet field(key: NumberKey, label: string, unit: string, step = 1)}
  <label>
    <span>{label}</span>
    <span class="box">
      <input type="number" min={LIMITS[key][0]} max={key === 'maxExtraMin' ? s.breakMin : LIMITS[key][1]} {step} value={s[key]} onchange={(e) => change(key, e.currentTarget)} />
      {unit}
    </span>
  </label>
{/snippet}

<div class="fields">
  <div class="time">
    <label>
      <span>Pause om</span>
      <span class="box big">
        <input type="number" min="1" max="240" value={minutes} onchange={(e) => changeMinutes(e.currentTarget)} /> min
      </span>
    </label>
    <span class="or">eller</span>
    <label>
      <span>Pause klokka</span>
      <span class="box big"><input type="time" value={formatClock(game.plannedEnd)} onchange={(e) => changeClock(e.currentTarget)} /></span>
    </label>
  </div>
  {#if clockError}<p class="error" role="alert">Det klokkeslettet har allerede vært.</p>{/if}

  <div class="grid">
    {@render field('breakMin', 'Pausens lengde', 'min')}
    {@render field('spillSec', 'Straff per søl', 'sek')}
    {@render field('maxExtraMin', 'Maks straff', 'min')}
  </div>
  <p class="sum">Glasset kan søle <b>{spills} {spills === 1 ? 'gang' : 'ganger'}</b>.
    {#if shortestBreak > 0}Straffen spiser av pausen, som blir minst <b>{Math.floor(shortestBreak / 6000) / 10} min</b>.{/if}
  </p>
  {#if shortestBreak <= 0}
    <p class="warning" role="status">
      <b>Obs! Klassen kan miste hele pausen.</b> Med full straff varer timen til {formatClock(game.plannedEnd + s.breakMin * 60_000)}, og da er pausen over.
      Sett maks straff lavere enn pausens lengde for å sikre litt pause.
    </p>
  {/if}

  <details>
    <summary>Avansert</summary>
    <div class="grid two">
      {@render field('holdSec', 'Bråk må vare i', 'sek', 0.1)}
      {@render field('cooldownSec', 'Ro mellom søl', 'sek')}
    </div>
    <label class="check"><input type="checkbox" checked={s.sound} onchange={(e) => game.update({ sound: e.currentTarget.checked })} /> Spill lyd når vannet renner</label>
  </details>
</div>

<style>
  .fields { display: grid; gap: 0.9rem; }
  label { display: grid; gap: 0.25rem; font-weight: 700; font-size: 0.9rem; }
  .time { display: flex; align-items: end; gap: 0.8rem; flex-wrap: wrap; }
  .or { font: 1.3rem var(--marker); padding-bottom: 0.7rem; color: #a3104f; rotate: -6deg; }
  .grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.8rem; }
  .two { grid-template-columns: repeat(2, minmax(0, 1fr)); margin-top: 0.7rem; }
  .box {
    display: flex; align-items: center; gap: 0.3rem; background: #fff; border: 3px solid var(--ink);
    border-radius: 0.5rem; padding: 0.3rem 0.6rem; font-weight: 500;
  }
  .box:focus-within { outline: 4px solid var(--cyan); }
  .box input { width: 100%; min-width: 0; border: 0; outline: 0; background: none; font-weight: 800; font-size: 1.15rem; }
  .big input { font: 1.7rem var(--block); }
  .big input[type='number'] { width: 5.4rem; }
  .big input[type='time'] { width: 8.6rem; }
  .sum { font-size: 0.9rem; line-height: 1.4; }
  .warning { font-size: 0.9rem; line-height: 1.35; background: var(--yellow); border: 3px solid var(--ink); border-radius: 0.5rem; padding: 0.5rem 0.7rem; }
  .error { color: #a3104f; font-weight: 700; }
  summary { font-weight: 700; cursor: pointer; }
  .check { display: flex; align-items: center; gap: 0.5rem; margin-top: 0.8rem; }
  .check input { width: 1.2rem; height: 1.2rem; accent-color: var(--pink); }
  /* Three fields side by side need the room for three digits. */
  @media (max-width: 500px) {
    .grid { gap: 0.5rem; align-items: end; }
    .grid .box { padding-inline: 0.3rem; gap: 0.15rem; }
    .grid input { appearance: textfield; }
    .grid input::-webkit-inner-spin-button { display: none; }
  }
</style>
