<script lang="ts">
  import { game } from '../lib/game.svelte';
  import type { MicStatus } from '../lib/mic';

  const HELP: Partial<Record<MicStatus, string>> = {
    denied: 'Nettleseren blokkerer mikrofonen. Klikk på ikonet til venstre for adressen, tillat mikrofon og prøv igjen.',
    missing: 'Fant ingen mikrofon. Koble til en og prøv igjen.',
    lost: 'Mikrofonen ble koblet fra. Koble den til og prøv igjen.',
    unsupported: 'Denne nettleseren kan ikke måle lyd her. Bruk en oppdatert Chrome, Edge, Safari eller Firefox.',
    failed: 'Fikk ikke startet mikrofonen. Lukk andre programmer som bruker den, og prøv igjen.',
    suspended: 'Mikrofonen venter på et klikk fra deg.',
  };
  const text = $derived(HELP[game.mic]);
</script>

{#if text}
  <div class="help" role="alert">
    <p>{text}</p>
    <button class="btn" onclick={() => game.startMic()}>{game.mic === 'suspended' ? 'Slå på mikrofonen' : 'Prøv igjen'}</button>
  </div>
{/if}

<style>
  .help {
    display: flex; align-items: center; gap: 1rem; color: var(--ink); font-weight: 600;
    background: var(--yellow); border: 3px solid var(--ink); border-radius: 0.6rem; padding: 0.7rem 0.9rem;
  }
  .btn { flex-shrink: 0; }
</style>
