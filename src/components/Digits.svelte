<script lang="ts">
  let { value }: { value: string } = $props();
</script>

<span class="digits sticker-text" role="timer" aria-label={value}>
  {#each value as char, i (i)}<span class={{ colon: char === ':' }} aria-hidden="true">{char}</span>{/each}
</span>

<style>
  .digits { display: inline-flex; line-height: 0.95; filter: drop-shadow(0.045em 0.055em 0 var(--shade, var(--pink))); }
  .digits span { width: 0.7em; text-align: center; }
  .digits .colon { width: 0.36em; }
</style>
