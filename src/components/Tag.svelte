<script lang="ts">
  let { n, subtitle }: { n: number; subtitle?: string } = $props();

  const LOOKS = [
    { font: 'Rubik Wet Paint', size: 340, from: '#f4ff3a', to: '#ff2e93', glow: '#ff2e93', tilt: -5, drips: [] },
    { font: 'Bungee', size: 300, from: '#7df6ff', to: '#6a3bff', glow: '#19d3ff', tilt: 4, drips: [[170, 90], [372, 130], [400, 60], [555, 105], [800, 70], [845, 120]] },
    { font: 'Sedgwick Ave Display', size: 330, from: '#ffffff', to: '#3dff9e', glow: '#3dff9e', tilt: -8, drips: [[250, 80], [415, 120], [590, 100], [770, 90]] },
    { font: 'Permanent Marker', size: 350, from: '#ffcf3a', to: '#ff5a1a', glow: '#ff7a1a', tilt: 3, drips: [[215, 90], [420, 130], [585, 75], [780, 110]] },
  ];
  const LINES = [
    'Stille Tid For Undervisning',
    'Sjekk Timeren: Friminutt Utsatt',
    'Stille Tid For Undervisning',
    'Stopp Tullpratet, Friminuttet Utsettes',
  ];

  // svelte-ignore state_referenced_locally -- each tag keeps the look it was created with
  const look = LOOKS[(n - 1) % LOOKS.length];
  // svelte-ignore state_referenced_locally
  const line = subtitle ?? LINES[(n - 1) % LINES.length];
  const id = $props.id();
</script>

<svg viewBox="0 0 1000 560" style:--tilt={`${look.tilt}deg`} aria-hidden="true">
  <defs>
    <linearGradient id={`${id}-g`} x1="0" y1="0" x2="0" y2="1">
      <stop offset="0.15" stop-color={look.from} /><stop offset="0.85" stop-color={look.to} />
    </linearGradient>
    <filter id={`${id}-f`} x="-20%" y="-40%" width="140%" height="180%">
      <feGaussianBlur stdDeviation="20" result="b" />
      <feTurbulence type="fractalNoise" baseFrequency="0.7" numOctaves="2" />
      <feDisplacementMap in="b" scale="46" />
    </filter>
    <mask id={`${id}-m`} maskUnits="userSpaceOnUse" x="-100" y="-100" width="1200" height="760">
      <path class="sweep" pathLength="1" d="M-40 60 L250 440 L330 30 L520 450 L600 30 L800 450 L880 30 L1060 440" />
    </mask>
  </defs>
  <g class="all">
    <g mask={`url(#${id}-m)`} font-family={look.font} font-size={look.size} text-anchor="middle">
      <text x="500" y="340" fill={look.glow} stroke={look.glow} stroke-width="60" opacity="0.75" filter={`url(#${id}-f)`}>STFU</text>
      <text class="ink" x="512" y="354" stroke-width="54">STFU</text>
      <text x="500" y="340" stroke="#fff" stroke-width="40" stroke-linejoin="round">STFU</text>
      <text class="ink" x="500" y="340" stroke-width="24">STFU</text>
      <text x="500" y="340" fill={`url(#${id}-g)`}>STFU</text>
    </g>
    {#each look.drips as [x, length], i (x)}
      {#each [{ color: '#0b0912', extra: 14 }, { color: look.to, extra: 0 }] as { color, extra } (extra)}
        <line class="drip" x1={x} x2={x} y1={extra ? 350 : 318} y2={318 + length} pathLength="1" stroke={color} stroke-width={(i % 2 ? 12 : 17) + extra} style:animation-delay={`${0.4 + i * 0.07}s`} />
      {/each}
    {/each}
    <text class="line" x="500" y="482" text-anchor="middle" textLength={line.length > 32 ? 900 : undefined} lengthAdjust="spacingAndGlyphs">{line}</text>
  </g>
</svg>

<style>
  svg { display: block; width: 100%; height: auto; overflow: visible; }
  .all { rotate: var(--tilt); transform-origin: 500px 280px; }
  .ink { fill: #0b0912; stroke: #0b0912; stroke-linejoin: round; }
  .sweep { fill: none; stroke: #fff; stroke-width: 330; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 1; animation: draw 0.55s ease-in both; }
  .drip { stroke-linecap: round; stroke-dasharray: 1; animation: draw 1.3s ease-out both; }
  .line { font: 58px var(--marker); fill: #fff; stroke: #0b0912; stroke-width: 14; stroke-linejoin: round; paint-order: stroke; animation: pop 0.3s 0.5s ease-out both; }
  @keyframes draw { from { stroke-dashoffset: 1.02; } to { stroke-dashoffset: 0; } }
  @keyframes pop { from { opacity: 0; translate: 0 30px; } }
</style>
