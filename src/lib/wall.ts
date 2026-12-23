const TAU = Math.PI * 2;
const PAINT = ['#ff2e93', '#19d3ff', '#f4ff3a', '#ff7a1a', '#8b5cff', '#3dff9e'];

/** Share of the screen height where the pavement starts. */
export const GROUND = 0.84;

function seeded(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Positions (share of width and height), rotation and size for the small tags left by each spill. */
const TAG_SPOTS: [number, number, number, number][] = [
  [0.93, 0.13, 0.12, 1], [0.52, 0.1, -0.1, 0.85], [0.06, 0.78, -0.14, 0.8], [0.94, 0.42, -0.2, 0.9],
  [0.5, 0.74, 0.08, 0.8], [0.3, 0.06, 0.05, 0.7], [0.95, 0.7, 0.16, 0.85], [0.05, 0.3, -0.3, 0.7],
  [0.7, 0.06, 0.04, 0.75], [0.55, 0.42, -0.22, 0.7], [0.2, 0.8, 0.06, 0.65], [0.86, 0.27, 0.2, 0.7],
];

/** Paints the whole wall. The same size and number of tags always give the same picture. */
export function paintWall(canvas: HTMLCanvasElement, tags: number) {
  const dpr = Math.min(2, devicePixelRatio || 1);
  const w = innerWidth;
  const h = innerHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const c = canvas.getContext('2d')!;
  c.scale(dpr, dpr);
  const rnd = seeded(7);
  const between = (a: number, b: number) => a + rnd() * (b - a);
  const unit = Math.max(w, h * 1.4) / 1280;
  const groundY = h * GROUND;

  // Bricks
  c.fillStyle = '#0f0c18';
  c.fillRect(0, 0, w, h);
  const bw = 84 * unit;
  const bh = 31 * unit;
  for (let row = 0; row * bh < groundY; row++) {
    for (let x = row % 2 ? -bw / 2 : 0; x < w; x += bw) {
      const y = row * bh;
      c.fillStyle = `hsl(${between(248, 272)} ${between(20, 32)}% ${between(13, 20)}%)`;
      c.beginPath();
      c.roundRect(x + 2, y + 2, bw - 4, bh - 4, 3);
      c.fill();
      c.fillStyle = 'rgb(255 255 255 / 0.045)';
      c.fillRect(x + 4, y + 3, bw - 8, 2);
      for (let i = 0; i < 5; i++) {
        c.fillStyle = `rgb(0 0 0 / ${between(0.08, 0.28)})`;
        c.fillRect(x + between(4, bw - 10), y + between(4, bh - 8), between(2, 8), between(1, 3));
      }
    }
  }

  function cloud(x: number, y: number, r: number, color: string, alpha: number) {
    c.save();
    c.globalAlpha = alpha;
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, color);
    g.addColorStop(0.45, `${color}99`);
    g.addColorStop(1, `${color}00`);
    c.fillStyle = g;
    c.fillRect(x - r, y - r, r * 2, r * 2);
    c.globalAlpha = Math.min(1, alpha * 1.5);
    c.fillStyle = color;
    for (let i = 0; i < 260; i++) {
      const a = rnd() * TAU;
      const d = r * (0.35 + 0.75 * Math.sqrt(rnd()) * rnd() + 0.2 * rnd());
      c.beginPath();
      c.arc(x + Math.cos(a) * d, y + Math.sin(a) * d, between(0.5, 2.1) * unit, 0, TAU);
      c.fill();
    }
    c.restore();
  }

  function drip(x: number, y: number, length: number, width: number, color: string) {
    c.strokeStyle = color;
    c.lineCap = 'round';
    c.lineWidth = width;
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(x, y + length);
    c.stroke();
    c.fillStyle = color;
    c.beginPath();
    c.arc(x, y + length, width * 0.85, 0, TAU);
    c.fill();
  }

  // Big fields of sprayed colour
  cloud(w * 0.08, h * 0.2, 330 * unit, '#ff2e93', 0.5);
  cloud(w * 0.36, h * 0.66, 380 * unit, '#5b2bff', 0.55);
  cloud(w * 0.74, h * 0.34, 430 * unit, '#00a6ff', 0.5);
  cloud(w * 0.98, h * 0.7, 300 * unit, '#ff7a1a', 0.45);
  cloud(w * 0.6, h * 0.02, 230 * unit, '#ff2e93', 0.35);

  function lettering(text: string, x: number, y: number, size: number, angle: number, font: string, fill: string, alpha: number) {
    c.save();
    c.translate(x, y);
    c.rotate(angle);
    c.globalAlpha = alpha;
    c.font = `${size}px ${font}`;
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.lineJoin = 'round';
    c.strokeStyle = '#0b0912';
    c.lineWidth = size * 0.2;
    c.strokeText(text, size * 0.05, size * 0.06);
    c.strokeStyle = fill;
    c.lineWidth = size * 0.05;
    c.strokeText(text, 0, 0);
    c.fillStyle = fill;
    c.fillText(text, 0, 0);
    c.restore();
  }

  // Old throw-ups, faded into the brick
  lettering('HYSJ!', w * 0.17, h * 0.5, 210 * unit, -0.16, '"Rubik Wet Paint"', '#ff2e93', 0.2);
  lettering('SHHH', w * 0.83, h * 0.62, 200 * unit, 0.1, '"Rubik Wet Paint"', '#f4ff3a', 0.1);
  lettering('PSST', w * 0.66, h * 0.17, 90 * unit, 0.08, '"Sedgwick Ave Display"', '#ffffff', 0.16);

  // Marker doodles: crowns, stars and arrows
  function doodle(points: [number, number][], x: number, y: number, size: number, angle: number, color: string, closed = true) {
    c.save();
    c.translate(x, y);
    c.rotate(angle);
    c.globalAlpha = 0.75;
    c.strokeStyle = color;
    c.lineWidth = 5 * unit;
    c.lineJoin = c.lineCap = 'round';
    c.beginPath();
    points.forEach(([px, py], i) => (i ? c.lineTo(px * size, py * size) : c.moveTo(px * size, py * size)));
    if (closed) c.closePath();
    c.stroke();
    c.restore();
  }
  const crown: [number, number][] = [[-1, 0.5], [-1.1, -0.5], [-0.45, 0], [0, -0.8], [0.45, 0], [1.1, -0.5], [1, 0.5]];
  const star: [number, number][] = [[-0.6, 0.9], [0, -1], [0.6, 0.9], [-0.95, -0.25], [0.95, -0.25]];
  const arrow: [number, number][] = [[-1, 0.5], [-0.3, -0.3], [0, 0.3], [0.9, -0.5], [0.4, -0.55], [0.9, -0.5], [0.8, 0]];
  doodle(crown, w * 0.965, h * 0.27, 26 * unit, 0.15, '#f4ff3a');
  doodle(star, w * 0.03, h * 0.6, 22 * unit, 0.2, '#19d3ff');
  doodle(arrow, w * 0.46, h * 0.06, 34 * unit, 0.1, '#3dff9e', false);

  // Paint running down from the top edge
  for (let i = 0; i < 22; i++) {
    c.globalAlpha = 0.8;
    drip(rnd() * w, -8, between(12, 95) * unit, between(3, 8) * unit, PAINT[Math.floor(rnd() * PAINT.length)]);
  }
  c.globalAlpha = 1;

  // One small tag for each spill so far
  for (let i = 0; i < Math.min(tags, 60); i++) {
    const [x, y, angle, size] = TAG_SPOTS[i % TAG_SPOTS.length];
    const lap = Math.floor(i / TAG_SPOTS.length);
    const color = PAINT[(i * 5 + lap) % PAINT.length];
    const px = (x + lap * 0.03 * (i % 2 ? 1 : -1)) * w;
    const py = (y + lap * 0.045) * h;
    const font = i % 2 ? '"Sedgwick Ave Display"' : '"Rubik Wet Paint"';
    lettering('STFU', px, py, 52 * unit * size, angle, font, color, 0.95);
    drip(px - 18 * unit, py + 18 * unit, 26 * unit, 3 * unit, color);
    drip(px + 26 * unit, py + 16 * unit, 40 * unit, 2.5 * unit, color);
  }

  // Street light from above, dark corners
  const lamp = c.createRadialGradient(w * 0.64, -h * 0.1, 0, w * 0.64, h * 0.3, h * 1.15);
  lamp.addColorStop(0, 'rgb(255 226 170 / 0.22)');
  lamp.addColorStop(0.5, 'rgb(255 200 150 / 0.05)');
  lamp.addColorStop(1, 'rgb(6 4 14 / 0.6)');
  c.fillStyle = lamp;
  c.fillRect(0, 0, w, h);

  // Pavement
  const ground = c.createLinearGradient(0, groundY, 0, h);
  ground.addColorStop(0, '#393349');
  ground.addColorStop(1, '#1a1626');
  c.fillStyle = ground;
  c.fillRect(0, groundY, w, h - groundY);
  c.fillStyle = '#0b0912';
  c.fillRect(0, groundY - 5 * unit, w, 6 * unit);
  c.fillStyle = 'rgb(255 255 255 / 0.12)';
  c.fillRect(0, groundY + unit, w, 2 * unit);
  c.strokeStyle = 'rgb(0 0 0 / 0.4)';
  c.lineWidth = 3 * unit;
  for (let i = -3; i < 12; i++) {
    c.beginPath();
    c.moveTo(w * (0.5 + (i - 4.5) * 0.13), groundY);
    c.lineTo(w * (0.5 + (i - 4.5) * 0.2), h);
    c.stroke();
  }
  for (let i = 0; i < 500; i++) {
    c.fillStyle = i % 9 ? `rgb(0 0 0 / ${between(0.1, 0.4)})` : `${PAINT[i % PAINT.length]}88`;
    c.fillRect(rnd() * w, between(groundY + 6, h), between(1, 4), between(1, 2.5));
  }
}
