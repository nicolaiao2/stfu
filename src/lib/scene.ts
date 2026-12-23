const TAU = Math.PI * 2;
const INK = '#0b0912';
const COLUMNS = 40;
const GRAVITY = 2100;
const PAINT = ['#ff2e93', '#19d3ff', '#f4ff3a', '#ff7a1a', '#8b5cff', '#3dff9e'];

export type Mood = 'normal' | 'party';

interface Drop {
  x: number; y: number; vx: number; vy: number; r: number; floor: number; color: string | null;
}

/** Draws the glass character, its water and the puddle on a full-screen canvas. */
export class Scene {
  /** Water to show, 0 to 1. The drawn level glides towards it. */
  water = 1;
  /** How close the noise is to causing a spill, 0 to 1. */
  heat = 0;
  /** Current loudness, 0 to 1. */
  level = 0;
  mood: Mood = 'normal';
  /** Leaves space around the glass for it to lift and tip over. */
  roomy = false;

  #c: CanvasRenderingContext2D;
  #shown: number | null = null;
  #t = 0;
  #angle = 0;
  #spin = 0;
  #pour = 0;
  #burst = 0;
  #heights = new Float32Array(COLUMNS);
  #speeds = new Float32Array(COLUMNS);
  #drops: Drop[] = [];
  #look = 0;
  #lookTarget = 0;
  #nextLook = 1;
  #box = { x: 0, y: 0, w: 1, h: 1 };

  constructor(private canvas: HTMLCanvasElement, private calm: boolean) {
    this.#c = canvas.getContext('2d')!;
  }

  setBox(box: DOMRect) {
    this.#box = { x: box.x, y: box.y, w: box.width, h: box.height };
    const dpr = Math.min(2, devicePixelRatio || 1);
    const width = Math.round(innerWidth * dpr);
    const height = Math.round(innerHeight * dpr);
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.#c.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  spill() {
    if (this.calm) return;
    this.#pour = 1.15;
    for (let i = 0; i < COLUMNS; i++) this.#speeds[i] += Math.sin(i * 0.4) * 260;
  }

  frame(dt: number) {
    dt = Math.min(dt, 0.04);
    this.#t += dt;
    this.#shown ??= this.water;
    this.#shown += (this.water - this.#shown) * (this.calm ? 1 : Math.min(1, dt * 2.6));
    const size = this.roomy
      ? Math.min(this.#box.h * 0.7, this.#box.w * 0.88)
      : Math.min(this.#box.h * 0.86, this.#box.w * 1.25);
    this.#move(dt, size);
    this.#draw(size);
  }

  #move(dt: number, size: number) {
    this.#pour = Math.max(0, this.#pour - dt);
    const target = this.#pour > 0.25 ? 0.72 + 0.5 * (1 - this.water) : 0;
    this.#spin += ((target - this.#angle) * 95 - this.#spin * 10) * dt;
    this.#angle += this.#spin * dt;

    if (!this.calm) {
      const push = 40 + this.level * 420;
      this.#speeds[Math.floor(Math.random() * COLUMNS)] += (Math.random() - 0.5) * push;
    }
    const h = this.#heights;
    for (let i = 0; i < COLUMNS; i++) {
      const left = h[Math.max(0, i - 1)];
      const right = h[Math.min(COLUMNS - 1, i + 1)];
      this.#speeds[i] += ((left + right - 2 * h[i]) * 260 - h[i] * 26 - this.#speeds[i] * 2.2) * dt;
    }
    for (let i = 0; i < COLUMNS; i++) h[i] += this.#speeds[i] * dt;

    this.#nextLook -= dt;
    if (this.#nextLook < 0) {
      this.#lookTarget = [-1, -1, 0, 0.8][Math.floor(Math.random() * 4)];
      this.#nextLook = 1 + Math.random() * 2.5;
    }
    this.#look += (this.#lookTarget - this.#look) * Math.min(1, dt * 9);

    const { baseY, top } = this.#shape(size);
    if (this.#pour > 0.2 && this.#angle > 0.42) {
      const [lipX, lipY] = this.#toWorld(top * 0.97, -size, size);
      for (let i = 0; i < 9; i++) {
        this.#drops.push({
          x: lipX - Math.random() * size * 0.04, y: lipY + Math.random() * size * 0.05,
          vx: size * (Math.random() * 0.32 - 0.02), vy: size * Math.random() * 0.3,
          r: size * (0.012 + Math.random() * 0.03), floor: baseY + (Math.random() - 0.1) * size * 0.1, color: null,
        });
      }
    }
    if (this.mood === 'party' && !this.calm) {
      this.#burst -= dt;
      if (this.#burst < 0) {
        this.#burst = 0.9;
        const side = Math.random() < 0.5 ? -0.05 : 1.05;
        for (let i = 0; i < 34; i++) {
          this.#drops.push({
            x: innerWidth * side, y: innerHeight * (0.4 + Math.random() * 0.3),
            vx: (side < 0.5 ? 1 : -1) * innerWidth * (0.15 + Math.random() * 0.75), vy: -innerHeight * (0.7 + Math.random() * 0.7),
            r: size * (0.012 + Math.random() * 0.022), floor: innerHeight + 50, color: PAINT[Math.floor(Math.random() * PAINT.length)],
          });
        }
      }
    }

    const next: Drop[] = [];
    for (const d of this.#drops) {
      d.vy += GRAVITY * dt * (d.color ? 0.55 : 1);
      d.x += d.vx * dt;
      d.y += d.vy * dt;
      if (d.y < d.floor) {
        next.push(d);
      } else if (d.r > size * 0.016 && !d.color && d.vy > 0) {
        if (Math.random() < 0.55) {
          next.push({
            ...d, y: d.floor - 1, vx: (Math.random() - 0.5) * size * 2.2,
            vy: -d.vy * (0.12 + Math.random() * 0.26), r: d.r * 0.5,
          });
        }
      }
    }
    this.#drops = next.slice(-700);
  }

  /** Turns a point on the upright glass (origin at the centre of its base) into screen coordinates. */
  #toWorld(x: number, y: number, size: number): [number, number] {
    const { cx, baseY } = this.#shape(size);
    const cos = Math.cos(this.#angle);
    const sin = Math.sin(this.#angle);
    const dy = y + size / 2;
    return [cx + x * cos - dy * sin, baseY - size / 2 - this.#lift(size) + x * sin + dy * cos];
  }

  #lift(size: number) {
    return Math.max(0, this.#angle) * size * 0.16;
  }

  #shape(size: number) {
    const b = this.#box;
    return { cx: b.x + b.w * (this.roomy ? 0.4 : 0.46), baseY: b.y + b.h * 0.95, top: size * 0.36, bottom: size * 0.27 };
  }

  #draw(size: number) {
    const c = this.#c;
    const { cx, baseY, top, bottom } = this.#shape(size);
    const shown = this.#shown ?? 1;
    const line = Math.max(4, size * 0.022);
    c.clearRect(0, 0, innerWidth, innerHeight);
    c.lineJoin = c.lineCap = 'round';

    this.#puddle(cx + size * (this.roomy ? 0.5 : 0.42), baseY + size * 0.035, size, 1 - shown, line);

    c.fillStyle = 'rgb(0 0 0 / 0.45)';
    c.beginPath();
    c.ellipse(cx, baseY + line, bottom * 1.35, size * 0.04, 0, 0, TAU);
    c.fill();

    const tremble = this.calm ? 0 : Math.sin(this.#t * 62) * this.heat * size * 0.012;
    const breathe = this.calm ? 0 : Math.sin(this.#t * 2) * 0.006;
    const place = () => {
      c.translate(cx + tremble, baseY - size / 2 - this.#lift(size));
      c.rotate(this.#angle + tremble * 0.002);
      c.translate(0, size / 2);
      c.scale(1 - breathe, 1 + breathe);
    };
    const outline = () => {
      const r = size * 0.055;
      c.beginPath();
      c.moveTo(-top, -size);
      c.lineTo(-bottom - r * 0.1, -r);
      c.quadraticCurveTo(-bottom, 0, -bottom + r, 0);
      c.lineTo(bottom - r, 0);
      c.quadraticCurveTo(bottom, 0, bottom + r * 0.1, -r);
      c.lineTo(top, -size);
      c.closePath();
    };

    // White sticker edge, then the inside of the glass
    c.save();
    place();
    outline();
    c.shadowColor = 'rgb(0 0 0 / 0.5)';
    c.shadowBlur = size * 0.05;
    c.shadowOffsetY = size * 0.02;
    c.strokeStyle = '#fff';
    c.lineWidth = line * 4.2;
    c.stroke();
    c.shadowColor = 'transparent';
    c.fillStyle = '#6d66ad';
    c.fill();
    c.restore();

    // The water surface stays level with the ground while the glass tilts
    c.save();
    c.save();
    place();
    outline();
    c.restore();
    c.clip();
    const depth = size * 0.05 + shown * size * 0.83;
    const [surfaceX, surfaceY] = this.#toWorld(0, -depth, size);
    if (shown > 0.004) {
      const surface = (offset: number) => {
        const from = surfaceX - size;
        const step = (size * 2) / (COLUMNS - 1);
        c.beginPath();
        c.moveTo(from, baseY + size);
        const y = (i: number) => {
          const swell = this.calm ? 0 : Math.sin(this.#t * 2.4 + i * 0.45) * size * 0.008;
          const wave = Math.max(-size * 0.07, Math.min(size * 0.07, this.#heights[i] * size * 0.004));
          return surfaceY + wave + swell + offset;
        };
        c.lineTo(from, y(0));
        for (let i = 1; i < COLUMNS - 1; i++) {
          c.quadraticCurveTo(from + i * step, y(i), from + (i + 0.5) * step, (y(i) + y(i + 1)) / 2);
        }
        c.lineTo(from + size * 2, baseY + size);
        c.closePath();
      };
      const g = c.createLinearGradient(0, surfaceY, 0, baseY);
      g.addColorStop(0, '#3fe3ff');
      g.addColorStop(0.55, '#0fa8ff');
      g.addColorStop(1, '#2356ff');
      surface(0);
      c.fillStyle = '#d4fbff';
      c.fill();
      c.strokeStyle = INK;
      c.lineWidth = line * 0.8;
      c.stroke();
      surface(size * 0.028);
      c.fillStyle = g;
      c.fill();
      c.fillStyle = 'rgb(255 255 255 / 0.5)';
      for (let i = 0; i < 9; i++) {
        const rise = this.calm ? (i * 0.37) % 1 : (this.#t * (0.07 + (i % 4) * 0.025) + i * 0.37) % 1;
        const y = baseY - rise * (baseY - surfaceY - size * 0.06) - size * 0.02;
        c.beginPath();
        c.arc(cx + Math.sin(i * 2.4 + this.#t) * size * 0.02 + ((i * 0.61) % 1 - 0.5) * bottom * 1.8, y, size * (0.006 + (i % 3) * 0.004), 0, TAU);
        c.fill();
      }
    }
    c.restore();

    c.save();
    place();
    // Highlights
    c.strokeStyle = 'rgb(255 255 255 / 0.8)';
    c.lineWidth = size * 0.032;
    c.beginPath();
    c.moveTo(-top * 0.83, -size * 0.9);
    c.lineTo(-top * 0.73, -size * 0.52);
    c.moveTo(-top * 0.705, -size * 0.43);
    c.lineTo(-top * 0.695, -size * 0.39);
    c.stroke();
    outline();
    c.strokeStyle = INK;
    c.lineWidth = line * 1.7;
    c.stroke();
    this.#face(size, line);
    c.restore();

    // All outlines first, so nearby drops melt together
    for (const pass of [0, 1, 2]) {
      for (const d of this.#drops) {
        if (pass === 2 && d.r < size * 0.03) continue;
        const stretch = Math.min(1.8, 1 + Math.abs(d.vy) / 1800);
        c.fillStyle = pass === 0 ? INK : pass === 1 ? (d.color ?? '#19c4ff') : 'rgb(255 255 255 / 0.75)';
        c.beginPath();
        if (pass === 2) c.arc(d.x - d.r * 0.3, d.y - d.r * 0.4, d.r * 0.25, 0, TAU);
        else c.ellipse(d.x, d.y, d.r + (pass ? 0 : line * 0.55), d.r * stretch + (pass ? 0 : line * 0.55), 0, 0, TAU);
        c.fill();
      }
    }
  }

  #puddle(x: number, y: number, size: number, lost: number, line: number) {
    if (lost < 0.01) return;
    const c = this.#c;
    const w = size * (0.16 + 0.62 * Math.sqrt(lost));
    const h = w * 0.13;
    const blobs = [[0, 0, 1, 1], [-0.62, 0.25, 0.55, 0.8], [0.6, -0.15, 0.6, 0.75], [0.25, 0.6, 0.6, 0.7], [1.22, 0.35, 0.12, 0.28]];
    const fill = (grow: number, dy: number, scale: number, color: string) => {
      c.fillStyle = color;
      c.beginPath();
      for (const [bx, by, bw, bh] of blobs) {
        const ex = x + bx * w;
        const rx = bw * w * scale + grow;
        c.moveTo(ex + rx, y + by * h + dy);
        c.ellipse(ex, y + by * h + dy, rx, bh * h * scale + grow, 0, 0, TAU);
      }
      c.fill();
    };
    fill(line * 0.9, 0, 1, INK);
    fill(0, 0, 1, '#0b7fe8');
    fill(0, -h * 0.08, 0.86, '#19c4ff');
    c.strokeStyle = 'rgb(255 255 255 / 0.8)';
    c.lineWidth = line * 0.6;
    c.beginPath();
    c.ellipse(x - w * 0.2, y - h * 0.1, w * 0.45, h * 0.45, 0, Math.PI * 1.05, Math.PI * 1.5);
    c.stroke();
  }

  #face(size: number, line: number) {
    const c = this.#c;
    const y = -size * 0.5;
    const gap = size * 0.125;
    const spilling = this.#pour > 0;
    const empty = this.water <= 0 && !spilling;
    const heat = this.heat;
    c.strokeStyle = INK;
    c.lineWidth = line;

    if (this.mood === 'party') {
      // Sunglasses and a grin
      c.fillStyle = INK;
      for (const side of [-1, 1]) {
        c.beginPath();
        c.roundRect(side * gap - size * 0.115, y - size * 0.065, size * 0.23, size * 0.14, [size * 0.02, size * 0.02, size * 0.06, size * 0.06]);
        c.fill();
      }
      c.fillRect(-gap * 2, y - size * 0.065, gap * 4, size * 0.03);
      c.strokeStyle = '#ff2e93';
      c.beginPath();
      for (const side of [-1, 1]) {
        c.moveTo(side * gap - size * 0.06, y + size * 0.03);
        c.lineTo(side * gap - size * 0.015, y - size * 0.025);
      }
      c.stroke();
      c.strokeStyle = INK;
      c.fillStyle = '#fff';
      c.beginPath();
      c.moveTo(-size * 0.12, y + size * 0.14);
      c.quadraticCurveTo(0, y + size * 0.17, size * 0.12, y + size * 0.14);
      c.quadraticCurveTo(size * 0.08, y + size * 0.27, 0, y + size * 0.27);
      c.quadraticCurveTo(-size * 0.08, y + size * 0.27, -size * 0.12, y + size * 0.14);
      c.fill();
      c.stroke();
      return;
    }

    const blink = !spilling && !this.calm && heat < 0.1 && this.#t % 3.7 < 0.13;
    const open = spilling ? 1.3 : 1 + heat * 0.15;
    for (const side of [-1, 1]) {
      const x = side * gap;
      if (empty) {
        const r = size * 0.05;
        c.strokeStyle = '#fff';
        c.lineWidth = line * 1.5;
        c.beginPath();
        c.moveTo(x - r, y - r);
        c.lineTo(x + r, y + r);
        c.moveTo(x + r, y - r);
        c.lineTo(x - r, y + r);
        c.stroke();
        continue;
      }
      const rx = size * 0.083 * open;
      const ry = blink ? size * 0.008 : size * 0.1 * open;
      c.fillStyle = '#fff';
      c.beginPath();
      c.ellipse(x, y, rx, ry, 0, 0, TAU);
      c.fill();
      c.save();
      c.clip();
      const px = x + this.#look * size * 0.026 * (1 - heat);
      c.fillStyle = INK;
      c.beginPath();
      c.arc(px, y + size * 0.015, size * (spilling ? 0.026 : 0.045), 0, TAU);
      c.fill();
      c.fillStyle = '#fff';
      c.beginPath();
      c.arc(px - size * 0.014, y - size * 0.002, size * 0.013, 0, TAU);
      c.fill();
      if (!spilling && !blink) {
        // Sleepy lids when quiet, angry lids as the noise builds
        c.translate(x, y);
        c.rotate(-side * heat * 0.5);
        c.fillStyle = heat > 0.25 ? '#ff2e93' : '#7a5cff';
        c.fillRect(-size * 0.15, -size * 0.2, size * 0.3, size * (0.145 + heat * 0.035));
        c.fillStyle = INK;
        c.fillRect(-size * 0.15, -size * 0.06 + heat * size * 0.035, size * 0.3, line * 0.8);
      }
      c.restore();
      c.beginPath();
      c.ellipse(x, y, rx, ry, 0, 0, TAU);
      c.stroke();
    }

    const my = y + size * 0.17;
    c.strokeStyle = empty ? '#fff' : INK;
    c.lineWidth = line * (empty ? 1.5 : 1.15);
    c.beginPath();
    if (spilling) {
      c.ellipse(0, my + size * 0.03, size * 0.06, size * 0.08, 0, 0, TAU);
      c.fillStyle = '#7a1040';
      c.fill();
    } else if (empty) {
      c.arc(0, my + size * 0.05, size * 0.06, Math.PI * 1.15, Math.PI * 1.85);
    } else if (heat > 0.25) {
      // Gritted teeth
      const w = size * 0.1;
      const h = size * 0.055;
      c.roundRect(-w, my - h / 2, w * 2, h, h * 0.4);
      c.fillStyle = '#fff';
      c.fill();
      for (let i = -1; i <= 1; i++) {
        c.moveTo(i * w * 0.5, my - h / 2);
        c.lineTo(i * w * 0.5, my + h / 2);
      }
    } else {
      c.moveTo(-size * 0.06, my);
      c.quadraticCurveTo(size * 0.01, my + size * 0.045, size * 0.08, my - size * 0.02);
    }
    c.stroke();
  }
}
