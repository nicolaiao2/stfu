export interface Settings {
  minutes: number;
  breakMin: number;
  spillSec: number;
  maxExtraMin: number;
  thresholdDb: number;
  holdSec: number;
  cooldownSec: number;
  sound: boolean;
}

/** All times are epoch milliseconds. */
export interface Session {
  startedAt: number;
  plannedEnd: number;
  addedMs: number;
  spills: number;
}

export const DEFAULTS: Settings = {
  minutes: 45,
  breakMin: 15,
  spillSec: 15,
  maxExtraMin: 5,
  thresholdDb: -35,
  holdSec: 1.5,
  cooldownSec: 5,
  sound: true,
};

export const LIMITS = {
  minutes: [1, 240],
  breakMin: [1, 120],
  spillSec: [1, 120],
  maxExtraMin: [1, 120],
  thresholdDb: [-70, 0],
  holdSec: [0.2, 5],
  cooldownSec: [1, 60],
} as const;

const MIN = 60_000;

/** Fills in missing or invalid values with defaults and keeps every value within its limits. */
export function normalizeSettings(raw: unknown): Settings {
  const input = (raw ?? {}) as Record<string, unknown>;
  const out = { ...DEFAULTS };
  for (const key of Object.keys(LIMITS) as (keyof typeof LIMITS)[]) {
    const value = input[key];
    const [lo, hi] = LIMITS[key];
    if (typeof value === 'number' && Number.isFinite(value)) out[key] = Math.min(hi, Math.max(lo, value));
  }
  if (typeof input.sound === 'boolean') out.sound = input.sound;
  out.maxExtraMin = Math.min(out.maxExtraMin, out.breakMin);
  return out;
}

export function newSession(now: number, plannedEnd: number): Session {
  return { startedAt: now, plannedEnd, addedMs: 0, spills: 0 };
}

export function parseSession(raw: unknown): Session | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const { startedAt, plannedEnd, addedMs, spills } = raw as Record<string, unknown>;
  const all = [startedAt, plannedEnd, addedMs, spills];
  if (!all.every((v) => typeof v === 'number' && Number.isFinite(v) && v >= 0)) return null;
  return { startedAt, plannedEnd, addedMs, spills } as Session;
}

export const endsAt = (x: Session) => x.plannedEnd + x.addedMs;
export const breakEndsAt = (x: Session, s: Settings) => x.plannedEnd + s.breakMin * MIN;
/** What is left of the break if the class gets the maximum penalty. Time already added counts even when the maximum is lowered later. */
export const shortestBreakMs = (s: Settings, addedMs = 0) => Math.max(0, s.breakMin * MIN - Math.max(s.maxExtraMin * MIN, addedMs));
export const waterLeft = (x: Session, s: Settings) => Math.max(0, 1 - x.addedMs / (s.maxExtraMin * MIN));

/** Returns the same session when the glass is already empty. */
export function addSpill(x: Session, s: Settings): Session {
  const add = Math.min(s.spillSec * 1000, s.maxExtraMin * MIN - x.addedMs);
  return add > 0 ? { ...x, addedMs: x.addedMs + add, spills: x.spills + 1 } : x;
}

/** Today's moment for "HH:MM", or null when it is invalid or already past. */
export function clockToMs(clock: string, now: number): number | null {
  const m = /^(\d{1,2}):(\d{2})/.exec(clock);
  if (!m) return null;
  const at = new Date(now).setHours(Number(m[1]), Number(m[2]), 0, 0);
  return at > now ? at : null;
}

export function formatClock(ms: number): string {
  const d = new Date(ms);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

export function formatTime(ms: number): string {
  const total = Math.max(0, Math.ceil(ms / 1000));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}

export interface Gate {
  heatMs: number;
  last: number;
  quietUntil: number;
}

export const newGate = (): Gate => ({ heatMs: 0, last: 0, quietUntil: 0 });

/**
 * Takes one loudness reading. Noise builds up heat and quiet drains it at the same rate;
 * a spill fires once the heat reaches `holdSec`. Long gaps between readings count as 250 ms at most.
 */
export function stepGate(
  gate: Gate, loud: boolean, now: number, s: Pick<Settings, 'holdSec' | 'cooldownSec'>,
): { gate: Gate; fired: boolean } {
  const dt = gate.last ? Math.min(250, Math.max(0, now - gate.last)) : 0;
  if (now < gate.quietUntil) return { gate: { ...gate, heatMs: 0, last: now }, fired: false };
  const heatMs = Math.max(0, gate.heatMs + (loud ? dt : -dt));
  if (heatMs < s.holdSec * 1000) return { gate: { ...gate, heatMs, last: now }, fired: false };
  return { gate: { heatMs: 0, last: now, quietUntil: now + s.cooldownSec * 1000 }, fired: true };
}
