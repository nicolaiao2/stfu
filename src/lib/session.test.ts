import { describe, expect, it } from 'vitest';
import {
  addSpill, breakEndsAt, clockToMs, DEFAULTS, endsAt, formatTime, newGate,
  newSession, normalizeSettings, parseSession, shortestBreakMs, stepGate, waterLeft,
} from './session';

const MIN = 60_000;
const s = { ...DEFAULTS, breakMin: 15, spillSec: 15, maxExtraMin: 1 };

describe('session', () => {
  it('adds time per spill, stops at the maximum, and keeps the end of the break fixed', () => {
    let x = newSession(0, 45 * MIN);
    expect(waterLeft(x, s)).toBe(1);
    x = addSpill(x, s);
    expect(endsAt(x)).toBe(45 * MIN + 15_000);
    expect(waterLeft(x, s)).toBe(0.75);
    for (let i = 0; i < 10; i++) x = addSpill(x, s);
    expect(x.addedMs).toBe(MIN);
    expect(x.spills).toBe(4);
    expect(waterLeft(x, s)).toBe(0);
    expect(breakEndsAt(x, s)).toBe(60 * MIN);
  });

  it('only adds what is left when a spill is larger than the remaining water', () => {
    const x = addSpill(addSpill(newSession(0, MIN), { ...s, spillSec: 40 }), { ...s, spillSec: 40 });
    expect(x.addedMs).toBe(MIN);
  });

  it('keeps added time when the maximum is lowered mid-class', () => {
    let x = newSession(0, MIN);
    for (let i = 0; i < 4; i++) x = addSpill(x, { ...s, maxExtraMin: 5, spillSec: 30 });
    expect(waterLeft(x, s)).toBe(0);
    expect(addSpill(x, s)).toBe(x);
    expect(x.addedMs).toBe(2 * MIN);
  });
});

describe('shortest break', () => {
  it('is what the maximum penalty leaves, and nothing when the penalty is as long as the break', () => {
    expect(shortestBreakMs({ ...s, maxExtraMin: 5 })).toBe(10 * MIN);
    expect(shortestBreakMs({ ...s, maxExtraMin: 15 })).toBe(0);
  });

  it('counts time already added when the maximum or the break is shortened mid-class', () => {
    expect(shortestBreakMs({ ...s, maxExtraMin: 5 }, 12 * MIN)).toBe(3 * MIN);
    expect(shortestBreakMs({ ...s, breakMin: 10, maxExtraMin: 5 }, 12 * MIN)).toBe(0);
  });
});

describe('settings', () => {
  it('limits added time to the break length and survives bad stored data', () => {
    expect(normalizeSettings({ breakMin: 5, maxExtraMin: 20 }).maxExtraMin).toBe(5);
    expect(normalizeSettings({ minutes: 'x', holdSec: null, thresholdDb: NaN })).toEqual(DEFAULTS);
    expect(normalizeSettings(null)).toEqual(DEFAULTS);
  });

  it('rejects damaged stored sessions', () => {
    const x = newSession(0, MIN);
    expect(parseSession(JSON.parse(JSON.stringify(x)))).toEqual(x);
    expect(parseSession({ plannedEnd: 'soon' })).toBeNull();
    expect(parseSession(null)).toBeNull();
  });

  it('turns a clock time into a moment later today', () => {
    const now = new Date(2026, 0, 5, 9, 30).getTime();
    expect(clockToMs('10:15', now)).toBe(new Date(2026, 0, 5, 10, 15).getTime());
    expect(clockToMs('09:00', now)).toBeNull();
    expect(clockToMs('', now)).toBeNull();
  });

  it('formats time rounded up, so 0:00 means finished', () => {
    expect(formatTime(45 * MIN)).toBe('45:00');
    expect(formatTime(61_001)).toBe('1:02');
    expect(formatTime(-5)).toBe('0:00');
  });
});

describe('noise gate', () => {
  /** Runs [loud, milliseconds] stretches at 20 readings per second and returns when spills fired. */
  function run(parts: [boolean, number][], gate = newGate()) {
    const fired: number[] = [];
    let t = 0;
    for (const [loud, ms] of parts) {
      for (const end = t + ms; t < end; ) {
        t += 50;
        const r = stepGate(gate, loud, t, { holdSec: 1.5, cooldownSec: 5 });
        gate = r.gate;
        if (r.fired) fired.push(t);
      }
    }
    return fired;
  }

  it('ignores short blips, also repeated ones', () => {
    expect(run([[true, 1000], [false, 3000]])).toEqual([]);
    expect(run(Array.from({ length: 20 }, (_, i): [boolean, number] => [i % 2 === 0, 600]))).toEqual([]);
  });

  it('fires on sustained noise with short gaps, as in speech', () => {
    expect(run([[true, 800], [false, 150], [true, 1500]])).toHaveLength(1);
  });

  it('waits for the cooldown and then needs sustained noise again', () => {
    const fired = run([[true, 14_000]]);
    expect(fired).toHaveLength(2);
    expect(fired[1] - fired[0]).toBeGreaterThanOrEqual(6400);
  });

  it('does not count a gap in readings as noise', () => {
    const a = stepGate(newGate(), true, 1000, s).gate;
    expect(stepGate(a, true, 60_000, s).fired).toBe(false);
  });
});
