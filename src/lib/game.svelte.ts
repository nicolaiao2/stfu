import heyUrl from '../assets/hey.mp3?inline';
import { Mic, type MicStatus } from './mic';
import {
  addSpill, breakEndsAt, clockToMs, endsAt, newGate, newSession, normalizeSettings,
  parseSession, stepGate, waterLeft, type Session, type Settings,
} from './session';

const MIN = 60_000;
const SILENCE = -100;
// Built into the script as a data URL, so the page needs no network access to load it.
const hey = Uint8Array.from(atob(heyUrl.split(',')[1]), (c) => c.charCodeAt(0)).buffer;

function load(key: string): unknown {
  try {
    return JSON.parse(localStorage.getItem(key) ?? 'null');
  } catch {
    return null;
  }
}

function save(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage can be blocked or full; the lesson still works without it.
  }
}

class Game {
  settings = $state<Settings>(normalizeSettings(load('stfu.settings')));
  session = $state<Session | null>(null);
  now = $state(Date.now());
  /** Set when the teacher chose a clock time in setup; minutes are used otherwise. */
  clock = $state<string | null>(null);

  mic = $state<MicStatus>('off');
  listening = $state(true);
  db = $state(SILENCE);
  peakDb = $state(SILENCE);
  heat = $state(0);
  lastSpill = $state<{ n: number; seconds: number } | null>(null);

  phase = $derived(!this.session ? 'setup' : this.now >= endsAt(this.session) ? 'break' : 'class');
  water = $derived(this.session ? waterLeft(this.session, this.settings) : 1);
  plannedEnd = $derived(
    this.session?.plannedEnd ??
      (this.clock ? clockToMs(this.clock, this.now) : null) ??
      this.now + this.settings.minutes * MIN,
  );

  #gate = newGate();
  #mic = new Mic((db) => this.#onLevel(db), (s) => this.#onMicStatus(s), hey);
  #wakeLock: WakeLockSentinel | null = null;

  constructor() {
    const stored = parseSession(load('stfu.session'));
    if (stored && breakEndsAt(stored, this.settings) > Date.now()) {
      this.session = stored;
      if (this.phase === 'class') void this.startMic();
      void this.#keepAwake();
    }
    setInterval(() => this.#tick(), 100);
    document.addEventListener('visibilitychange', () => {
      this.#tick();
      void this.#keepAwake();
    });
  }

  update(patch: Partial<Settings>) {
    this.settings = normalizeSettings({ ...this.settings, ...patch });
    save('stfu.settings', this.settings);
  }

  setMinutes(minutes: number) {
    if (!Number.isFinite(minutes)) return;
    if (this.session) {
      this.#setSession({ ...this.session, plannedEnd: Date.now() + Math.min(240, Math.max(1, minutes)) * MIN });
    } else {
      this.clock = null;
      this.update({ minutes });
    }
  }

  /** Returns false when the time has already passed. */
  setClock(clock: string): boolean {
    const at = clockToMs(clock, Date.now());
    if (at === null) return false;
    if (this.session) this.#setSession({ ...this.session, plannedEnd: at });
    else this.clock = clock;
    return true;
  }

  startMic() {
    return this.#mic.start();
  }

  async start() {
    if (this.mic !== 'on' && !(await this.startMic())) return;
    this.now = Date.now();
    this.#gate = newGate();
    this.lastSpill = null;
    this.listening = true;
    this.#setSession(newSession(this.now, this.plannedEnd));
    void this.#keepAwake();
  }

  reset() {
    this.#setSession(null);
    this.clock = null;
    this.lastSpill = null;
    this.#stopMic();
    void this.#wakeLock?.release();
    this.#wakeLock = null;
  }

  toggleListening() {
    this.listening = !this.listening;
    this.#gate = { ...this.#gate, heatMs: 0 };
    this.heat = 0;
  }

  #tick() {
    this.now = Date.now();
    // Nothing is measured during the break, so the browser should not show the microphone as in use.
    if (this.phase === 'break' && this.mic !== 'off') this.#stopMic();
  }

  #stopMic() {
    this.#mic.stop();
    this.#onMicStatus('off');
  }

  #setSession(session: Session | null) {
    this.session = session;
    save('stfu.session', session);
  }

  #onMicStatus(status: MicStatus) {
    this.mic = status;
    if (status !== 'on') {
      this.db = this.peakDb = SILENCE;
      this.heat = 0;
    }
  }

  #onLevel(raw: number) {
    // Rises quickly and falls slowly, so the gaps between words do not reset the meter.
    this.db += (raw - this.db) * (raw > this.db ? 0.45 : 0.12);
    this.peakDb = Math.max(this.db, this.peakDb - 0.4);

    const now = Date.now();
    const { session, settings } = this;
    if (!session || !this.listening || now >= endsAt(session) || this.water <= 0) {
      this.heat = 0;
      return;
    }
    const step = stepGate(this.#gate, this.db > settings.thresholdDb, now, settings);
    this.#gate = step.gate;
    this.heat = step.fired ? 1 : step.gate.heatMs / (settings.holdSec * 1000);
    if (step.fired) this.#spill(session, now);
  }

  #spill(session: Session, now: number) {
    const next = addSpill(session, this.settings);
    this.#setSession(next);
    this.lastSpill = { n: next.spills, seconds: Math.round((next.addedMs - session.addedMs) / 1000) };
    if (this.settings.sound) {
      // The microphone hears the sound too, so nothing counts until it is over.
      this.#gate.quietUntil = Math.max(this.#gate.quietUntil, now + this.#mic.play() * 1000 + 500);
    }
  }

  async #keepAwake() {
    if (!this.session || document.visibilityState !== 'visible' || !navigator.wakeLock) return;
    this.#wakeLock = await navigator.wakeLock.request('screen').catch(() => null);
  }
}

export const game = new Game();
