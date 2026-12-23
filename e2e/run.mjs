// Runs the built site in Chrome with fake microphone audio and saves screenshots in e2e/out/.
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';
import { preview } from 'vite';

const OUT = new URL('./out/', import.meta.url).pathname;
mkdirSync(OUT, { recursive: true });

// Ten seconds of steady noise, looped by Chrome as if it came from a microphone.
const rate = 48_000;
const wav = Buffer.alloc(44 + rate * 20);
wav.write('RIFF', 0); wav.writeUInt32LE(36 + rate * 20, 4); wav.write('WAVEfmt ', 8);
wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
wav.writeUInt32LE(rate, 24); wav.writeUInt32LE(rate * 2, 28); wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34);
wav.write('data', 36); wav.writeUInt32LE(rate * 20, 40);
for (let i = 0; i < rate * 10; i++) wav.writeInt16LE(Math.round((Math.random() - 0.5) * 20_000), 44 + i * 2);
writeFileSync(`${OUT}noise.wav`, wav);

// The same headers as in production, so a content security policy that breaks a screen fails here.
const headers = Object.fromEntries(
  readFileSync(new URL('../dist/_headers', import.meta.url), 'utf8').split('\n').slice(1).filter(Boolean)
    .map((line) => line.trim().split(/: (.*)/s, 2)),
);
const server = await preview({ preview: { port: 4179, strictPort: true, host: '127.0.0.1', headers }, logLevel: 'error' });
const url = 'http://127.0.0.1:4179/';
const browser = await chromium.launch({
  channel: 'chrome',
  // Playwright turns these limits off; the hidden-tab check needs them as in normal use.
  ignoreDefaultArgs: ['--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'],
  args: ['--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${OUT}noise.wav`],
});

const MIN = 60_000;
const BASE = { minutes: 45, breakMin: 15, spillSec: 15, maxExtraMin: 5, thresholdDb: -35, holdSec: 1.5, cooldownSec: 5, sound: true };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** With `controlled`, `window.loud(true|false)` decides what the microphone hears. */
async function open({ settings = {}, session, controlled = true, allow = true, size = [1280, 720], reduced = false } = {}) {
  const context = await browser.newContext({
    viewport: { width: size[0], height: size[1] },
    permissions: allow ? ['microphone'] : [],
    reducedMotion: reduced ? 'reduce' : 'no-preference',
  });
  const page = await context.newPage();
  page.errors = [];
  page.on('pageerror', (e) => page.errors.push(e.message));
  page.on('console', (m) => m.type() === 'error' && page.errors.push(m.text()));
  await page.addInitScript(([settings, session, controlled, allow]) => {
    if (!sessionStorage.seeded) {
      localStorage.setItem('stfu.settings', JSON.stringify(settings));
      if (session) localStorage.setItem('stfu.session', JSON.stringify(session));
      sessionStorage.seeded = '1';
    }
    // Phones refuse media elements that play without a tap, so the sound must come from the running audio context.
    HTMLMediaElement.prototype.play = async () => { throw new DOMException('no tap', 'NotAllowedError'); };
    const start = AudioBufferSourceNode.prototype.start;
    window.soundsPlayed = 0;
    AudioBufferSourceNode.prototype.start = function (...args) {
      if (this.context.state === 'running' && this.buffer?.duration > 0.5) window.soundsPlayed++;
      return start.apply(this, args);
    };
    if (!allow) navigator.mediaDevices.getUserMedia = async () => { throw new DOMException('no', 'NotAllowedError'); };
    else if (controlled) {
      navigator.mediaDevices.getUserMedia = async () => {
        const ctx = new AudioContext();
        const tone = new OscillatorNode(ctx, { frequency: 300 });
        const gain = new GainNode(ctx, { gain: 0.001 });
        const out = ctx.createMediaStreamDestination();
        tone.connect(gain).connect(out);
        tone.start();
        window.loud = (on) => { gain.gain.value = on ? 0.5 : 0.001; };
        window.micState = () => out.stream.getAudioTracks()[0].readyState;
        window.unplug = () => out.stream.getAudioTracks()[0].dispatchEvent(new Event('ended'));
        return out.stream;
      };
    }
  }, [{ ...BASE, ...settings }, session, controlled, allow]);
  await page.goto(url);
  await page.evaluate(() => document.fonts.ready);
  return page;
}

const saved = (page) => page.evaluate(() => JSON.parse(localStorage.getItem('stfu.session')));
const shot = (page, name) => page.screenshot({ path: `${OUT}${name}.png` });
const running = (extra = {}) => {
  const now = Date.now();
  return { startedAt: now - 20 * MIN, plannedEnd: now + 25 * MIN, addedMs: 0, spills: 0, ...extra };
};
const loud = (page, on) => page.evaluate((v) => window.loud(v), on);

/** Every part of the screen must be inside the viewport, and the parts must not cover each other. */
async function fits(page, name) {
  const problems = await page.evaluate(() => {
    const parts = [...document.querySelectorAll('.stage :is(.label, .digits, .facts span, .empty, .track, .btn, h1, .verdict, .slot)')]
      .map((el) => ({ el, box: el.getBoundingClientRect(), what: `${el.className} "${el.textContent.trim().slice(0, 20)}"` }));
    const out = [];
    if (document.documentElement.scrollHeight > innerHeight) out.push(`page is ${document.documentElement.scrollHeight} px high in ${innerHeight}`);
    for (const { box, what } of parts) {
      if (box.top < 0 || box.left < 0 || box.right > innerWidth + 1 || box.bottom > innerHeight + 1) out.push(`${what} is outside`);
    }
    parts.forEach((a, i) => parts.slice(i + 1).forEach((b) => {
      const x = Math.min(a.box.right, b.box.right) - Math.max(a.box.left, b.box.left);
      const y = Math.min(a.box.bottom, b.box.bottom) - Math.max(a.box.top, b.box.top);
      if (x > 6 && y > 6) out.push(`${a.what} covers ${b.what}`);
    }));
    const slot = document.querySelector('.slot').getBoundingClientRect();
    if (Math.min(slot.width, slot.height) < 90) out.push(`glass has only ${Math.round(slot.width)}x${Math.round(slot.height)}`);
    return out;
  });
  page.errors.push(...problems.map((p) => `${name}: ${p}`));
}

/** After a reload the browser may want a click before it lets the page listen. */
async function listen(page) {
  await page.waitForFunction(() => window.loud);
  const click = page.getByRole('button', { name: 'Slå på mikrofonen' });
  await click.or(page.getByRole('slider', { name: 'Støygrense' })).waitFor();
  if (await click.isVisible()) await click.click();
  await page.getByRole('slider', { name: 'Støygrense' }).waitFor();
}

const checks = {
  async 'setup, blip, sustained noise, cooldown'() {
    const page = await open();
    await sleep(900);
    await shot(page, 'setup-off');
    await page.getByRole('button', { name: 'Slå på mikrofonen' }).click();
    await page.getByRole('slider', { name: 'Støygrense' }).waitFor();
    await shot(page, 'setup');
    await page.getByRole('button', { name: 'Start', exact: true }).click();
    await page.getByRole('timer').waitFor();
    await loud(page, true); await sleep(700); await loud(page, false); await sleep(1500);
    assert.equal((await saved(page)).spills, 0, 'a short blip must not spill');
    await shot(page, 'class-quiet');
    await loud(page, true); await sleep(1300);
    await shot(page, 'class-heat');
    await page.locator('.spray').waitFor({ timeout: 3000 });
    const shown = Date.now();
    for (const ms of [250, 600, 950, 1300, 2000]) { await sleep(Math.max(0, shown + ms - Date.now())); await shot(page, `spill-${ms}`); }
    await sleep(Math.max(0, shown + 3800 - Date.now()));
    assert.equal((await saved(page)).spills, 1, 'the cooldown must hold back a second spill');
    await sleep(3200);
    const s = await saved(page);
    assert.equal(s.spills, 2, 'continued noise must spill again after the cooldown');
    assert.equal(s.addedMs, 30_000);
    return page;
  },
  async 'real fake-device microphone'() {
    const page = await open({ controlled: false, settings: { cooldownSec: 3 } });
    await page.getByRole('button', { name: 'Start', exact: true }).click();
    await page.locator('.spray').waitFor({ timeout: 6000 });
    assert.equal((await saved(page)).spills, 1);
    assert.equal(await page.evaluate(() => window.soundsPlayed), 1, 'a spill must be heard');
    return page;
  },
  async 'phones show everything without scrolling'() {
    const sizes = [[390, 844], [390, 664], [375, 553], [360, 640], [844, 390], [750, 342], [667, 331]];
    const pages = await Promise.all(sizes.map(async (size) => {
      const name = size.join('x');
      const now = Date.now();
      const rest = await open({ size, session: { startedAt: now - 45 * MIN, plannedEnd: now - MIN, addedMs: 45_000, spills: 3 } });
      await sleep(900);
      await shot(rest, `phone-break-${name}`);
      await fits(rest, `break ${name}`);

      const page = await open({ size, session: running({ addedMs: 105_000, spills: 7 }), settings: { holdSec: 0.5, maxExtraMin: 2 } });
      await listen(page);
      await sleep(500);
      await shot(page, `phone-class-${name}`);
      await fits(page, `class ${name}`);
      await loud(page, true);
      await page.locator('.spray').waitFor();
      await sleep(900);
      await shot(page, `phone-spill-${name}`);
      await sleep(3000);
      await shot(page, `phone-empty-${name}`);
      await fits(page, `empty ${name}`);
      await page.getByRole('button', { name: 'Innstillinger' }).click();
      await page.getByText('Avansert').click();
      await sleep(400);
      await shot(page, `phone-settings-${name}`);
      await page.getByRole('button', { name: 'Ferdig' }).click();
      page.errors.push(...rest.errors);
      return page;
    }));
    pages[0].errors.push(...pages.slice(1).flatMap((p) => p.errors));
    return pages[0];
  },
  async 'empty glass stops adding time'() {
    const page = await open({ settings: { spillSec: 40, maxExtraMin: 1, cooldownSec: 1, holdSec: 0.5 }, session: running() });
    await listen(page);
    await loud(page, true); await sleep(9000);
    const s = await saved(page);
    assert.equal(s.addedMs, MIN);
    assert.equal(s.spills, 2);
    await shot(page, 'class-empty');
    return page;
  },
  async 'settings mid-class, reload, pause listening, unplug'() {
    const page = await open({ session: running({ addedMs: 105_000, spills: 7 }), settings: { holdSec: 0.5 } });
    await listen(page);
    await page.getByRole('button', { name: 'Innstillinger' }).click();
    const minutes = page.getByLabel('Pause om');
    assert.equal(await minutes.inputValue(), '25');
    await minutes.fill('10'); await minutes.press('Enter');
    await page.getByLabel('Maks straff').fill('99'); await page.getByLabel('Maks straff').press('Enter');
    assert.equal(await page.getByLabel('Maks straff').inputValue(), '15', 'added time is limited to the break');
    await sleep(500);
    await shot(page, 'class-settings');
    const before = await saved(page);
    assert.equal(before.addedMs, 105_000);
    assert.ok(Math.abs(before.plannedEnd - Date.now() - 10 * MIN) < 5000);
    await page.reload();
    await page.getByRole('timer').waitFor();
    assert.deepEqual(await saved(page), before, 'a reload must resume the same session');
    await listen(page);
    await page.getByRole('button', { name: 'Pause lytting' }).click();
    await loud(page, true); await sleep(1500);
    assert.equal((await saved(page)).spills, 7, 'nothing counts while listening is paused');
    await page.getByRole('button', { name: 'Lytt igjen' }).click();
    await sleep(1500);
    assert.equal((await saved(page)).spills, 8);
    await page.evaluate(() => window.unplug());
    await page.getByText('Mikrofonen ble koblet fra').waitFor();
    await sleep(2500);
    await shot(page, 'class-tags');
    return page;
  },
  async 'timer reaches the break'() {
    const now = Date.now();
    const page = await open({ session: { startedAt: now - 45 * MIN, plannedEnd: now + 3000, addedMs: 0, spills: 0 } });
    await page.getByRole('timer').waitFor();
    await page.waitForFunction(() => window.micState?.() === 'live');
    await page.getByRole('heading', { name: 'Pause!' }).waitFor({ timeout: 6000 });
    await sleep(1500);
    await shot(page, 'break');
    assert.equal(await page.evaluate(() => window.micState()), 'ended', 'the microphone must be off during the break');
    await page.reload();
    await page.getByRole('heading', { name: 'Pause!' }).waitFor();
    await sleep(500);
    assert.equal(await page.evaluate(() => typeof window.micState), 'undefined', 'a reload during the break must not open the microphone');
    await page.getByRole('button', { name: 'Ny økt' }).click();
    await page.getByRole('button', { name: 'Start', exact: true }).waitFor();
    assert.equal(await saved(page), null);
    return page;
  },
  async 'denied microphone gives help'() {
    const page = await open({ allow: false });
    await page.getByRole('button', { name: 'Start', exact: true }).click();
    await page.getByText('Nettleseren blokkerer mikrofonen').waitFor();
    assert.equal(await saved(page), null);
    return page;
  },
  async 'hidden tab keeps counting noise'() {
    const page = await open({ session: running() });
    await listen(page);
    const other = await page.context().newPage();
    await other.goto('about:blank'); await other.bringToFront();
    await loud(page, true); await sleep(3500);
    assert.equal((await saved(page)).spills, 1);
    return page;
  },
  async 'warns when the penalty can take the whole break'() {
    const pages = await Promise.all([[1280, 720], [1920, 1080], [360, 640], [667, 331]].map(async (size) => {
      const page = await open({ size });
      await page.getByRole('button', { name: 'Slå på mikrofonen' }).click();
      await page.getByRole('slider', { name: 'Støygrense' }).waitFor();
      const warning = page.getByText('Klassen kan miste hele pausen');
      assert.equal(await warning.count(), 0);
      await page.getByLabel('Pause om').fill('5'); await page.getByLabel('Pause om').press('Enter');
      await page.getByLabel('Maks straff').fill('15'); await page.getByLabel('Maks straff').press('Enter');
      await warning.scrollIntoViewIfNeeded();
      await sleep(500);
      await shot(page, `setup-warning-${size.join('x')}`);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'the page must not scroll sideways');
      const cut = await page.evaluate(() => [...document.querySelectorAll('.grid input')].filter((el) => el.offsetParent && el.scrollWidth > el.clientWidth).length);
      assert.equal(cut, 0, 'numbers must not be cut off');
      await page.getByLabel('Maks straff').fill('14'); await page.getByLabel('Maks straff').press('Enter');
      await warning.waitFor({ state: 'detached' });
      return page;
    }));
    pages[0].errors.push(...pages.slice(1).flatMap((p) => p.errors));
    return pages[0];
  },
  async 'every STFU variant'() {
    const pages = await Promise.all([1, 2, 3].map(async (spills) => {
      const page = await open({ session: running({ spills, addedMs: spills * 60_000 }), settings: { holdSec: 0.3 } });
      await listen(page);
      await loud(page, true);
      await page.locator('.spray').waitFor();
      await sleep(1700);
      await shot(page, `variant-${spills + 1}`);
      return page;
    }));
    pages[0].errors.push(...pages[1].errors, ...pages[2].errors);
    return pages[0];
  },
  async 'other sizes and reduced motion'() {
    const big = await open({ size: [1920, 1080], session: running({ addedMs: 150_000, spills: 10 }) });
    const small = await open({ size: [390, 844], session: running({ addedMs: 45_000, spills: 3 }), reduced: true });
    const setup = await open({ size: [1920, 1080] });
    const long = await open({ session: { ...running(), plannedEnd: Date.now() + 125 * MIN } });
    await sleep(1500);
    await shot(big, 'class-1920'); await shot(small, 'class-phone'); await shot(setup, 'setup-1920'); await shot(long, 'class-long');
    big.errors.push(...small.errors, ...setup.errors, ...long.errors);
    return big;
  },
};

const results = await Promise.all(Object.entries(checks).map(async ([name, check]) => {
  try {
    const page = await check();
    assert.deepEqual(page.errors, [], 'no errors in the browser console');
    return [name, null];
  } catch (e) {
    return [name, e];
  }
}));
for (const [name, error] of results) console.log(error ? `FAIL ${name}\n     ${error.message}` : `ok   ${name}`);
await browser.close();
await server.close();
process.exit(results.some(([, e]) => e) ? 1 : 0);
