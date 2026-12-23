# STFU (Stille Tid For Undervisning)

A static website a teacher runs on a classroom projector. It counts down to the break. Sustained noise adds time to the countdown, spills water from a glass and sprays STFU across the screen. The audience is 14-16-year-olds, so it should be funny and look great. All interface text is Norwegian (bokmål).

## Behaviour that must stay true

- **Time:** the teacher sets the break as minutes left or as a clock time, and can change every setting during class without stopping the timer. Time already added is kept.
- **Break:** it always ends at its originally planned time, so added time shortens it. Maximum added time can never exceed the break length.
- **Noise:** the level must stay above the threshold for `holdSec` to count. Quiet moments drain that build-up, so coughs and bumps do not trigger a spill. A cooldown follows every spill.
- **Glass:** it starts full and only loses water. Water left = 1 - added time / maximum. When it is empty, no more time is added and no STFU is shown.
- **Pause lytting:** stops noise from counting while the countdown continues.
- **Clock:** calculate from timestamps, never by counting ticks. Sleep, hidden tabs and reloads must not shift the time.
- **Privacy:** audio is measured in the browser and never recorded or sent anywhere. There is no backend and no analytics.

## Layout

- `src/lib/session.ts`: all timer, spill and noise-gate rules as pure functions, tested in `session.test.ts`
- `src/lib/mic.ts` and `public/level-worklet.js`: microphone and loudness measurement on the audio thread
- `src/lib/game.svelte.ts`: the shared app state that connects microphone, rules and screens
- `src/lib/scene.ts`: canvas animation of the glass, water and puddle
- `src/lib/wall.ts`: the painted brick wall
- `src/components/`: the setup, class and break screens and their parts
- `e2e/run.mjs`: runs the built site in Chrome with fake microphone audio and saves screenshots in `e2e/out/`

## Commands

```bash
npm install
npm run dev      # http://localhost:5173
npm test         # rules
npm run check    # types
npm run build    # output in dist/
npm run e2e      # needs a build and Google Chrome
```

## Visual direction

The visuals are the main point of the project. Put real effort into them, and look at screenshots before calling visual work finished.

- A graffiti wall at night: brick, neon spray paint, drips, stickers and marker lettering. Forms sit on pasted-up paper, so they stay easy to read.
- The glass is the hero, a sticker-style character with a thick outline and a face that reacts to the noise.
- Fonts are self-hosted and must support æ, ø and å.
- Respect `prefers-reduced-motion`, and never flash more than three times per second.

## Screens

Every interface change must work on all three. Check the screenshots for each before calling it finished.

- **Phone (from 360 px wide, portrait and landscape):** the class and break screens show everything without scrolling or overlap. Controls are easy to hit with a thumb, and nothing depends on hover.
- **PC (1280x720 to 1920x1080):** use the space, so the glass and timer grow with the screen.
- **Projector (often 1280x720 in a lit room):** black turns grey and dark colours blend together. The timer must be readable from the back row. Text and anything that carries meaning needs a contrast of at least 4.5:1, and 7:1 for the timer and status text. Never rely on glow, thin lines, small dark-on-dark details or colour alone.

`npm run e2e` checks fit and overlap on phones only. It does not measure contrast, so check that yourself. Add new screens or states to its phone and 1920x1080 screenshots.

## Working here

- Keep dependencies minimal and leave out features nobody asked for.
- Put new rules in `session.ts` with a test, not in components.
- Work is done when tests, type check, build and `npm run e2e` pass, and the screenshots look right.
