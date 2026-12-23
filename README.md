# STFU 🥛

**Stille Tid For Undervisning.** En nedtelling til pause for klasserommet. Bråker klassen for lenge, velter glasset, vannet renner ut, og pausen starter senere.

## Slik brukes den

1. Skriv hvor lenge det er til pause, eller når pausen starter. Det går fint å begynne midt i timen.
2. Slå på mikrofonen med maskinen der den skal stå, og dra **Grense** til like over det som er greit.
3. Trykk **Start** og vis siden på storskjermen.

Korte lyder teller ikke. Bråket må vare en stund (1,5 sekunder fra start), og etter hvert søl er det en kort pause før neste. Alt kan endres underveis under **Innstillinger**. Bruk **Pause lytting** når klassen skal ha gruppearbeid, eller når læreren snakker.

Pausen slutter alltid til planlagt tid, så straffen gjør den kortere. Når glasset er tomt, er maks straff nådd.

Lyden måles bare i nettleseren. Ingenting blir tatt opp eller sendt noe sted.

## Development

Svelte, Vite and TypeScript, built to static files. Requires Node 22.12 or newer.

```bash
npm install
npm run dev      # http://localhost:5173
npm test         # timer and noise rules
npm run check    # types
npm run build    # output in dist/
npm run e2e      # browser checks and screenshots; needs a build and Google Chrome
```

`AGENTS.md` describes the rules, file layout and visual direction. The old Streamlit version is available under the git tag `streamlit-final`.

## Hosting on Cloudflare Workers

Microphone access requires HTTPS, which Cloudflare provides. The site is served as static files, configured in `wrangler.jsonc`.

The GitHub repository is connected in the Cloudflare dashboard, so every push to `main` publishes a new version. Build command: `npm run build`. Deploy command: `npx wrangler deploy`.
