# 🥛 Quiet Break (`stfu` — *Sound Then Fill Up*)

An interactive classroom noise monitor built with [Streamlit](https://streamlit.io/).
A virtual glass of water drains faster when the room gets noisy, using live
microphone input via WebRTC. Whatever water is left when class ends decides how
long the break is.

## How it works

- **Setup page** — the teacher picks class duration, starting water volume, noise
  sensitivity, the loud-noise spill penalty, and a maximum break time.
- **Live class page** — the microphone is sampled through WebRTC, an RMS-based
  loudness level drains (and occasionally spills) the glass, and the UI
  auto-refreshes a couple of times per second.
- **Break time** — remaining water (ml) maps to break minutes, capped at the
  configured maximum.

## Requirements

- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) for dependency management
- A microphone, and a browser that grants it permission

## Getting started

```bash
make sync     # create .venv and install dependencies (uv sync)
make serve    # run the app at http://localhost:8501
```

Or directly with uv:

```bash
uv sync
uv run streamlit run app.py
```

## Make targets

| Target         | Description                                  |
| -------------- | -------------------------------------------- |
| `make sync`    | Create the virtualenv and install deps       |
| `make serve`   | Run the Streamlit app locally                |
| `make test`    | Run the test suite (`pytest`)                |
| `make lint`    | Check code style with `ruff`                 |
| `make format`  | Auto-format code with `ruff`                 |
| `make clean`   | Remove the virtualenv and caches             |

`make install` / `make run` are aliases for `sync` / `serve`.

## Project layout

```
stfu/
├── app.py                  # Streamlit entrypoint + router
├── stfu/
│   ├── state.py            # Session-state initialization
│   ├── audio/              # NoiseProcessor (RMS loudness) + sounds
│   ├── servers/ice.py      # WebRTC ICE-server fetching
│   └── ui/                 # Glass SVG rendering + setup/class pages
├── tests/                  # pytest suite
├── pyproject.toml          # Project metadata & dependencies (uv)
└── Makefile                # Common dev commands
```

## Development

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`. Run tests
with `make test` and lint/format with `make lint` / `make format`.
