# ONBOARDING — what can you do / how do I run it

The skimmable capability index for a newcomer (human or AI agent). For the
denser tooling map, gotchas, and per-workflow how-tos, read [`AGENTS.md`](AGENTS.md).

## What this is

A local English→Polish video subtitle translator — **pure Rust, zero Python**.
Point it at an MKV/MP4 (or a directory) and it produces new files with as many
Polish subtitle tracks as it can find or make: identify the media, extract the
English track (text or OCR), search subtitle providers, validate + align
fetched Polish subs, fall back to AI translation, and mux everything back in.

**Architecture:** a Rust Cargo workspace (`crates/mt-*`). Translation uses the
Apple Translation framework on macOS (Swift bridge, compiled on demand). OCR
uses Apple Vision (Swift bridge). Inpainting uses a pure Rust Telea algorithm.
Everything is native — no CPython, no PyO3, no Python scripts.

## Quick start

```sh
mise trust
mise bootstrap                       # Packages + tools + submodules + release binary
mise run translate ~/Downloads/anime --dry-run
```

Prerequisites: [`mise`](https://mise.jdx.dev), plus Homebrew and the Xcode
Command Line Tools on macOS. Rust 1.96 with rustfmt/clippy, nightly rustfmt,
git-lfs, yt-dlp, and the formatting tools are pinned in `mise.toml` and
`mise.lock`; FFmpeg and pkgconf come from `[bootstrap.packages]`. Burned-in-subtitle
OCR needs macOS Apple Silicon. Translation and ASR transcription require macOS
26+ (Apple Translation + SpeechAnalyzer).

## Subagents

Tracked under `.pi/skills/` — invoke via the Skill tool or subagent delegation.

| Agent                            | When to use                                                                                        | When NOT                                             |
| -------------------------------- | -------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| **`gate-verify`**                | After edits: run the full gate (`mise run check` + `mise run test`), report green or the exact failing gate. | When you just want to make a fix.                    |
| **`ml-stage-debug`**             | A translation/OCR/inpainting stage misbehaves at runtime (all pure Rust — no Python).              | CLI/TUI bugs (use the main agent).                   |
| **`subtitle-fetch-align-debug`** | Fetched subs wrong/rejected/mis-timed: providers, validation, alignment, dialogue classification.  | Anything ML/GPU (use `ml-stage-debug`).              |
| **`benchmark-runner`**           | Audit stored benchmark results in git for regressions after a refactor. Read-only.                 | General correctness checks (use `gate-verify`).      |

## mise tasks

Run `mise tasks` for the live list. Key tasks:

| Task                       | Purpose                                                                    | DESTRUCTIVE?                   |
| -------------------------- | -------------------------------------------------------------------------- | ------------------------------ |
| `setup`                    | Bootstrap a fresh checkout: submodules + release binary.                    |                                |
| `build`                    | Release binaries + vendored ilass alignment engine.                         |                                |
| `translate <input>`        | Translate (default subcommand). `--dry-run` to preview without writing.    | with `--in-place` (overwrites) |
| `extract <input>`          | Pull subtitles out (text + OCR), no translation.                           |                                |
| `check-clippy`             | clippy `-D warnings` (mirrors CI).                                         |                                |
| `check`                    | clippy + format checks for all file types (no modifications).              |                                |
| `test`                     | Rust test suite (`cargo test --workspace`).                                |                                |
| `fix`                      | Format all, auto-fix clippy, sort Cargo.toml dependencies.                  |                                |
| `fix-clippy`               | Auto-fix clippy warnings.                                                  |                                |
| `ci`                       | `check` + `test` (CI equivalent).                                          |                                |

## The gate chain

```
mise run check  →  clippy -D warnings + formatting checks
mise run test   →  cargo test --workspace
mise run ci     =  check + test
```

Run `mise run check && mise run test` before claiming work done.


