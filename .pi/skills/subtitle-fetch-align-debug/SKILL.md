---
name: subtitle-fetch-align-debug
description: Debug fetched subtitle issues — wrong, rejected, or mis-timed subtitles. Covers provider fetching, validation scoring, ilass/xcorr alignment, and dialogue/non-dialogue classification in crates/mt-fetch.
---

# Subtitle Fetch & Align Debug

Specialist for the subtitle fetch + validation + alignment path. The
whole path lives in `crates/mt-fetch` (plus `mt-subtitles` for
parsing/model). It runs in parallel across files — it does NOT touch the
GPU.

## The path, in order

```text
discover media identity (mt-discovery)
  → fetch candidates from providers (fetcher.rs, providers/)
  → validate vs the English reference (validator.rs, scoring.rs)
  → keep every candidate scoring ≥ 0.8 (multiple tracks allowed)
  → align to the video timeline (align_ilass.rs → align.rs xcorr fallback)
```

## Module map

- `providers/` — AnimeSub, Podnapisi, NapiProjekt, OpenSubtitles. Each
  is **external + rate-limited**; `rate_limiter.rs` + `retry.rs` gate
  them. A provider returning nothing is often a rate-limit/backoff or a
  changed remote HTML/API, not a bug in our parsing.
- `validator.rs` + `scoring.rs` — score a fetched sub against the
  English reference by **timing overlap**. ≥ 0.8 → kept.
- `style_classifier.rs` — **structural** dialogue detection: positioning
  ratio (`\pos()`/`\move()`), text length (karaoke = 1-3 chars), event
  density. NOT keyword-based — don't "fix" it with a style-name list.
- `align_ilass.rs` — primary alignment via the vendored ilass DP engine
  (split penalties). `align.rs` — cross-correlation fallback. Handles
  small offsets (1-3 s), large (60-90 s+, OP/ED removal), and piecewise.

## Diagnostic flow

### "No Polish subs found"

1. Did discovery get the right identity? Bad title/season/episode parse
   means every provider query misses. Check `mt-discovery` output from
   pure-Rust `parser.rs` / `rust_parser.rs` (`anitomy-pure` + regex).
2. Did a provider return candidates at all? If all empty, suspect
   rate-limit/backoff (`retry.rs`) or a remote-format change in that one
   `providers/<x>.rs`. Test providers in isolation.

### "A good sub was rejected" (scored < 0.8)

Known weak spot: **files whose non-dialogue events (signs/karaoke)
precede the first dialogue line** skew the timing-overlap score. Check
whether leading non-dialogue events are dragging the score down before
blaming the file.

### "Subs show but are offset from the video"

1. Constant offset across the whole file = encode start-point diff (1-3
   s) or OP/ED removal (60-90 s+). A known static-offset case is on
   Konosuba S1E1.
2. Did ilass run or did it fall back to xcorr? The fallback is coarser.
   If ilass failed, find out why (vendored engine built? `mise run build`
   builds `vendor/ilass`).
3. Offset varies within the file → piecewise alignment needed; confirm
   the pre-OP / post-OP segmentation.

### "Wrong lines treated as dialogue (or vice-versa)"

`style_classifier.rs`. Inspect the actual event properties
(positioning, length, density) for the misclassified lines rather than
reaching for a style-name match.

## Reproducing

These stages are deterministic and CPU-only — narrow with
`cargo test -p mt-fetch <test>` or `cargo test -p mt-subtitles <test>`.
Use a real `.ass`/`.srt` fixture; don't hit live providers in a loop to
reproduce a parsing bug — capture one response and test against it.

## What you return

```text
Stage:      discovery | fetch | validate | align | classify
Cause:      <inference + the test/output evidence>
Module:     <file:func>
Fix:        <concrete change>
Confidence: <high | medium | low>
```

## What you don't do

- Don't hammer live providers to reproduce — respect the rate limiter;
  capture a fixture and test offline.
- Don't replace the structural classifier with a keyword list.
- Don't lower the 0.8 keep-threshold to "make a sub pass" without
  understanding why it scored low — fix the scoring input, not the bar.
- Don't push changes; localize and hand back.
