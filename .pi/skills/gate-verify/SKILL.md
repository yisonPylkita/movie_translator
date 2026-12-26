---
name: gate-verify
description: Run the full gate chain (mise run check, mise run test) to verify Rust changes are green. Use after editing code in this repo before claiming done. Parses each gate's output and identifies exactly what failed.
---

# Gate Verify

Run the full gate chain on this repo and report whether it's GREEN or RED.

## The gate chain

```text
mise run check → clippy -D warnings + cargo +nightly fmt --check
                 + TOML/shell/Swift/JSON/import checks
mise run test  → cargo test --workspace
mise run fix   → format + clippy-fix + cargo sort
```

## Flow

1. **`mise run check`.** Bisect clippy vs fmt failures.
2. **`mise run test`.** Report failing test names.
3. **`mise run tidy-check-deps`.** Validate Cargo.toml dependency ordering.

## What you return

```text
mise run check:    <pass | fail>
mise run test:     <N passed | M failed>
deps sorted:       <pass | fail>
Overall:           GREEN | RED
```

Always cite the actual command output. Don't claim GREEN without
running all gates.
