# Engineering Rules for `Ironboxplus/vodka`

## Build & Remote Discipline
- **NEVER run `cargo build` or `cargo test` locally.** All builds and tests run exclusively on GitHub Actions CI (`gh -R Ironboxplus/vodka ...`).
- **ONLY push to `origin` (`Ironboxplus/vodka`). NEVER push to `upstream` (`skuza-oss/vodka`).**
- Release artifacts are built with `RUSTFLAGS="-C target-cpu=x86-64-v3"`, Fat LTO, `codegen-units=1`, and verified by SHA-256 before deploying to `E:\JETB\pythons\playground\game\vodka\`.

## Zero-Cascade Incremental Shader & Pipeline Reuse Invariants
- Never invalidate ~81k cold never-drawn pipelines on performance refactors.
- Global `PASS_VERSION` is reserved for mandatory correctness/crash fixes. Routine performance optimizations bump ONLY the exact affected feature bit(s) in `HOT_PASS_VERSION` (Hot-First promotion over `drawn-pipelines.txt` + compute + quad variants).
- Pure runtime-only env switches must be listed in `pipeline/manifest.rs::RUNTIME_ONLY` so they never change `env_identity`.
- Preserve VODKA's tuned `opt.rs` (`FAST_MUL_LEGACY`, `FAST_FP`, `WIDE`, `DOM_LOADS`), `f16native`, `interphigh`, and `meshexact`; never re-enable dangerous `HOIST`/`LICM` passes.
- Always run `vodka.exe prewarm` after deploying a shader/compiler change and verify `cold_warm` stays untouched and `blobs_not_written=0`.
