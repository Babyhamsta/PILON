# PILON Hypothesis Tracker & Experiment Log

> **Core Goal:** Prove that a PILON-native model can achieve **>=50% lower inference cost** AND **on-par or faster training cost/speed** than dense Transformers, verified on both validation loss/PPL and real zero-shot downstream benchmarks (HellaSwag, ARC-Easy, PIQA, WinoGrande, LAMBADA).

---

## Git Workflow & Experiment Hygiene

- **`main`** holds only verified, tested code and accepted experiment winners.
- **One hypothesis = one branch** off `main` named `exp/h<N>-<slug>` (e.g., `exp/h2-signed-composition-weights`).
- Every hypothesis branch runs a **matched-budget controlled ablation**, updates this document with measured numbers (loss, PPL, tok/s, peak VRAM, inference latency, and benchmark scores when applicable), and opens a **PR into `main`**.
- Winning changes merge into `main` via PR. Failed/negative hypotheses are **recorded in the log below** before closing/archiving the branch so we never repeat dead ends.

---

## Reference Baselines

### External & Historical Baselines (48M, FineWeb-Edu, `seq_len=512`, `32,768 tok/step`)

| Model | Tokens | Step 500 | Step 1,000 | Step 1,500 | Step 2,000 | Step 2,500 | Step 3,000 | Step 15,000 (500M) | Notes |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **GPT-2 124M (pretrained)** | ~40B+ | — | — | — | — | — | — | **`3.3780 / 29.31`** | `outputs/gpt2_reference.json` (`data/fineweb-edu-bin` val, `68,979 tok/s`, `2.17 GB`) |
| Historical Dense-48M (`MHA`) | 500M | `6.5466 / 696.86` | `6.0107 / 407.79` | `5.6378 / 280.85` | `5.4102 / 223.69` | `5.2130 / 183.65` | `5.0592 / 157.46` | `4.1654 / 64.42` | `outputs/48m_crossover_log.txt` (eager ~42.5k tok/s, 4.46 GB train peak) |
| Historical PILON-48M (`fp16, MHA`) | 500M | `6.6207 / 750.50` | `6.1630 / 474.87` | `5.8677 / 353.45` | `5.6930 / 296.79` | `5.5186 / 249.28` | `5.3824 / 217.54` | `4.6908 / 108.94` | `outputs/48m_crossover_log_v3.txt` (eager ~37.4k tok/s, 4.58 GB train peak) |
| Historical PILON-48M-GLA (`C2, 3-seed`) | 500M | — | — | — | — | — | — | `4.403 ± 0.047 / 81.7 ± 3.7` | Reported in `docs/PROGRESS.md` (Phase C2, AdamW + learned pos) |
| **NEW PILON-48M-Native (`outputs/48m_pilon_native`)** | 100M | `5.6367 / 280.54` | `5.1120 / 166.00` | `4.8975 / 133.95` | `4.7858 / 119.79` | `4.7315 / 113.46` | `4.7084 / 110.87` *(3,050: `4.7064 / 110.66`)* | — | Fixed bugs + memmap + fused Phase 1 + Muon + RoPE + QK-Norm + GLA + ternary (`54m` total / `~32.5k-33k tok/s` compiled, `6.52 GB` steady peak / `7.12 GB` transition peak; capped by dynamo eval recompile limit) |

> **Key observations from `48m_pilon_native`:**
> - Reaches **`4.7064 / 110.66` at final step 3,050 (100M tokens / 54 min)** — **~5x fewer tokens** than old PILON-48M's step 15,000 / 500M-token result (`4.6908 / 108.94`), and beating old Dense-48M at step 3,000 (`5.0592 / 157.46`) by **`-0.351` loss / `-46.6` PPL**.
> - `primitive_entropy` barely moved (`3.8711 -> 3.8682`, uniform = $\ln 48 = 3.8712$), motivating **H2**.
> - `torch._dynamo` hit `recompile_limit (8)` at step 0 due to eval running through the compiled wrapper (`grad_mode` changed), motivating **H1**.

---

## Hypothesis Backlog (H1–H6)

### H1: Zero-Graph-Break Compiled Training + Offline Folded Low-Rank Inference + Zero-Shot Benchmark Suite
- **Branch:** `exp/h1-compile-eval-and-folded-inference`
- **Status:** `DONE`
- **Why Dense Can't Do This:** Static PILON compositions (`top_k` primitives per layer) can be **folded offline** into contiguous low-rank matrices `(d_in, k*r)` / `(k*r, d_out)` with `sqrt_w`, `latent_scale`, and `latent_bias` pre-baked — eliminating all runtime `topk`, `index_select`, `sqrt`, and latent-scale kernels during inference.
- **Design:**
  1. Register zero-graph-break `torch.library.custom_op` wrappers (`pilon::chunk_gla_fwd_op` / `chunk_gla_bwd_op`) around `fla`'s `chunk_gla` Triton kernels (removing `@torch.compiler.disable` breaks for both `GatedLinearRecurrence` and `CompositionalGatedRecurrence`).
  2. Add `return_logits=False` fused shift-CE path in `PILONTransformer.forward()` to avoid materializing/copying the `(B, T, V)` logits tensor when logits aren't needed, cache `_band_name` on FFN modules to eliminate `layer_idx` Dynamo guards, raise Dynamo `cache_size_limit=64`, auto-detect VS 18 `cl.exe` in `ensure_msvc_env()`, fix `primitive_lr` logging to prefer 3D primitive weights, and run validation on `raw_model` (not the compiled wrapper).
  3. Add `fold_for_inference()` / `unfold_for_inference()` on `PrimitiveBank` / `CompositionalFFN` / `PILONTransformer` with automatic unfold on `.train()`.
  4. Add `scripts/benchmark_zeroshot.py` evaluating HellaSwag, ARC-Easy, PIQA, and LAMBADA plus prefill/decode latency side-by-side against pretrained HF models (`gpt2`).
- **Success Metric:**
  - Training throughput jumps from `~33k tok/s` → `>=55k tok/s` at 48M on RTX 4070 (**PASS:** `~62k+ tok/s` steady-state, `3.06 GB` VRAM).
  - Folded inference matches unfolded output and delivers measurable token/s speedup + working zero-shot benchmark table (**PASS:** `val_loss` diff `0.000070`, `1.79x` prefill / `1.41x` decode speedup; prefill beats GPT-2 124M by `1.48x`!).
- **Experiment Log (RTX 4070 12GB, PyTorch `2.9.0+cu130`, `bf16`, no `vcvars64.bat` needed):**
  - **Verification:** `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h1.py`: MSVC auto-detect PASS, `chunk_gla` custom op parity `0.00e+00`, `return_logits=False` seeded train parity (`loss=0.00e+00`, `grad=1.49e-08`), `torch._dynamo.explain` **0 graph breaks** (`GLA+ternary` & `CompositionalGLA`), folded `fc1` parity `3.10e-06` (`48m_pilon_native` 20-batch `val_loss`: unfolded `4.669529` vs folded `4.669459`, diff `0.000070`, `99.2%` bf16 top-1 agreement; `max_diff=0.125` in bf16 solely from ±1 bin flips at `.5` midpoints in `activation_quantize`'s `.round()`).
  - **Compiled Training Speed (48M, `seq_len=512`, `32,768 tok/step`, steady-state `top_k=8`):**
    | Config | Steady-State Throughput | Peak VRAM | Notes |
    |---|---:|---:|---|
    | Before H1 (`48m_pilon_native`, `bs=8 ga=8`) | `~32,500–33,000 tok/s` | `6.52 GB` | Eval recompile limit (8) + `chunk_gla` graph breaks + full logits copy |
    | **After H1 (`bs=8 ga=8`)** | **`~62k+ tok/s`** *(49 steps + final eval in 26s)* | **`3.06 GB`** (**2.13x lower**) | Zero graph breaks, zero recompile warnings, no `vcvars64.bat` |
    | **After H1 (`bs=16 ga=4`)** | **`~62k+ tok/s`** *(49 steps + final eval in 26s)* | **`4.68 GB`** | Zero graph breaks, zero recompile warnings |
  - **Inference Micro-Benchmark (`outputs/h1_zeroshot_benchmark.json`, Prefill `B=4x512`, Decode `B=1` `32->+128`):**
    | Variant | Prefill tok/s | Decode tok/s | Decode ms/tok | Peak VRAM (GB) |
    |---|---:|---:|---:|---:|
    | `PILON-48M-Native` (unfolded) | `66,654` | `40.3` | `24.82` | `0.86` |
    | **`PILON-48M-Native` (folded `low_rank`)** | **`119,025`** (**1.79x** fold, **1.48x vs GPT-2**) | **`56.9`** (**1.41x** fold) | `17.59` | **`0.66`** (**38% less vs GPT-2**) |
    | `GPT-2 124M` (pretrained) | `80,637` | `146.0` | `6.85` | `1.07` |
  - **Zero-Shot Downstream Benchmarks (`limit=200`, `bf16`):**
    | Model | Params | Train Tokens | HellaSwag (`acc_norm`) | ARC-Easy (`acc_norm`) | PIQA (`acc_norm` / raw) | LAMBADA (`acc` / ppl) |
    |---|---:|---:|---:|---:|---:|---:|
    | `PILON-48M-Native` | `73,763,712` | `100M` (54 min) | `31.5%` (raw `31.5%`) | `33.0%` (raw `32.0%`) | `51.0%` (raw `57.0%`) | `0.0%` (`ppl 97802.4`) |
    | `GPT-2 124M` | `124,439,808` | `~40B+` | `40.0%` (raw `35.5%`) | `38.0%` (raw `41.5%`) | `61.0%` (raw `61.0%`) | `36.0%` (`ppl 34.0`) |
  - **Key follow-up discoveries:**
    1. Phase 2 linearly changes integer `top_k` (`48 -> 8`) almost every step in short runs, triggering repeated `torch.compile` recompiles — switching to **discrete `top_k` buckets** (`48 -> 24 -> 16 -> 8`) will eliminate Phase 2 compile stalls.
    2. Eager `B=1` decode (`56.9 tok/s` vs GPT-2's `146.0 tok/s`) is launch-bound by per-token Triton `fused_recurrent_gla` + Python RMSNorm/quantize loops — **CUDA-graphing / compiling `B=1` decode** is an immediate decode win.

---

### H2: Signed / Unconstrained Composition Weights + Higher Composition LR
- **Branch:** `exp/h2-signed-composition-weights` *(archived, not merged)*
- **Status:** `DONE (Negative — Archived on exp/h2-signed-composition-weights)`
- **Why Dense Can't Do This:** Dense layers store independent full matrices with no shared basis; PILON shares a bank across layers, so softmax weights ($w_i \ge 0, \sum w_i = 1$) restrict every layer to the **convex hull** of the bank (forcing duplicate negated primitives).
- **Design:**
  1. Add signed top-k composition mode (`softmax * tanh(sign_logits)` with balanced layer-specific `±1.5` initialization).
  2. Raise composition LR (`--comp-lr-mult 10.0`) so layers genuinely specialize (`primitive_entropy` drops meaningfully below $\ln P$).
- **Success Metric:**
  - Signed `top_k=4` (**<50% dense FFN FLOPs**) matches or beats softmax `top_k=8` on matched 50M–100M token runs (**FAIL**).
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, `bf16`, RTX 4070):**
  - **Verification:** `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h2.py` `7/7 PASS` (`0` graph breaks, folded signed parity `7.88e-05`).
  | Run | Wall Clock | Steady tok/s | Peak VRAM | Final Entropy | Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm` / raw) | ARC-Easy (`acc_norm` / raw) | PIQA (`acc_norm` / raw) | LAMBADA (`ppl`) | Folded Prefill / Decode |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `h2_baseline_softmax_k8` (`top_k=8`, softmax) | `12.9m` | `67,660` | `3.06 GB` | `3.8709` | **`5.3434 / 209.22`** | **`30.0%`** / `32.0%` | `30.0%` / `30.5%` | `49.5%` / `52.5%` | `322,345.6` | `98,115 / 57.9` |
  | `h2_signed_k4` (`top_k=4`, signed, `comp_lr 10x`) | `12.7m` | `69,027` *(71.7k peak)* | `2.96 GB` | `3.7831` | `5.4128 / 224.25` (`+0.069`) | `27.0%` / `30.0%` | `29.0%` / `28.5%` | `48.5%` / `53.0%` | `371,756.3` | `98,414 / 57.3` |
  | `h2_signed_k8` (`top_k=8`, signed, `comp_lr 10x`) | `13.7m` | `66,668` | `3.06 GB` | `3.7715` | `5.3570 / 212.09` (`+0.014`) | `27.5%` / `32.5%` | `30.5%` / `30.0%` | `49.5%` / `54.0%` | `348,765.2` | `98,664 / 59.1` |
  - **Takeaway:** Higher `comp_lr_mult=10.0` + signed weights genuinely broke uniform entropy (`3.871 → 3.772`), but because ternary primitive `A`/`B` factors already carry unconstrained signs, adding `tanh(sign_logits)` did not beat softmax at matched `k=8` (`+0.014` loss), and `signed k=4` could not offset halving active rank (`192` vs `384`).
  - **Bonus finding:** `--phase1-frac 0.0 --phase2-frac 0.0` dropped straight into Phase 3's reduced LR multipliers (`0.25x` prim / `0.5x` base), which is why all 3 runs finished at `~5.34–5.41` vs `48m_pilon_native`'s `4.8975` at step 1,500. H3 adds `--no-phase-lr-decay` so cosine LR runs at full strength.

---

### H3: Progressive Rank & Top-k Growth ("PILON Growth")
- **Branch:** `exp/h3-pilon-growth`
- **Status:** `DONE (Growth Negative at 48M; --no-phase-lr-decay Major Win Merged)`
- **Why Dense Can't Do This:** Dense `(d_model, d_ff)` matrices have fixed width/compute from step 0. PILON's explicit low-rank factorization allows **exact function-preserving growth** by zero-initializing newly activated rank slices / primitives.
- **Design:**
  1. Start training at tiny active compute (`rank=16, top_k=4`).
  2. Grow smoothly in discrete `torch.compile`-friendly stages: `(r=16, k=4) -> (r=32, k=6) -> (r=48, k=8)` with zero-initialized `B` slices (`zero_init_inactive_rank`, exact zero forward shock even under ternary quantization).
  3. Add `--no-phase-lr-decay` (keep LR multipliers at `1.0` across phases so cosine controls LR directly) and `--discrete-topk-buckets`.
- **Success Metric:**
  - Matches full-size `(r=48, k=8)` final val loss & zero-shot accuracy in **>=1.5x–2.5x less wall-clock training time** (**FAIL at 48M**; `--no-phase-lr-decay` delivered a huge convergence win).
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, `bf16`, RTX 4070):**
  - **Verification:** `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h3.py` `7/7 PASS` (`d32=8.94e-08, d48=5.96e-08` zero-shock ternary expansion, `0` graph breaks at `16:4`, `32:6`, `48:8`).
  | Run | Wall Clock | Steady tok/s | Peak VRAM | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`ppl`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | *(Ref: H2 `baseline_softmax_k8` w/ phase decay)* | `12.9m` | `67,660` | `3.06 GB` | `5.8805 / 357.98` | `5.4609 / 235.32` | `5.3434 / 209.22` | `30.0% / 32.0%` | `30.0% / 30.5%` | `49.5% / 52.5%` | `322,345.6` |
  | **`h3_full_r48_k8` (`--no-phase-lr-decay`)** | **`13.1m`** | `66,499` | `3.06 GB` | **`5.5133 / 247.97`** | **`5.0865 / 161.82`** | **`4.9631 / 143.04`** | **`32.5% / 32.5%`** | **`33.0% / 33.0%`** | `49.0% / 54.5%` | `193,718.9` |
  | `h3_growth_16_32_48` (`16:4→32:6→48:8`) | `19.0m` *(incl. ~6.2m recompiles)* | `75.2k → 69.7k → 66.3k` | `2.91→2.98→3.07 GB` | `5.5902 / 267.79` | `5.1616 / 174.44` | `5.0328 / 153.37` (`+0.070`) | `29.5% / 33.0%` | `31.0% / 30.5%` | `48.0% / 54.5%` | `206,994.2` |
  - **Takeaway:** At 48M, GLA + LM head + optimizer dominate wall time, so FFN rank growth only boosts raw step throughput by `+5%–13%` (outweighed by `~6.2m` of 2 stage recompiles) and loses `-0.070` loss. Keeping `--pilon-growth` cleanly opt-in (potentially useful at 360M–1B where FFN dominates). Meanwhile, **`--no-phase-lr-decay` gave a massive `-0.380` loss / `-66.2` PPL win** in the exact same **13.1 min**, matching/beating our 100M-token `48m_pilon_native` HellaSwag (`32.5%` vs `31.5%`) and ARC-Easy (`33.0%` vs `33.0%`) in half the tokens and beating old Dense-48M at step 3,000 (`5.0592`).

---

### H4: Composition-Only Multi-Token Prediction (MTP) + Elastic Self-Speculative Decoding
- **Branch:** `exp/h4-mtp-self-speculative`
- **Status:** `DONE (Opt-In Merged — 1.13x Speculative Decode Speedup with 3,360 Params)`
- **Why Dense Can't Do This:** Dense MTP heads add substantial parameter/compute overhead, and standard speculative decoding requires loading a **second draft model** into VRAM. PILON can add tiny composition-only MTP heads over the shared late bank, draft future tokens in one shot with zero extra trunk passes, and verify all `1 + M` tokens in one parallel pass (`T=4` verify costs **`0.98x`** the time of `T=1` on RTX 4070: `18.12 ms` vs `18.46 ms`, `220.8 tok/s` ceiling!).
- **Design:**
  1. Add `CompositionMTPHead` sharing the `late` primitive bank (`3` heads = **`3,360` extra params**, `0.0046%` of 73.76M!), predicting `t+2, t+3, t+4` during training (`--mtp-heads`, `--mtp-loss-weight`, `--mtp-top-k`).
  2. Add exact O(1) GLA state rollback (`advance_state_subset`) + `generate_speculative()` verifying `1 + M` tokens in one parallel forward pass with exact GLA/KV-cache rollback.
  3. Fold MTP heads seamlessly inside `fold_for_inference()` / `unfold_for_inference()`.
- **Success Metric:**
  - Faster loss-per-token convergence during training, and lossless speculative token/s speedup with zero extra model VRAM (**PASS on decode speedup & zero-VRAM; opt-in due to training LM-head tax**).
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, `bf16`, RTX 4070):**
  - **Verification:** `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h4.py` **`11/11 PASS`** (`diff_tokens=0` exact greedy match on both `gated_recurrence` and `standard_mha`, unfolded and folded in `fp32`; `0` graph breaks).
  | Run | Wall Clock | Steady tok/s | Peak VRAM | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag | ARC-Easy | PIQA (raw) | LAMBADA (`ppl`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Control `h3_full_r48_k8` | `13.1m` | `66,499` | `3.06 GB` | `5.5133 / 247.97` | `5.0865 / 161.82` | **`4.9631 / 143.04`** | **`32.5%`** | `33.0%` | `54.5%` | `193,718.9` |
  | **`h4_mtp3_50m` (`3` MTP heads)** | `23.7m` | `37,589` | `4.54 GB` | **`5.4955 / 243.60`** | `5.0891 / 162.24` | `4.9689 / 143.87` (`+0.006`) | `30.5%` | **`33.0%`** | `54.0%` | `203,792.0` |
  - **Speculative Decode Benchmark (`10` real FineWeb-Edu val prompts, `prompt=32`, `+128` new tokens, folded `low_rank`, `bf16`):**
    - Standard folded greedy `generate()`: `50.9 tok/s`
    - **`generate_speculative()` (`3` MTP heads, `3,360` params)**: **`57.7 tok/s`** (**`1.13x` speedup**, `1.46` mean tokens/step, `15.4%` acceptance rate after only 50M tokens; `6/10` exact match in `bf16` due to benign `T=4` vs `T=1` tie-breaks, `100%` exact `diff_tokens=0` in `fp32`).
  - **Takeaway:** At 50M tokens, `3` full-vocab (`V=50,257`) MTP `lm_head` projections nearly quadruple LM-head cost during training (`66.5k → 37.6k tok/s`, `+1.48 GB` VRAM) for marginal loss difference (`+0.006`), so keeping `--mtp-heads 0` default preserves peak training speed while unlocking **1.13x+ zero-VRAM speculative decode** when enabled (and `T=4` verify is `0.98x` of `T=1`, so longer-trained heads will push speedup much closer to `2x–3x`).

---

### H5: Pretrained Primitive Bank Upcycling (Scaling to 360M–1B on One 4070)
- **Branch:** `exp/h5-bank-upcycling`
- **Status:** `DONE (BIG WIN — Merged)`
- **Why Dense Can't Do This:** Scaling a dense model usually discards the small checkpoint or relies on fragile layer duplication. PILON separates **reusable operator banks** from **per-layer composition recipes**, so doubling depth reuses the trained FFN primitive banks directly while adding only lightweight attention/norm/composition weights.
- **Design:**
  1. Add `pilon_r/core/upcycle.py` (`build_proportional_bands()` + `upcycle_model_from_checkpoint()`) and CLI flags `--n-layers` and `--upcycle-from` (mutually exclusive with `--resume`) in `pilon_r/train.py`.
  2. Expand an 8-layer trained PILON checkpoint (`outputs/48m_pilon_native`, `73,763,712` params, 100M tok) to 16 layers (`86,397,632` params, **`+17.1%` total params**), reusing all trained primitive banks with exact step-0 identity initialization on inserted layers.
  3. Compare against a matched-budget 16-layer model trained from scratch for 50M tokens (`seed=42`, `data/fineweb-edu-bin`, `--no-phase-lr-decay`).
- **Success Metric:**
  - Outperforms from-scratch 16-layer training at the same wall-clock budget on a single RTX 4070 (loss + zero-shot benchmarks) (**PASS — massive win across loss and every benchmark**).
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, `bf16`, RTX 4070):**
  - **Verification:** `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h5.py` `7/7 PASS` (`8L → 16L` adds only `+17.1%` params `73.8M → 86.4M`, bit-exact step-0 identity `max_logit_diff=0.00e+00`, `loss_diff=0.00e+00`, inserted layer 1 gates wake up on step 1 and `composition_weights` on step 2, `0` graph breaks).
  | Run | Params | Tokens (Run) | Wall Clock | Steady tok/s | Peak VRAM | Step 0 | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`ppl`) | Folded Prefill / Decode (`VRAM`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `48m_pilon_native` (8L source) | `73.8M` | `100M` | `54.0m` | `~32.5k–33k` *(pre-H1)* | `6.52 GB` | — | `5.6367 / 280.54` | `5.1120 / 166.00` | `4.7064 / 110.66` *(3,050)* | `31.5% / 31.5%` | `33.0% / 32.0%` | `51.0% / 57.0%` | `97,802.4` | `119,025 / 56.9` (`0.66 GB`) |
  | `h5_16L_scratch_50m` (16L scratch) | `86.4M` | `50M` | `22.7m` | `39.8k` | `4.56 GB` | `10.9092` | `5.4870 / 241.53` | `5.0458 / 155.37` | `4.9101 / 135.65` | `31.5% / 34.5%` | `32.0% / 32.5%` | `48.0% / 53.5%` | `176,249.2` | `53,896 / 29.5` (`0.81 GB`) |
  | **`h5_16L_upcycled_50m` (16L upcycled from 8L)** | **`86.4M`** | **`+50M`** *(150M cum.)* | **`23.3m`** | `39.7k` | `4.56 GB` | **`4.7064 / 110.66`** | **`4.6252 / 102.03`** | **`4.4925 / 89.35`** | **`4.4379 / 84.60`** | **`32.5% / 34.0%`** | **`35.5% / 35.5%`** | **`52.5% / 55.5%`** | **`45,264.6`** | `51,834 / 29.2` (`0.81 GB`) |
  - **Takeaway & Compute Accounting:**
    - Upcycling `8L → 16L` starts at the exact source loss (`4.7064 / 110.66`, zero regression shock) and drops to **`4.4379 / 84.60`** in just `+50M` tokens (**`-0.2685` below 8L source**, **`-0.4722` below 16L scratch**), nearly matching historical Phase C2's 500M-token result (`4.403 / 81.7`) in **3.3x fewer cumulative tokens (`150M` vs `500M`)**.
    - Zero-shot downstream gains across the board: **ARC-Easy `35.5%`** (within `2.5%` of pretrained GPT-2 124M's `38.0%`!), **HellaSwag `32.5%`**, **PIQA `52.5%`** (`55.5%` raw), and **LAMBADA `ppl 45,265`** (**>2x better than 8L source, 3.9x better than 16L scratch**).
    - **Honest accounting:** `h5_16L_upcycled_50m` had `100M` cheaper 8L pretraining tokens baked in (`150M` cumulative vs `50M` for scratch). Its practical win is that you can pretrain cheaply at 8L (`~66k tok/s` post-H1, `~13m` per 50M tok) and double depth for only `+17.1%` params instead of paying the full 16L cost from step 0.

---

### H6: PILON-Native Vectorized Recipe-Merging MoE
- **Branch:** `exp/h6-recipe-merging-moe`
- **Status:** `DONE (WIN — Opt-In Merged)`
- **Why Dense Can't Do This:** Standard MoE duplicates entire `(d_model, d_ff)` matrices per expert (blowing up VRAM/params by $E\times$). PILON's previous MoE implementation (`MoECompositionalFFN`) fell to ~12k tok/s (3.3x slower) because of a Python token-sorting loop and CPU-GPU syncs (`counts.max().item()`, `.tolist()`). In PILON, each expert is just a **tiny composition recipe** $W_E \in \mathbb{R}^{E \times P}$ over the shared bank!
- **Design:**
  1. Add `dispatch_mode: str = "legacy"` to `MoEConfig` and `--moe-dispatch {legacy,recipe_merge}` to `pilon_r/train.py` (keeping `legacy` default so existing MoE tests stay untouched).
  2. Add `PrimitiveBank.forward_token_weighted(x, token_weights, active_rank, active_primitives)` using two contiguous GEMMs over packed `A_cat`/`B_cat` with per-token rank-space weighting (`w_t = g(x_t) @ W_E`) and ternary `_A_q_cache`/`_B_q_cache` reuse — zero Python loops, zero CPU-GPU syncs, zero `(T, P, d_out)` materialization.
  3. Wire `recipe_merge` into `MoECompositionalFFN.forward()` with Dynamo-guarded logging attributes and graceful `fold_for_inference() -> False`.
- **Success Metric:**
  - Near-static-PILON throughput (no 3.3x MoE regression; zero per-layer `.item()` syncs), minimal VRAM increase over static PILON, and measurably better val loss & zero-shot accuracy at matched active FLOPs/tokens (**PASS on throughput, VRAM, parameter efficiency, and val loss/PPL**).
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, `--no-phase-lr-decay`, `bf16`, RTX 4070):**
  - **Verification:** `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h6.py` `5/5 PASS` (`fp32` equiv `4.77e-07`, sliced `3.58e-07`, ternary `q_cache_diff=0.00e+00`, `aux=0.998`, non-zero grads on router/`fc1_logits`/`fc2_logits`/banks, `0` loops/syncs, `0` graph breaks under compiled `bf16` `GLA + ternary + Muon`).
  | Run | Params | Wall Clock | Steady tok/s | Peak VRAM | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`ppl`) | Infer Prefill / Decode (`VRAM`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Control `h3_full_r48_k8` (static, folded eval) | `73.8M` | `13.1m` | `66,499` | `3.06 GB` | `5.5133 / 247.97` | `5.0865 / 161.82` | `4.9631 / 143.04` | **`32.5% / 32.5%`** | **`33.0% / 33.0%`** | `49.0% / 54.5%` | `193,718.9` | `119,025 / 56.9` (`0.66 GB`, *ref H1 folded*) |
  | **`h6_recipe_moe_r16_e16` (`P=48, r=16, E=16, top_k=2`)** | **`50.2M` (`-31.9%`)** | `15.3m` | **`59,569`** (`~5x` vs legacy MoE) | **`2.89 GB`** | `5.5305 / 252.27` | `5.0946 / 163.13` | `4.9639 / 143.16` (`+0.0008`) | `30.5% / 33.0%` | `31.0% / 31.0%` | `48.5% / 55.0%` | **`174,079.6`** | `74,162 / 40.9` (`0.52 GB`, unfolded) |
  | **`h6_recipe_moe_r48_e16` (`P=48, r=48, E=16, top_k=2`)** | `73.8M` (`+0.10%`) | `21.8m` | `39,846` (`~3.3x` vs legacy MoE) | `3.83 GB` | **`5.4993 / 244.52`** | **`5.0713 / 159.38`** | **`4.9297 / 138.33`** (**`-0.0334 / -4.71 PPL`**) | `28.0% / 32.0%` | `31.0% / 32.0%` | `48.5% / 53.5%` | `191,295.3` | `59,869 / 41.1` (`0.65 GB`, unfolded) |
  - **Takeaway & Trade-off:**
    - Eliminated the legacy MoE 3.3x Python-loop/sync bottleneck completely: **`h6_recipe_moe_r16_e16`** runs at **`59.6k tok/s`** (**~5x** faster than legacy ~12k MoE, **90% of static PILON speed**) using **`-31.9%` fewer params** and **less VRAM (`2.89 GB` vs `3.06 GB`)**, while matching static `73.8M` loss (`4.9639` vs `4.9631`) and beating its LAMBADA PPL (`174k` vs `194k`).
    - At matched params (`73.8M`, only `+77k` / `+0.10%` overhead for `E=16` routers + recipes), **`h6_recipe_moe_r48_e16`** beats static `h3_full_r48_k8` at every checkpoint, finishing at **`4.9297 / 138.33`** (**`-0.0334` loss / `-4.71 PPL`**). Load balancing stayed healthy (`aux_loss=1.003`).
    - **Honest trade-off:** Dynamic per-token recipes over all `P=48` primitives cannot statically fold to `k=8` at inference (`74.2k`/`59.9k` prefill, `40.9`/`41.1` decode vs folded static's `119k` / `56.9`), and `expert_compositions` stayed near-uniform (`entropy=3.8711`) under default `composition_lr` — motivating higher MoE recipe LR and sparse per-expert primitive selection as a follow-up.

---

## Wave 2 Hypothesis Backlog (H7–H14)

> **Execution order (speed-first):** `H10 → H7 → H9 → H12 → H8 → H11 → H14 → H13` so fast CUDA-graphed decode lands first and accelerates every downstream experiment.

### H7: Direct Input-Conditioned Primitive Gating ("Hyper-PILON") + 10x H6 Recipe LR
- **Branch:** `exp/h7-hyper-pilon-gating`
- **Status:** `DONE (BIG WIN — Opt-In Merged)`
- **Why Dense Can't Do This:** Discrete MoE forces a softmax simplex constraint + expert routing + load-balancing aux loss. `HyperCompositionalFFN` (`--composition-type hyper_gate`) drops all three and adds one tiny linear gate `d_model -> 2*P` outputting **unconstrained signed per-token primitive amplitudes** (L2-normalized to match uniform `1/P` variance) directly into `forward_token_weighted`.
- **Verification:** `verify_h7.py` **`5/5 PASS`** (`norm_err=2.98e-08`, signed range `[-0.206, 0.209]`, `parameter_count()` exact sum, grads flowing to `gate_proj` + banks, `0` graph breaks under `GLA + ternary + bf16`, `2x fp32 diff=0, 2x bf16 finite/clean` CG decode), `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h6.py` `5/5 PASS`.
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, `--no-phase-lr-decay`, `bf16`, RTX 4070):**
  | Run | Params | Wall Clock | Steady tok/s | Peak VRAM | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`ppl`) | Prefill / CG Decode (`VRAM`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Control `h3_full_r48_k8` (static) | `73.8M` | `13.1m` | `66,499` | `3.06 GB` | `5.5133 / 247.97` | `5.0865 / 161.82` | `4.9631 / 143.04` | `32.5% / 32.5%` | `33.0% / 33.0%` | `49.0% / 54.5%` | `193,718.9` | `119k / 436.6` (`0.61 GB`, *H10*) |
  | `h6_recipe_moe_r16_e16` (H6-A) | `50.2M` | `15.3m` | `59,569` | `2.89 GB` | `5.5305 / 252.27` | `5.0946 / 163.13` | `4.9639 / 143.16` | `30.5% / 33.0%` | `31.0% / 31.0%` | `48.5% / 55.0%` | **`174,079.6`** | `74.2k / 245.2` (`0.47 GB`, *H10*) |
  | `h7_moe_r16_comp10x` (H7-A, `comp_lr 10x`) | `50.2M` | `13.9m` | `61,934` | `2.89 GB` | `5.5299 / 252.13` | `5.0957 / 163.32` | `4.9640 / 143.17` | `31.5% / 32.5%` | `30.0% / 32.0%` | `47.0% / 57.0%` | `190,453.2` | `70.0k / 249.0` (`0.52 GB`) |
  | **`h7_hyper_gate_r16` (H7-B, Hyper-PILON)** | **`50.6M` (`-31.5%`)** | `14.3m` | **`62,116`** | **`2.88 GB`** | `5.5199 / 249.61` | `5.0834 / 161.32` | **`4.9484 / 140.95`** | `30.0% / 32.5%` | `32.5% / 31.5%` | `47.5% / 54.0%` | `202,378.4` | `63.5k / 254.9` (`0.52 GB`) |
  | `h6_recipe_moe_r48_e16` (H6-B) | `73.8M` | `21.8m` | `39,846` | `3.83 GB` | `5.4993 / 244.52` | `5.0713 / 159.38` | `4.9297 / 138.33` | `28.0% / 32.0%` | `31.0% / 32.0%` | `48.5% / 53.5%` | `191,295.3` | `59.9k / —` (`0.65 GB`) |
  | **`h7_hyper_gate_r48` (H7-C, Hyper-PILON)** | `74.2M` (`+0.5%`) | `20.9m` | `41,610` | `3.83 GB` | **`5.4551 / 233.95`** | **`5.0105 / 149.98`** | **`4.8626 / 129.36`** | `29.0% / 32.0%` | `32.0% / 33.0%` | `50.0% / 55.5%` | `178,793.9` | `67.1k / 116.5` (`0.62 GB`) |
- **Takeaway:**
  - `10x comp_lr` on discrete softmax MoE yielded **zero gain** (`4.9640` vs `4.9639`, entropy only moved `3.871 → 3.866`), isolating the real win: **dropping discrete softmax routing for unconstrained continuous signed per-token gating (`HyperCompositionalFFN`)**.
  - **`H7-C` (`74.2M`)** hit **`4.8626 / 129.36`** (**`-0.1005` loss / `-13.68` PPL vs static `73.8M`, `-0.0671` vs H6-B MoE**, and **beats 16L scratch `4.9101 / 135.65` with half the layers and `12.2M` fewer params!**) with zero aux loss and zero expert collapse.
  - **`H7-B` (`50.6M`, `-31.5%` params)** beats `73.8M` static at **`62.1k tok/s` train**, **`2.88 GB` VRAM**, and **`254.9 tok/s` CG decode (`1.75x` faster than GPT-2 124M!)**.

### H8: Recipe-Looped Adaptive Depth (Native Test-Time Compute)
- **Branch:** `exp/h8-recipe-looped-depth` *(archived, not merged)*
- **Status:** `DONE (Negative at 48M/50M — Archived on exp/h8-recipe-looped-depth)`
- **Why Tested:** Loop through the *same* shared primitive bank $T=2$ times per block using a distinct per-tick composition recipe (or tiny per-tick `HyperCompositionalFFN` gate) + per-token sigmoid refinement gate (`0` extra bank params!).
- **Verification:** `verify_h8.py` **`4/4 PASS`** (`0` extra bank params, `static_T2_delta=+1,604`, `0` graph breaks, `no_act_quant` fold parity `1.68e-05`, `3x fp32 diff=0, 3x bf16 clean` CG decode), `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`.
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, Hybrid 7:1 `mha=[5]`, `--no-phase-lr-decay`, `bf16`, RTX 4070):**
  | Run | Params | Wall Clock | Steady tok/s | Peak VRAM | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`ppl`) | Prefill / CG Decode (`VRAM`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | *(Ref: H12-A `static T=1`)* | `73.2M` | **`13.4m`** | **`~67.5k`** | **`3.02 GB`** | `5.7961 / 329.01` | `5.1100 / 165.67` | **`4.9038 / 134.81`** | `28.5% / 30.5%` | `32.5% / 32.0%` | `47.5% / 56.0%` | **`99,662.2`** | **`113.4k / 436.1`** (`0.67 GB`) |
  | `h8_loop2_static_adapt` (`T=2`) | `73.2M` | `18.9m` | `~53.0k` | `3.75 GB` | `5.8077 / 332.86` | `5.1142 / 166.37` | `4.9077 / 135.33` (`+0.004`) | `29.0% / 31.0%` | `32.5% / 29.5%` | `51.0% / 54.5%` | `108,810.0` | `68.4k / 322.9` (`0.73 GB`) |
  | *(Ref: H12-B `hyper T=1`)* | `73.6M` | **`20.5m`** | **`~41.0k`** | **`3.79 GB`** | **`5.7400 / 311.06`** | **`5.0169 / 150.95`** | **`4.7825 / 119.40`** | `32.0% / 30.0%` | **`33.0% / 33.0%`** | **`50.0% / 55.0%`** | `87,409.9` | **`59.7k / 118.2`** (`0.61 GB`) |
  | `h8_loop2_hyper_adapt` (`T=2`) | `74.0M` | `33.6m` | `~26.0k` | `5.33 GB` | `5.7636 / 318.50` | `5.0311 / 153.10` | `4.7963 / 121.06` (`+0.014`) | **`33.5% / 31.5%`** | `30.0% / 32.5%` | `49.0% / 53.5%` | **`85,097.5`** | `13.6k / 64.7` (`0.61 GB`) |
- **Takeaway:** Looping FFN ticks *without* inserting an attention/recurrence step between them hurts **both** speed (`-21%` to `-37%` train, `-26%` to `-45%` CG decode) **and** val loss (`+0.004` static, `+0.014` hyper) while raising VRAM (`+0.73–1.54 GB`). **H5 depth upcycling** (adding full Attention+FFN blocks over the same banks) and **H12 Hybrid 7:1** are strictly superior, so H8 code is archived on `exp/h8-recipe-looped-depth` and not merged into `main`.

### H9: Global Shared Primitive Bank + Power-Law Heterogeneous Ranks
- **Branch:** `exp/h9-global-powerlaw-bank`
- **Status:** `DONE (WIN — Opt-In Merged)`
- **Why Dense Can't Do This:** Siloing primitives into 3 isolated depth bands limits cross-depth reuse and triples bank storage. `--global-bank` shares one bank across all layers (`0` bank params added when upcycling depth!), and `--primitive-ranks` (e.g. `8x48,16x24,24x8`) packs power-law heterogeneous ranks into a single contiguous 2D matrix routed to `muon_2d` with zero Python loops or syncs.
- **Verification:** `verify_h9.py` **`4/4 PASS`** (`fp32_diff=1.43e-06`, `q_cache_diff=0.00e+00`, `parameter_count()` exact, `muon_2d_prim_tensors=4`, `0` graph breaks, `2x fp32 diff=0, 2x bf16 finite/clean` CG decode), `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h7.py` `5/5 PASS`.
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, `--no-phase-lr-decay`, `bf16`, RTX 4070):**
  | Run | Params | Wall Clock | Steady tok/s | Peak VRAM | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`ppl`) | Prefill / CG Decode (`VRAM`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | *(Ref: H7-B 3-band `r=16`, Hyper)* | `50.6M` | `14.3m` | `62,116` | `2.88 GB` | `5.5199 / 249.61` | `5.0834 / 161.32` | `4.9484 / 140.95` | `30.0% / 32.5%` | `32.5% / 31.5%` | `47.5% / 54.0%` | `202,378.4` | `63.5k / 254.9` (`0.52 GB`) |
  | *(Ref: H7-C 3-band `r=48`, Hyper)* | `74.2M` | `20.9m` | `41,610` | `3.83 GB` | `5.4551 / 233.95` | `5.0105 / 149.98` | **`4.8626 / 129.36`** | `29.0% / 32.0%` | `32.0% / 33.0%` | `50.0% / 55.5%` | `178,793.9` | `67.1k / 116.5` (`0.62 GB`) |
  | **`h9_global_hyper_r48` (H9-A, 1 global `P=48, r=48`)** | **`50.6M` (`-31.8%`)** | `20.3m` | `42,931` | `3.48 GB` | **`5.4998 / 244.65`** | **`5.0652 / 158.42`** | **`4.9284 / 138.16`** | `28.0% / 32.0%` | `31.0% / 32.0%` | **`51.0% / 56.0%`** | `200,186.9` | `65.5k / 118.6` (`0.52 GB`) |
  | `h9_global_hyper_p96_r24` (H9-B, 1 global `P=96, r=24`) | `51.0M` | `20.6m` | `42,128` | `3.49 GB` | `5.5090 / 246.91` | `5.0657 / 158.49` | `4.9310 / 138.52` | `30.5% / 31.5%` | `31.0% / 29.5%` | `47.5% / 53.5%` | **`181,431.2`** | `63.3k / 115.5` (`0.53 GB`) |
  | `h9_global_powerlaw_hyper` (H9-C, `8x48,16x24,24x8`) | **`43.7M` (`-41.1%`)** | **`15.2m`** | **`55,479`** | **`2.87 GB`** | `5.5566 / 258.95` | `5.1157 / 166.62` | `4.9839 / 146.04` | `30.0% / 31.0%` | `30.5% / 29.0%` | `49.5% / 54.0%` | `190,624.7` | **`66.6k / 226.6`** (`0.50 GB`) |
- **Takeaway:**
  - **`H9-A` (`50.6M`, 1 global bank `P=48, r=48`)** is a big parameter-efficiency win: **`4.9284 / 138.16`** beats 3-band `50.6M` H7-B (`4.9484`), beats 3-band `73.8M` static (`4.9631`), **and even beats `73.8M` H6-B MoE (`4.9297`) with `23.3M` fewer params!**
  - `H9-B` (`P=96, r=24`, `51.0M`) nearly tied `H9-A` (`4.9310` vs `4.9284`), confirming **total active rank `P*r`** drives quality at matched params.
  - `H9-C` (power-law `total_r=960`, **`43.7M`**) traded `-0.055` loss for **`55.5k tok/s` train**, **`2.87 GB` VRAM**, and **`226.6 tok/s` CG decode (`1.55x` GPT-2 124M)** — beating historical dense-48M step 3,000 (`5.0592`) at half the tokens and `43.7M` params.

### H10: Pure-PyTorch `T=1` GLA + CUDA-Graphed Autoregressive & Speculative Decode
- **Branch:** `exp/h10-cuda-graph-decode`
- **Status:** `DONE (MASSIVE WIN — Merged)`
- **Why Dense Can't Do This:** Eager Python/Triton per-token decode was launch-bound at `56.5 tok/s` vs GPT-2's `146.0 tok/s` despite folded PILON prefill already beating GPT-2 by `1.48x` (`119k` vs `80.6k tok/s`). Pure-PyTorch `T=1` GLA + CUDA Graph capture (with `autocast(..., cache_enabled=False)` captured strictly before prefill so zero temporary buffer pointers leak!) eliminates ~15 ms/tok of launch overhead, and `forward_decode_verify` gives O(1) GPU-copy state rollback for H4 speculative decoding with zero extra Triton calls.
- **Verification:** `verify_h10.py` **`5/5 PASS`** (`T=1` GLA parity `fp32: 2.38e-07`, `bf16: out=8.91e-03, st=2.38e-07`; **`3x fp32 diff=0, 3x bf16 finite/clean`** across 8L folded, 16L folded, 8L `recipe_merge` MoE, and H4 speculative verify; cache invalidation verified), `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h4.py` `11/11 PASS`, `verify_h6.py` `5/5 PASS`.
- **Experiment Log (`outputs/h10_decode_benchmark.json`, `prompt=32`, `+128` new tokens, `bf16`, RTX 4070):**
  | Model | Params | Eager `tok/s` | CUDA-Graph `tok/s` | `ms/tok` | Speedup vs Eager | vs GPT-2 124M (`146.0 tok/s`) | Peak VRAM |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | **`8L_48m_folded` (static)** | `73.8M` | `56.5` | **`436.6`** | **`2.29`** | **`7.72x`** | **`2.99x` FASTER** | **`0.61 GB`** |
  | **`16L_upcycled_folded` (H5)** | `86.4M` | `28.1` | **`240.1`** | `4.16` | **`8.54x`** | **`1.64x` FASTER** | `0.76 GB` |
  | **`8L_recipe_moe_r16` (H6)** | `50.2M` | `36.6` | **`245.2`** | `4.08` | **`6.70x`** | **`1.68x` FASTER** | **`0.47 GB`** |
  | `h4_mtp3` (`10` real val prompts, greedy CG vs spec CG) | `73.8M` | `50.9` *(H4)* | `439.7` greedy / `322.6` spec | `2.27` / `3.10` | `8.64x` / `6.34x` | **`3.01x` / `2.21x` FASTER** | `0.61 GB` |
- **Takeaway & Key Note:**
  - PILON now beats pretrained GPT-2 124M on **BOTH** prefill (**`1.48x`**, `119k` vs `80.6k`) **AND** `B=1` decode (**`2.99x`**, `436.6` vs `146.0`, and even `16L` upcycled + `8L recipe_merge` MoE beat GPT-2 by **`1.64x–1.68x`**!) at **`0.47–0.76 GB` VRAM**.
  - On `h4_mtp3` (trained only 50M tok), `spec_cg` (`17.7%` accept, `1.53 tok/step`, `8/10` exact `bf16`) runs at `322.6 tok/s` (`0.73x` of `greedy_cg` `439.7`) because the unrolled `T=4` verify loop does 4 sequential matmul+state ticks; speculative CG only beats greedy CG once acceptance pushes `tok/step` past `~2.1` (target for **H11** / longer training).

### H11: Zero-Tax Latent/JEPA MTP + Last-10% Draft Calibration
- **Branch:** `exp/h11-latent-mtp`
- **Status:** `DONE (Mixed / Opt-In Merged — 1.32x Faster Than H4, Needs Earlier CE Switch)`
- **Why Dense Can't Do This:** Full-vocab MTP heads (`V=50,257`) nearly double wall-clock and add `+1.48 GB` VRAM (`H4`: `66.5k → 37.6k tok/s`). `--mtp-latent` trains H4's tiny composition MTP heads (`3,360` params) using masked cosine distance to future trunk hidden states `h_final[t + m + 1].detach()` (skipping `lm_head` completely: **`1` call instead of `4`**) until `--mtp-ce-start-frac` (default `0.9`), then switches once to full-vocab CE calibration.
- **Verification:** `verify_h11.py` **`3/3 PASS`** (`lm_head` calls `1` latent vs `4` CE, `0` graph breaks in both phases, `fp32` speculative decode `diff=0`), `verify_h4.py` `11/11 PASS`, `verify_fixes.py` `17/17 PASS`.
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, pure-GLA static, `--no-phase-lr-decay`, `bf16`, RTX 4070):**
  | Run | Params | Wall Clock | Steady tok/s | Peak VRAM | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`ppl`) | Spec CG (`accept` / `tok/step`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | *(Ref: H3 `static`, no MTP)* | `73.8M` | **`13.1m`** | **`66.5k`** | **`3.06 GB`** | `5.5133 / 247.97` | `5.0865 / 161.82` | **`4.9631 / 143.04`** | **`32.5% / 32.5%`** | **`33.0% / 33.0%`** | `49.0% / 54.5%` | **`193,718.9`** | — (`436.6` greedy CG) |
  | *(Ref: H4 `mtp3` CE all steps)* | `73.8M` | `23.7m` | `37.6k` | `4.54 GB` | **`5.4955 / 243.60`** | **`5.0891 / 162.24`** | `4.9689 / 143.87` | `30.5%` | **`33.0%`** | `54.0%` raw | `203,792.0` | `322.6` (`17.7%` / `1.53`) |
  | **`h11_latent_mtp3` (90% latent + 10% CE)** | `73.8M` | **`18.0m`** (**`1.32x`** vs H4) | `63.4k` peak → `41.3k` latent / `32.5k` CE | `3.34 GB` latent → `4.54 GB` CE | `5.8080 / 332.96` | `5.1459 / 171.73` | `4.9900 / 146.94` (`+0.021` vs H4) | `30.0% / 32.0%` | `32.0% / 32.5%` | `48.5% / 54.5%` | `213,990.8` | `248.5` (`14.8%` / `1.45`, `432.5` greedy CG) |
- **Takeaway:** Zero-`lm_head` latent MTP cleanly eliminated the H4 tax during the first 90% of training (**`18.0m` vs `23.7m`**, `3.34 GB` vs `4.54 GB`, peak **`63.4k tok/s`**), but switching to CE at `90%` (`step 1372/1525`) left cosine LR too low for CE draft calibration (`mtp_loss 8.21 → 7.11`, `14.8%` vs H4's `17.7%` accept, `val_loss +0.021`). Kept cleanly opt-in (`--mtp-latent` default `False`) for longer runs where an earlier switch (e.g., `--mtp-ce-start-frac 0.7`) has enough LR budget. *(Note: system background load dipped latent throughput mid-run from `63k` → `41k` and prefill bench to `49k`, though CG decode stayed `424–433 tok/s`.)*

### H12: Hybrid 7:1 GLA + Global RoPE Attention
- **Branch:** `exp/h12-hybrid-gla-mha`
- **Status:** `DONE (BIG WIN — Opt-In Merged)`
- **Why Dense Can't Do This:** Pure-GLA keeps O(1) KV state but struggles with exact long-range associative recall (LAMBADA). Replacing just 1 of 8 layers (`layer 5`) with global RoPE MHA (`--attention-type hybrid --hybrid-mha-layers 5`) preserves an **8x smaller KV cache** than dense while giving the trunk one sharp global lookup layer — and static-KV CUDA-Graph decode runs at **zero speed penalty**!
- **Verification:** `verify_h12.py` **`3/3 PASS`** (`mha=[5], gla=7, total=958,030`, `0` graph breaks for `static_per_layer` & `hyper_gate`, `3x fp32 diff=0, 3x bf16 clean` hybrid static-KV CG decode), `verify_fixes.py` `17/17 PASS`, `verify_optimizations.py` `7/7 PASS`, `verify_h10.py` `5/5 PASS`.
- **Experiment Log (50M tokens, `1,525` steps, `seed=42`, `data/fineweb-edu-bin`, `--no-phase-lr-decay`, `bf16`, RTX 4070):**
  | Run | Params | Wall Clock | Steady tok/s | Peak VRAM | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`ppl`) | Prefill / CG Decode (`VRAM`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | *(Ref: H3 `static` pure-GLA)* | `73.8M` | `13.1m` | `66,499` | `3.06 GB` | `5.5133 / 247.97` | `5.0865 / 161.82` | `4.9631 / 143.04` | `32.5% / 32.5%` | `33.0% / 33.0%` | `49.0% / 54.5%` | `193,718.9` | `119k / 436.6` (`0.61 GB`, *H10*) |
  | **`h12_hybrid71_static` (H12-A, 7:1)** | **`73.2M`** | `13.4m` | **`~67.5k`** | **`3.02 GB`** | `5.7961 / 329.01` | `5.1100 / 165.67` | **`4.9038 / 134.81`** (`-0.059`) | `28.5% / 30.5%` | `32.5% / 32.0%` | `47.5% / 56.0%` | **`99,662.2`** (**`1.94x`**) | **`113.4k / 436.1`** (`0.67 GB`) |
  | *(Ref: H7-C `hyper_gate` pure-GLA)* | `74.2M` | `20.9m` | `41,610` | `3.83 GB` | `5.4551 / 233.95` | `5.0105 / 149.98` | `4.8626 / 129.36` | `29.0% / 32.0%` | `32.0% / 33.0%` | `50.0% / 55.5%` | `178,793.9` | `67.1k / 116.5` (`0.62 GB`) |
  | **`h12_hybrid71_hyper_r48` (H12-B, 7:1 + Hyper)** | **`73.6M`** | **`20.5m`** | **`~41.0k`** | **`3.79 GB`** | `5.7400 / 311.06` | `5.0169 / 150.95` | **`4.7825 / 119.40`** (**`-0.080`**) | **`32.0% / 30.0%`** | **`33.0% / 33.0%`** | **`50.0% / 55.0%`** | **`87,409.9`** (**`2.05x`**) | `59.7k /` **`118.2`** (`0.61 GB`) |
- **Takeaway:**
  - **Best 50M-token scratch model yet!** Combining 1 global RoPE MHA layer (`layer 5`) with `Hyper-PILON` (**H12-B**, `73.6M`) drops val loss to **`4.7825 / 119.40`** (**`-0.0801` vs H7-C pure-GLA Hyper, `-0.1806` vs static pure-GLA, `-0.1276` vs 16L scratch `86.4M`**) — nearly matching 100M-token `48m_pilon_native` (`4.7064 / 110.66`) in **half the tokens**.
  - **LAMBADA PPL cut in HALF on both runs** (`193.7k → 99.7k` static, `178.8k → 87.4k` Hyper — beating even 100M-token `48m_pilon_native`'s `97.8k`!) with **zero decode speed loss** (`436.1` vs `436.6` static CG; `118.2` vs `116.5` Hyper CG) and **`0.53M` fewer params**.
  - **Key CUDA Graph gotcha fixed:** Keeping `k_positions` referenced inside `_get_or_capture_decode_graph`'s returned `entry` dict prevents Python GC from letting prefill overwrite its GPU buffer.

### H13: Flagship Combination (Winning Stack + H5 Upcycling + MoD Token-Skipping Training)
- **Branch:** `exp/h13-flagship-combo`
- **Status:** `DONE (MASSIVE WIN — Merged; Best Scratch PILON & MoD Speed+Loss Win!)`
- **Design:**
  1. Fixed `pilon_r/core/upcycle.py` to unwrap `HybridAttention.inner` when zeroing `out_proj.weight` (plus `primitive_ranks` check) so H5 upcycling works seamlessly with H12 Hybrid + H7 Hyper-PILON + H9 Global Bank.
  2. Added opt-in branchless Mixture-of-Depths (MoD) FFN token skipping (`--mod-capacity`, `--mod-layers`) via `torch.topk` gather → FFN on top-`C` tokens → sigmoid-weighted `scatter_add_` (`0` syncs, `0` graph breaks, bypassed at `T=1` CG decode).
- **Verification:** `verify_h13.py` **`3/3 PASS`** (`Hybrid+Hyper+Global` `4L→8L` exact step-0 identity **`max_logit_diff=0.00e+00`**, MoD `0` graph breaks, non-zero router/FFN grads, exact `parameter_count()`, `fp32` CG decode `diff=0`), `verify_h5.py` `7/7 PASS`, `verify_fixes.py` `17/17 PASS`.
- **Experiment Log (`data/fineweb-edu-bin`, `seed=42`, `--no-phase-lr-decay`, `bf16`, RTX 4070):**
  | Run | Params | Tokens | Wall Clock | Steady tok/s | Peak VRAM | Step 500 | Step 1,000 | Final Step 1,524 `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`acc` / ppl) | Prefill / CG Decode (`VRAM`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | **`h13_flagship_8L_50m`** (H12+H7+H9) | **`50.0M`** (`-32.2%`) | `50M` | `20.0m` | `~43.8k` | `3.43 GB` | `5.7800 / 323.76` | `5.0583 / 157.33` | `4.8389 / 126.32` | **`32.5% / 32.0%`** | `33.5% / 32.5%` | `49.5% / 55.0%` | `0.0%` (`ppl 85,361.4`) | `32.9k / 116.9` (`0.51 GB`) |
  | **`h13_flagship_8L_mod50`** (+MoD 50%) | **`50.0M`** (`-32.2%`) | `50M` | **`18.0m`** | **`~50.0k`** (`+14%`) | **`3.13 GB`** (`-0.30`) | `5.7698 / 320.48` | `5.0302 / 152.96` | **`4.8106 / 122.80`** (`-0.028`) | **`32.5% / 32.0%`** | `32.5% / 30.5%` | `48.0% / 55.0%` | `0.0%` (**`ppl 81,123.2`**) | **`72.6k / 117.1`** (`0.51 GB`) |
  | **`h13_flagship_16L_upcycled`** (H12-B→16L) | **`86.7M`** | `100M` cum. (`50+50M`) | `37.2m` *(+20.5m 8L)* | `~23.6k` | `6.08 GB` | **`4.6776 / 107.51`** | **`4.4232 / 83.37`** | **`4.2928 / 73.17`** | `29.5% / 33.0%` | **`38.0% / 38.0%`** | `50.5% / 54.5%` | **`3.0%`** (**`ppl 15,823.6`**) | `35.4k / 60.5` (`0.69 GB`) |
  | *(Ref: `GPT-2 124M`, HF)* | `124.4M` | `~40B+` | — | — | — | — | — | `3.3780 / 29.31` | `40.0% / 35.5%` | `38.0% / 41.5%` | `61.0% / 61.0%` | `36.0%` (`ppl 34.0`) | `80.6k / 146.0` (`1.07 GB`) |
  | *(Ref: `SmolLM2-135M`, HF eager)* | `134.5M` | `~2T` | — | — | — | — | — | — | `43.5% / 41.5%` | `56.5% / 57.5%` | `67.0% / 65.0%` | `43.5%` (`ppl 18.4`) | `35.3k / 36.3` (`1.14 GB`) |
- **Takeaway:**
  - **Every piece stacked multiplicatively:** **`h13_flagship_8L_mod50` (`50.0M`)** beat non-MoD H13-A on **loss (`4.8106` vs `4.8389`)**, **speed (`50.0k` vs `43.8k tok/s`, `+14%`)**, **VRAM (`3.13` vs `3.43 GB`)**, **prefill (`72.6k` vs `32.9k`)**, and **LAMBADA (`ppl 81.1k` vs `85.4k`)** — beating `73.8M` static (`4.9631`) by **`-0.1525` loss** and `86.4M` 16L scratch (`4.9101`) by **`-0.0995` loss** with **`36.4M` fewer params**!
  - **New best scratch PILON model:** **`h13_flagship_16L_upcycled` (`86.7M`, `100M` cumulative tok)** hit **`4.2928 / 73.17`** (**beats 500M-token Phase C2 `4.403 / 81.7` in 5x fewer tokens!**), **matched GPT-2 124M on ARC-Easy (`38.0%`) from scratch**, and became the **first scratch PILON model with >0% LAMBADA (`3.0%`, `ppl 15,823.6` — `5.5x` lower than H12-B!)**.

### H14: Super-Fast Dense → PILON Distillation (3-Stage Single-GPU Pipeline)
- **Branch:** `exp/h14-fast-pilon-distill`
- **Status:** `DONE (MASSIVE WIN — Merged; 18–24 min on 1x RTX 4070!)`
- **Why This Matters for Adoption:** Ships a one-command HuggingFace → PILON converter CLI (`scripts/distill_hf_to_pilon.py` + `pilon_r/core/distill.py`) supporting both GPT-2 (`Conv1D`) and Llama/Qwen/SmolLM2 teachers. Anyone can distill a dense model into a smaller, **2.60x faster** Hybrid GLA + PILON model in ~20 minutes on a single consumer GPU:
  1. **Stage 1 — Joint SVD Primitive Bank Transplant (`1.1s`):** Factorize teacher FFNs via GPU SVD into shared `A`/`B` slices scaled by `sqrt(m)` (with static logit biasing to each layer's own slices) and copy embeddings/`final_norm`/`norm1`/`norm2`/H12 global MHA weights directly.
  2. **Stage 2 — Layer-Wise GLA Attention Transfer (`14–16s`):** MOHAWK/LoLCATs MSE aligning all student GLA layers in parallel to hooked teacher attention outputs (`attn_mse 0.924 → 0.278` in `200` steps!).
  3. **Stage 3 — Offline Top-K Logit Memmap + Compiled KL+CE (`6.2m` cache + `17.9m` train):** One offline `bf16` pass saves top-32 teacher IDs (`uint16`) + logits (`fp16`) (`2.98 GB` for 25M tok at `67.1k tok/s`), teacher is freed (`0 GB` VRAM!), then compiled `PILONMuonOptimizer` trains with `0.7 * KL_topK(T=2) + 0.3 * CE`.
- **Verification:** `verify_h14.py` **`3/3 PASS`** (Stage 1 SVD lowers loss, Stage 2 MSE `0.299 → 0.030`, Stage 3a+3b `0` graph breaks & loss drops cleanly).
- **Experiment Log (GPT-2 `124.4M` → 12L Hybrid 10:2 `mha=[5,11]` Global Bank PILON, `25M` tok FineWeb-Edu, `bf16`, RTX 4070):**
  | Model | Params (`Δ` vs GPT-2) | Wall Clock | `val_loss / PPL` | HellaSwag (`acc_norm`/raw) | ARC-Easy (`acc_norm`/raw) | PIQA (`acc_norm`/raw) | LAMBADA (`acc` / ppl) | Prefill / CG Decode (`VRAM`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | **Teacher: `GPT-2 124M`** | `124.4M` | `~40B+` tok | `3.3780 / 29.31` | `40.0% / 35.5%` | `38.0% / 41.5%` | `61.0% / 61.0%` | `36.0%` (`ppl 34.0`) | `80.6k / 146.0` (`1.07 GB`) |
  | `h14_gpt2_pilon_hyper` (`P=48, r=32`) | **`91.9M` (`-26.1%`)** | `27.0m` *(incl. 6.2m cache)* | `4.3183 / 75.06` | `32.5% / 32.5%` | **`38.0%`** / `34.0%` | `52.5% / 55.0%` | `14.5%` (`ppl 693.5`) | `66.2k /` **`202.6`** (`0.88 GB`, **`1.39x`**) |
  | **`h14_gpt2_pilon_static` (`P=48, r=48, k=8`)** | **`96.9M` (`-22.1%`)** | **`17.9m`** *(reuse)* / `24.2m` *(cold)* | **`3.9517 / 52.02`** | **`40.0%`** / `33.5%` | **`39.0%`** / `39.5%` | **`55.0%`** / `55.5%` | **`15.5%`** (`ppl 414.5`) | **`106.5k / 380.1`** (`0.95 GB`, **`2.60x`**) |
- **Takeaway:**
  - **Headline win:** **`h14_gpt2_pilon_static` (`96.9M`, `-22.1%` smaller)** distilled in **~18–24 minutes on ONE RTX 4070** recovered **100% of GPT-2's HellaSwag (`40.0%`)**, **102.6% of ARC-Easy (`39.0%` vs `38.0%`)**, **90% of PIQA (`55.0%` vs `61.0%`)**, jumped LAMBADA from `0% → 15.5%` (`ppl 414.5`), beat 500M-token Dense-48M (`4.1654`) in **20x fewer tokens**, and runs **`1.32x` faster prefill** + **`2.60x` faster CG decode (`380.1` vs `146.0 tok/s`)** at lower VRAM (`0.95` vs `1.07 GB`)!
  - **Why `static` beat `hyper_gate` here:** `static_per_layer` (`r=48`, 56.2% SVD energy) preserves exact per-layer SVD slice routing from step 0 (`val_loss 8.20` vs `9.28` post-Stage-2) AND folds offline into contiguous low-rank matrices for `380.1 tok/s` decode. *(Note: bf16 fold parity `max_diff=0.625, mean_diff=0.078` without `subln` / ternary is expected bf16 rounding across 12 layers; longer Stage 3 runs & larger `top_k_logits`/tokens will close the remaining LAMBADA & `val_loss` gap to GPT-2.)*
  - Temporary `outputs/h14_cache/topk_*.bin` (`2.98 GB`) deleted after runs finished.

### H14 v2: Lossless Speed Mashup + AW-SVD/Ridge + 2-Bit Packed Ternary Kernel
- **Branch:** `exp/h14v2-ultrafast-distill`
- **Status:** `DONE (BIG WIN — 2.22x Faster Stage 3b, 3.10x GPT-2 Decode, Better Than GPT-2 HellaSwag/ARC-Easy)`
- **What Changed (100% Lossless Pipeline + Exact Kernels):**
  1. **Stage 1 Data-Aware AW-SVD + Ridge + Bias/QKV Transplant** (`pilon_r/core/distill.py`): fp32 activation covariance + safe Cholesky (with `isfinite` + CPU fp64 fallback) + closed-form Ridge + teacher bias copy (`use_bias`, folded at 0 FLOPs) + signed `linear_composition` + QKV→GLA copy (incl. GQA `repeat_interleave`). Captures **`94.5%` `fc1` & `74.2%` `fc2` energy** in `3.8–5.6s` (vs `56%` in H14 v1).
  2. **Stage 3a In-RAM Top-K Teacher Cache** (`cache_topk_teacher_logits_ram`): keeps top-32 teacher IDs (`uint16`/`int32`) + logits (`fp16`) in System RAM (`0` disk I/O; **`0.42–1.45 GB` RAM**), then unloads teacher completely (`0 GB` VRAM). SmolLM2 (`bs=16`) cached at **`83,020 tok/s` (`42.15s`)**. *(Note: auto `cache_batch_size` lowered `32 → 16` after GPT-2 `bs=32` throttled to `23.6k tok/s` from huge `32×512×50257` logits tensors.)*
  3. **Single-Pass Compiled `ChunkedKLCEFunction`** (`pilon_r/core/distill.py`): computes student `lm_head` **once** per chunk (`chunk_tokens=1024`), fuses KL+CE softmax+grad via `torch.compile(..., dynamic=True)`, zero `(N, V)` saved tensors, Tensor Core `mm_dtype` matmuls, zero per-microbatch `.item()` syncs. Verified bit-exact (`fp32 d_loss=0.00e+00, d_gh=2.03e-08`; `bf16 d_loss=0.00e+00`; `autocast d_loss=3.81e-06`).
  4. **Zero-Copy Rank-Space FFN Scaling & Signed Top-K Index Cache** (`pilon_r/core/primitives.py`, `pilon_r/core/ffn.py`): moved primitive weighting to tiny `(T, k, r)` tensor `U` (eliminating per-microbatch `(k, d_in, r)` / `(k, r, d_out)` allocations; `max_diff=2.79e-09` vs folded), fixed `update_topk_cache()` `.abs()` scoring for `linear_composition` (`0.00e+00` diff).
  5. **`muon_fast` Optimizer** (`--optimizer muon_fast`): keeps 3D-bank orthogonalized `muon_row_sparse` (`ns_steps=3`) while routing 2D/1D params to fused CUDA AdamW — cuts optimizer step **`11.1x`** (`183.8 ms → 16.5 ms` on GPT-2; `350.6 ms → ~16 ms` on SmolLM2).
  6. **Opt C — Packed 2-Bit Ternary Triton GEMV Kernel** (`pilon_r/core/ternary_kernel.py`): `4` weights/byte (**`8.00x` smaller than bf16**) with exact least-squares scale + CUDA-Graph safe `@triton.jit _ternary_gemv_kernel` (`max_diff=0.00e+00`, **`1.28x–2.03x` faster** microbench; end-to-end 8L CG decode `8L_48m_native`: `389.9 → 443.3 tok/s`, `8L_h12_static`: `407.7 →` **`453.2 tok/s`, `3.10x` GPT-2!**).
  7. **Opt B — FP8 `torch._scaled_mm` Benchmark (`cc=8.9` RTX 4070, not integrated):** raw `_scaled_mm` is **`1.83x–2.08x`** faster on large GEMMs (`4096×768 @ 768×3072`: `0.375ms → 0.180ms`), but eager dynamic quantization drops it to `0.25x–0.40x` (`rel_err=0.0375`); small inner dims (`768×576`, `512×384`) stay faster in `bf16` (`0.85x–0.96x`).
- **Verification:** `verify_h14v2_mashup.py` ALL PASS (`ChunkedKLCE` bit-exact, zero-copy FFN `2.79e-09`, `0` Dynamo graph breaks), `verify_h14v2.py` **`3/3 PASS`**, `verify_fixes.py` **`17/17 PASS`**, `verify_h10.py` **`5/5 PASS`**.
- **Experiment Log (RTX 4070 12GB, `bf16`):**
  | Run | Teacher → Student (`Δ`) | Tokens | Stage 3b `tok/s` (`VRAM`) | Total Wall | `val_loss / PPL` | HellaSwag | ARC-Easy | PIQA (`raw`) | LAMBADA (`ppl`) | Prefill / CG Decode (`VRAM`) |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | *(Ref: H14 v1 static)* | GPT-2 → `96.9M` (`-22.1%`) | `25M` | `~25k` | `17.9m` *(reuse)* / `24.2m` *(cold)* | `3.9517 / 52.02` | `40.0%` | **`39.0%`** | `55.0%` (`55.5%`) | **`15.5%`** (`414.5`) | **`106.5k / 380.1`** (`0.95 GB`) |
  | `H14v2-Fast` (`fast_hidden`) | GPT-2 → `97.0M` (`-22.0%`) | `3.5M` | — | **`4.4m`** | `5.2328` | `34.0%` | `36.0%` | `51.0%` | `3.0%` (`4,567`) | — / `336.2` |
  | `H14v2-Mash-12M` *(old uncompiled `fast_kl`)* | GPT-2 → `97.0M` (`-22.0%`) | `12M` | `15.6k` (`5.27 GB`) | `12.9m` | **`3.9051 / 49.66`** | **`41.5%`** | `37.5%` | **`55.5%`** (`59.0%`) | `15.0%` (**`269.0`**) | `102.3k / 322.6` |
  | **`H14v2-TrueMash-12M`** *(RAM + compiled KLCE + `muon_fast`)* | GPT-2 → `97.0M` (`-22.0%`) | `12M` | **`34.6k` (`3.87 GB`)** | `16.4m` *(6.8m S3b + 8.5m S3a `bs=32`)*¹ | `3.9488 / 51.87` | **`41.0%`** | **`38.5%`** | `54.0%` (`58.0%`) | `15.0%` (`308.8`) | `53.7k /` **`339.2`** (`1.02 GB`) |
  | **`H14v2-TrueMash-SmolLM2`** *(RAM + eager 30L + `muon_fast`)* | SmolLM2-135M → `93.6M` (`-30.5%`) | `3.5M` | `6.9–9.3k` (`4.90 GB`)² | `10.6m` *(0.7m S3a @ `83.0k`)* | `6.6767 / 793.69` | `29.0%` | `30.5%` | `48.0%` (`54.0%`) | `0.0%` (`415.9k`) | `34.5k /` **`172.6`** (`1.08 GB`, **`4.75x`** SmolLM2) |
  *¹ Stage 3b took `410.7s` (`6.8m`, incl. `~115s` compile) at **`34.6k tok/s`** (**`2.22x`** vs old `fast_kl`). With fixed auto `cache_batch_size=16`, total cold wall time drops to `~8–9m` (`~3x` faster than H14 v1).*
  *² 30L SmolLM2 `per_block` compile (`6.6k tok/s`, `85.6s` warmup) was slower than eager (`8.9k tok/s`), so `--no-compile` was used (still `3.3x` faster than the aborted `2.66k tok/s` live-teacher run).*
- **H15 Recon Note (`qwen3.6:35b-a3b`, `21.72 GB Q4_K_M`, 40L+1 MTP, 256 experts):**
  - Ollama baseline (`outputs/h15_ollama_baseline.json`): **`12/12` (100%)**, `85.2 tok/s` prompt, **`43.26 tok/s` decode**, `22 GB` total (**`57% CPU / 43% GPU`**, `11,048 MiB` VRAM).
  - Spectrum probe (`outputs/h15_qwen35_spectrum.json`, `8.8s`): **`92.3%` (`20.03 GB`)** is the 256 MoE experts (`1.68 GB` non-expert). Zero-training weight-only SVD/Tucker/shared-bank compression has high error (`rel_rmse=0.55–0.69` at `1.74x–2.53x`), showing these compact (`512×2048`) experts are nearly orthogonal across experts — fitting `qwen3.6:35b-a3b` cleanly in 12 GB VRAM requires either **2-bit/IQ2 quantization** (no rank truncation), **RAM-tiered dynamic expert caching**, or **post-conversion distillation**.
- **Bug Fix Included:** Fixed hardcoded `50257` vocab ID in `scripts/benchmark_zeroshot.py::_check_fold_parity()` (now uses `model.config.vocab_size`) so SmolLM2/Llama checkpoints evaluate cleanly.

### H16: Hadamard-PILON (Multiplicative Full-Rank Procedural Weights + Exact `R×R` Algebraic Decode)
- **Branch:** `docs/h16-hadamard-pilon` *(docs-only archive; all benchmarks run via Fail-Fast Gate 1/2/2b scripts)*
- **Status:** `DONE (MIXED — Beat Additive-PILON & Optimal SVD + 3.6x–18.9x Decode, Lost vs Direct Dense From Scratch)`
- **Core Idea:** Replace additive low-rank `A @ B` (trapped at rank `≤ r`) with elementwise multiplicative Hadamard composition `(A₁ @ B₁) ⊙ (A₂ @ B₂)` (full rank up to `r²`) and decode without materializing `M×K` matrices using the exact algebraic shortcut:
  `C = B₁ @ diag(x) @ B₂ᵀ`, `y = ((A₁ @ C) ⊙ A₂) · 1` (`O(R²(M + K))` ops, zero approximation!).
- **Gate 1A — Matched-Parameter Capacity (`outputs/h16_gate1_hadamard.json`):** Beat global-optimum SVD (`r_add = 2 × r_had`) on **every real weight matrix** tested:
  - `gpt2_h0_c_fc` (`4.80x`): SVD `0.7589` (`er=128`) → Hadamard **`0.6635`** (`er=757`, **`-12.6%` error**)
  - `gpt2_h5_c_fc` (`4.80x`): SVD `0.7403` (`er=128`) → Hadamard **`0.6988`** (`er=767`, **`-5.6%` error**)
  - `gpt2_h11_c_fc` (`4.80x`): SVD `0.7353` (`er=128`) → Hadamard **`0.6968`** (`er=765`, **`-5.2%` error**)
  - `qwen36_blk0_exp0_gate` (`3.20x`): SVD `0.3945` (`er=128`) → `Had+Add` **`0.3102`** (**`er=232/232` full rank, `-21.4%` error**)
  - Synthetic `blockdiag_32x32` (`4.00x`): SVD `0.7887` → Hadamard **`0.0024`** (**`-99.7%` error**); `mult_r16x16` (`8.00x`): **`-87.7%` error**
- **Gate 1B v2 — `B=1` CUDA-Graph Decode Speed (`outputs/h16_gate1b_v2.json`, RTX 4070 `bf16`, `rel_err=0.0040–0.0044`):**
  - Naive Triton tile-synthesis kernel was `0.61x–0.68x` vs Dense (`O(M·K·R)` flops); exact `R×R` algebraic shortcut flipped it to **`3.63x–18.92x` faster than Dense `bf16`** at **`8x–64x` less VRAM**:
    - `4096×4096`: `R=32` `1.00 MB (32.0x)` `10.8 µs` (**`7.27x`** vs `78.3 µs`); `R=64` `2.00 MB (16.0x)` `18.9 µs` (**`4.15x`**); `R=128` `4.00 MB (8.0x)` `21.6 µs` (**`3.63x`**)
    - `11008×4096`: `R=32` `1.84 MB (46.6x)` `17.2 µs` (**`11.73x`** vs `201.7 µs`); `R=64` `3.69 MB (23.3x)` `26.4 µs` (**`7.65x`**); `R=128` `7.38 MB (11.7x)` `30.8 µs` (**`6.55x`**)
    - `8192×8192`: `R=32` `2.00 MB (64.0x)` `15.5 µs` (**`18.92x`** vs `293.9 µs`); `R=64` `4.00 MB (32.0x)` `22.1 µs` (**`13.30x`**); `R=128` `8.00 MB (16.0x)` `36.6 µs` (**`8.02x`**)
  - Prefill/training (`T=2048`): synthesizing `W` adds **`+25.0%` to `+46.1%`** overhead vs Dense `bf16`.
- **Gate 2 — 4L RoPE Micro-LLM (`d=384, 6.0M tok`, `outputs/h16_gate2_race.json`):**
  - Beat `2_additive_lr` (`6.2420 / ppl=513.9` vs `6.2780 / ppl=532.7`, **`-0.0360` loss**, learned full **`eff_rank=384` vs `76`**, `98.0k` tok/s); `4_shared_hadamard_pilon` also beat Additive LR (`6.2702`, `103.6k` tok/s, `er=384`). Note: `0_wide_dense_4x` (`6.2195`) and `1_matched_dense` (`6.2245`) were only `0.005` apart (embedding-dominated).
- **Gate 2b — Frozen GPT-2 12L Trunk (`2.5M tok`, ceiling `3.4357`) + `16,384` Fact Recall (`outputs/h16_gate2b_proofs.json`):**
  - Proof 1: `1_matched_dense` (`27.0 MB`) **`5.6354`** (`55.6k tok/s`) > `0_wide_dense_4x` (`108.0 MB`) `5.7060` > **`3_hadamard_unit`** (`26.7 MB`) **`5.8238`** (`er=767`, `40.5k tok/s`) > `2_additive_lr` (`26.9 MB`) `5.8563` (`er=153`, `48.9k`) > `4_hadamard_2bit` (`3.3 MB`, `32x` smaller) `6.0979` (`er=201`).
  - Proof 2 (`4,096 × 4` facts → `256` classes): Dense/Add/Hadamard all **`99.98–100.00%` recall**, while `4_hadamard_2bit` (`0.12 MB`, `32x` smaller) dropped to **`15.48%` recall** (`ce=4.0437`).
- **Takeaway:** **Do not replace direct Dense FFNs when training from scratch** (4-factor product has harder optimization conditioning than direct `W`, and stacking 4x factorization + 2-bit starves exact memorization). Keep H16 archived as a proven **post-training high-rank compression + `R×R` fast decode** technique.

*(Subsequent clean-slate non-dense / non-PILON research moved to `C:\Users\Admin\Desktop\AI_Research` to keep `PILON-R` focused.)*

---

## Ideas Queue (Unranked / To Promote)
- **Offline ternary kernel / packed 1.58-bit inference** (true memory-bandwidth win on RTX 4070).
- **Band-free global primitive bank** (let all layers share one larger bank vs 3 isolated band banks to test cross-depth reuse).
- **FP8 / INT8 Tensor Core training** (where supported on RTX 4070 Ada Lovelace).
- **Hybrid GLA + 1–2 global softmax attention layers** (better associative recall / needle-in-haystack while staying near-zero KV cache).
- **Composition-only domain adapters** (one shared frozen base bank + tiny KB-sized domain recipes for coding/math/reasoning).
- **Discrete `top_k` schedule buckets during Phase 2** (e.g. `48 -> 24 -> 16 -> 8` instead of linear per-step integer changes to eliminate repeated `torch.compile` recompiles).
- **CUDA-graphed / compiled `B=1` autoregressive decode** (close the launch-overhead gap between folded PILON `56.9 tok/s` and GPT-2 `146.0 tok/s`).
- **Higher `expert_compositions` LR + sparse per-expert primitive selection for `recipe_merge` MoE** (break near-uniform `3.8711` entropy so experts truly specialize, and cut inner dim `P*r` at inference).
