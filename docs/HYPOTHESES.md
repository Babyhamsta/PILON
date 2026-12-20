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

### H1: Eval Compile Fix + Offline Folded Low-Rank Inference + Zero-Shot Benchmark Suite
- **Branch:** `exp/h1-compile-eval-and-folded-inference`
- **Status:** `TODO (Next)`
- **Why Dense Can't Do This:** Static PILON compositions (`top_k` primitives per layer) can be **folded offline** into contiguous low-rank matrices `(d_in, k*r)` / `(k*r, d_out)` with `sqrt_w`, `latent_scale`, and `latent_bias` pre-baked — eliminating all runtime `topk`, `index_select`, `sqrt`, and latent-scale kernels during inference.
- **Design:**
  1. Run validation on `raw_model` (not the `torch.compile` wrapper) so Dynamo never hits `recompile_limit (8)` on `grad_mode` switches.
  2. Add `fold_for_inference()` on `PrimitiveBank` / `CompositionalFFN` (and `PILONTransformer`) to bake static composed weights for fast decoding.
  3. Add a fast zero-shot downstream benchmark script (`scripts/benchmark_zeroshot.py`: HellaSwag, ARC-Easy, PIQA, LAMBADA) running PILON checkpoints side-by-side against pretrained GPT-2 (and optionally Pythia/SmolLM).
- **Success Metric:**
  - Training throughput jumps from `~33k tok/s` → `>=55k tok/s` at 48M on RTX 4070.
  - Folded inference matches unfolded output (`<1e-3`) and delivers measurable token/s speedup + working zero-shot benchmark table.
- **Experiment Log:** *(pending)*

---

### H2: Signed / Unconstrained Composition Weights + Higher Composition LR
- **Branch:** `exp/h2-signed-composition-weights`
- **Status:** `TODO`
- **Why Dense Can't Do This:** Dense layers store independent full matrices with no shared basis; PILON shares a bank across layers, so softmax weights ($w_i \ge 0, \sum w_i = 1$) restrict every layer to the **convex hull** of the bank (forcing duplicate negated primitives).
- **Design:**
  1. Add signed / unconstrained top-k composition mode (e.g., `L1`-normalized signed weights or learned magnitude × `tanh` sign over selected `top_k` primitives).
  2. Raise composition LR (`--comp-lr-mult 5.0` to `10.0`) so layers genuinely specialize (`primitive_entropy` drops meaningfully below $\ln P$).
- **Success Metric:**
  - Signed `top_k=4` (**<50% dense FFN FLOPs**) matches or beats softmax `top_k=8` on matched 50M–100M token runs (val loss + zero-shot scores).
- **Experiment Log:** *(pending)*

---

### H3: Progressive Rank & Top-k Growth ("PILON Growth")
- **Branch:** `exp/h3-pilon-growth`
- **Status:** `TODO`
- **Why Dense Can't Do This:** Dense `(d_model, d_ff)` matrices have fixed width/compute from step 0. PILON's explicit low-rank factorization allows **exact function-preserving growth** by zero-initializing newly activated rank slices / primitives.
- **Design:**
  1. Start training at tiny active compute (`rank=16, top_k=4` ≈ 15% of dense FFN FLOPs).
  2. Grow smoothly in discrete `torch.compile`-friendly stages: `(r=16, k=4) -> (r=32, k=6) -> (r=48, k=8)` with zero-initialized new slices and optimizer-state safety.
- **Success Metric:**
  - Matches full-size `(r=48, k=8)` final val loss & zero-shot accuracy in **>=1.5x–2.5x less wall-clock training time**.
- **Experiment Log:** *(pending)*

---

### H4: Composition-Only Multi-Token Prediction (MTP) + Elastic Self-Speculative Decoding
- **Branch:** `exp/h4-mtp-self-speculative`
- **Status:** `TODO`
- **Why Dense Can't Do This:** Dense MTP heads add substantial parameter/compute overhead, and standard speculative decoding requires loading a **second draft model** into VRAM. PILON can add tiny composition-only MTP heads over the shared late bank, and draft using its **own weights** at reduced `top_k` / `active_rank` (`top_k=2, rank=16`), then verify in parallel at full `top_k=8, rank=48`.
- **Design:**
  1. Add lightweight heads predicting $t+2, t+3, t+4$ during training for denser supervision per forward pass.
  2. Implement elastic self-speculative `generate()` (draft $K$ tokens at low `top_k`/`rank`, verify in one parallel pass at full `top_k`/`rank`).
- **Success Metric:**
  - Faster loss-per-token convergence during training, and **>=1.8x–3.0x lossless token/s speedup** during autoregressive inference with zero extra model VRAM.
- **Experiment Log:** *(pending)*

---

### H5: Pretrained Primitive Bank Upcycling (Scaling to 360M–1B on One 4070)
- **Branch:** `exp/h5-bank-upcycling`
- **Status:** `TODO`
- **Why Dense Can't Do This:** Scaling a dense model usually discards the small checkpoint or relies on fragile layer duplication. PILON separates **reusable operator banks** from **per-layer composition recipes**.
- **Design:**
  1. Take a well-trained 48M–125M PILON model's primitive banks.
  2. Expand depth (e.g., `8 -> 24` layers) sharing/cloning trained primitive banks, initializing new layer compositions and attention layers smoothly, and continue training on FineWeb-Edu.
- **Success Metric:**
  - Outperforms from-scratch 24-layer training at the same wall-clock budget on a single RTX 4070 (loss + zero-shot benchmarks).
- **Experiment Log:** *(pending)*

---

### H6: PILON-Native Vectorized Recipe-Merging MoE
- **Branch:** `exp/h6-recipe-merging-moe`
- **Status:** `TODO`
- **Why Dense Can't Do This:** Standard MoE duplicates entire `(d_model, d_ff)` matrices per expert (blowing up VRAM/params by $E\times$). PILON's previous MoE implementation (`MoECompositionalFFN`) fell to ~12k tok/s (3.3x slower) because of a Python token-sorting loop and CPU-GPU syncs (`counts.max().item()`, `.tolist()`). In PILON, each expert is just a **tiny composition recipe** $W_E \in \mathbb{R}^{E \times P}$ over the shared bank!
- **Design:**
  1. Represent $E$ experts ($E = 16..256$) as lightweight recipe logits $W_E \in \mathbb{R}^{E \times P}$ per projection.
  2. A per-token router outputs sparse/soft expert probabilities $g(x_t) \in \mathbb{R}^E$ and **merges expert recipes directly into per-token primitive weights**:
     $$\tilde{w}_t = g(x_t) W_E \in \mathbb{R}^P$$
  3. Execute using **vectorized batched matmuls / fused Triton dispatch with zero Python loops and zero CPU-GPU syncs**, keeping total parameter growth tiny while giving every token dynamic conditional computation across the shared primitive bank.
- **Success Metric:**
  - Near-static-PILON throughput (no 3.3x MoE regression; zero per-layer `.item()` syncs), minimal VRAM increase over static PILON, and measurably better val loss & zero-shot accuracy at matched active FLOPs/tokens.
- **Experiment Log:** *(pending)*

---

## Ideas Queue (Unranked / To Promote)
- **Offline ternary kernel / packed 1.58-bit inference** (true memory-bandwidth win on RTX 4070).
- **Band-free global primitive bank** (let all layers share one larger bank vs 3 isolated band banks to test cross-depth reuse).
- **FP8 / INT8 Tensor Core training** (where supported on RTX 4070 Ada Lovelace).
- **Hybrid GLA + 1–2 global softmax attention layers** (better associative recall / needle-in-haystack while staying near-zero KV cache).
- **Composition-only domain adapters** (one shared frozen base bank + tiny KB-sized domain recipes for coding/math/reasoning).
