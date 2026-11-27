# VectLoki: Representation & Governance Bridge for Small Language Models (SLMs)

`vectloki` acts as the deterministic semantic bridge between high-level language model abstractions (tokens, prompts, logits, sampling) and the low-level `vectorium` computational substrate ($\mathcal{V}_m$).

---

## Architectural Role

```
                     ┌──────────────────────────┐
                     │    VectCLI (User / UI)   │
                     └────────────▲─────────────┘
                                  │ Tokens & Strings
                     ┌────────────▼─────────────┐
                     │         Vectloki         │
                     │  • Vocabulary & BPE      │
                     │  • Logit Sampler         │
                     │  • RLCS Governance       │
                     └────────────▲─────────────┘
                                  │ Tensors & Paged KV
                     ┌────────────▼─────────────┐
                     │      Vectorium (V_m)     │
                     └──────────────────────────┘
```

## Core Modules

1. **`tokenizer.zig`**:
   - Longest-prefix vocabulary encoder with byte fallback (`<0x..>`).
   - Sequence decoder handling special tokens (`<s>`, `</s>`, `<pad>`, `<unk>`).
   - ChatML prompt template formatting (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`).

2. **`sampler.zig`**:
   - Temperature scaling ($T$).
   - Greedy argmax (bitwise deterministic at $T = 0.0$).
   - Repetition penalty ($\theta$).
   - Top-P nucleus sampling.

3. **`governance.zig`**:
   - Continuous forward-pass observation of hidden states $z$.
   - Population distance computation ($D_i$) relative to calibrated centroid $\mu$ and spread $\sigma$.
   - Temporal consistency computation ($T_i$) between consecutive tokens.
   - Dual-stream agreement arbitration ($A_i$).
   - Emits discrete RLCS signals (`.proceed`, `.defer_signal`, `.abstain`) to intercept hallucinations and out-of-distribution drift before token emissions reach actuators or users.

4. **`generator.zig`**:
   - Coordinates prompt prefill and token-by-token autoregressive decoding.
   - Interacts with `vectorium.paged_kv.PagedKvPool` for zero-reallocation KV-cache virtualization.
   - Computes real-time execution telemetry (tokens/sec, KV block utilization, step latencies).
