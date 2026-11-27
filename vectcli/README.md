# VectCLI: Interactive Terminal Client & UI for Small Language Models

`vectcli` provides the terminal UI and evaluation CLI for running Small Language Models on top of `vectorium` and `vectloki`.

---

## Features

- **Streaming Token REPL**: Token-by-token interactive terminal chat with ANSI color coding and low latency.
- **Hardware Telemetry HUD**: Live reporting of decoding speed (tokens/sec), Paged KV-cache block allocation, and prefill latency.
- **Representation-Level Safety Status**: Displays real-time RLCS governance signals (`PROCEED`, `DEFERRED`, `ABSTAINED`) and population drift metrics ($D$) at each forward step.
- **GGUF Inspector**: Parses GGUF v3 model files and displays metadata, tensor dimensions, byte offsets, and quantization schemes.

---

## CLI Usage

```bash
# Display help and command syntax
zig build vectcli -- help

# Single-shot prompt evaluation with telemetry
zig build vectcli -- eval synthetic "Explain RLCS sensor invariants"

# Interactive streaming chat REPL
zig build vectcli -- run ./models/SmolLM2-135M.Q4_0.gguf

# Inspect GGUF tensor architecture
zig build vectcli -- info ./models/SmolLM2-135M.Q4_0.gguf
```
