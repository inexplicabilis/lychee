# Lychee (`.lychee`) — Ultra-Compact AI Model Format & WebAssembly/Python Runtime

**Lychee** is an ultra-compact single-file AI model format (`.lychee`) designed to compress LLMs, **Mixture-of-Experts (MoE)**, **Mamba / State Space Models (SSM)**, and **Hybrid architectures** down to **~1.9–3.6 bits per weight** (4.5x–8.5x smaller than FP16) while preserving model intelligence.

Every `.lychee` file is self-contained (architecture metadata + embedded tokenizer + 64-byte aligned quantized tensors) and runs natively in **Python** and directly in any **web browser / Node.js via JavaScript + WebAssembly** (a zero-dependency ~150 KB `.wasm` runtime).

---

## Key Compression Techniques (Small Size, High Intelligence)

| Quant Type | Bits / Weight | Layout | Best Used For |
| --- | --- | --- | --- |
| `F32` / `F16` | 32.0 / 16.0 | Raw IEEE-754 | Norms, biases, MoE router gates, SSM `A`/`D`/`conv1d` (<0.5% of params) |
| `LQ8_0` | 8.50 bpw | Block 32, symmetric `i8` + `f16` scale | Sensitive embeddings / `lm_head` (`quality` profile) |
| `LQ4_0` | 4.50 bpw | Block 64, asymmetric 4-bit + MSE-optimal `f16` scale & min | Embeddings, edge layers, attention `V`/`O` |
| `LQ3_K` | 3.50 bpw | Block 64, 3-bit packed + alternating least-squares MSE fit | Middle attention & FFN (`balanced` profile) |
| `LQ2_K` | 2.625 bpw | Super-block 128 (`4 × 32` sub-blocks), double-quantized 4-bit sub-scales & sub-mins + MSE-optimal 2-bit | Middle FFN & **MoE routed experts** (`balanced` / `ultra`) |
| `LQ1_58` | 1.80 bpw | Block 80, ternary `{-1, 0, +1}` packed 5 trits/byte + optimal threshold search | Bulk FFN & **MoE routed experts** (`extreme` profile, ~8.9x smaller than FP16!) |

### Mixed-Precision Profiles (`--profile`)
- **`extreme`** (~1.9–2.2 bpw): Ternary `LQ1_58` FFN/MoE experts, `LQ2_K` attention, `LQ3_K` embeddings, `F16` norms/routers.
- **`ultra`** (~2.4–2.8 bpw): `LQ2_K` FFN/MoE experts, `LQ3_K` edge layers & attention V/O, `LQ4_0` embeddings.
- **`balanced`** *(default, ~3.1–3.7 bpw)*: `LQ2_K` MoE routed experts, `LQ3_K` FFN & Q/K, `LQ4_0` embeddings, edge layers, and V/O.
- **`quality`** (~4.3–4.8 bpw): `LQ8_0` embeddings/`lm_head`, `LQ4_0` dense layers, `LQ3_K` MoE experts.
- **`q8`** / **`fp16`**: High-precision reference modes.

---

## Supported Architectures

- **Dense Transformers**: LLaMA 1/2/3, Mistral, Qwen2 / Qwen3 (with QK-RMSNorm & QKV bias), Gemma 1/2/3 (`+1` RMSNorm, GeGLU, softcapping, post-norms), Phi-2/3/4 (fused QKV/gate_up), GPT-2, GPT-NeoX.
- **Mixture of Experts (MoE)**: Mixtral, Qwen2-MoE / Qwen3-MoE (routed + shared experts + shared gate), DeepSeek-MoE / V2 / V3, OLMoE, DBRX, fused 3D expert tensors.
- **Special & Hybrid Architectures**: Mamba / SSM (causal Conv1D + selective scan state), Jamba / Hybrid Attention + Mamba + MoE (per-layer `layer_types` dispatch).

---

## Quick Start

### 1. Convert HuggingFace or GGUF models to `.lychee`

```bash
# From HuggingFace (local folder or Hub repo ID)
python hf_to_lychee.py --input Qwen/Qwen2.5-0.5B-Instruct --output qwen.lychee --profile ultra

# From any GGUF file (F16, Q4_K_M, Q8_0, Mixtral MoE, etc.)
python gguf_to_lychee.py --input model.gguf --output model.lychee --profile balanced

# Inspect a .lychee file
python -m lychee.cli inspect model.lychee
```

### 2. Melt (Merge) Multiple `.lychee` Models into One

Combine weights from two or more compatible `.lychee` models (Dense, MoE, Mamba/SSM, or Hybrid) into a single `.lychee` file using **`linear`**, **`slerp`**, **`task_arithmetic`**, **`ties`**, **`dare_linear`**, or **`dare_ties`**:

```bash
# Equal-weight or weighted linear melt (2+ models)
python melt_lychee.py model_a.lychee model_b.lychee -o melted.lychee
python melt_lychee.py model_a.lychee model_b.lychee -w 0.7 0.3 -o melted.lychee
python melt_lychee.py model_a.lychee:0.7 model_b.lychee:0.3 -o melted.lychee

# SLERP interpolation between 2 models (t=0 -> first model, t=1 -> second model)
python melt_lychee.py model_a.lychee model_b.lychee -m slerp --t 0.35 -o slerp.lychee

# TIES / DARE-TIES merge of multiple fine-tunes onto a shared base model
python melt_lychee.py ft1.lychee ft2.lychee ft3.lychee --base base.lychee -m ties --density 0.5 -o ties.lychee

# Re-quantize the melted output with a specific compression profile (default: preserve)
python melt_lychee.py model_a.lychee model_b.lychee -o melted_ultra.lychee --profile ultra
```

Or programmatically in Python:
```python
from melt_lychee import melt_lychee

melt_lychee(
    inputs=["model_a.lychee", "model_b.lychee"],
    weights=[0.7, 0.3],
    output_path="melted.lychee",
    method="linear",
    profile="preserve",  # or "extreme", "ultra", "balanced", "quality", "q8", "fp16"
)
```

### 3. Talk to a `.lychee` model in Python

```python
from lychee import LycheeModel

with LycheeModel.load("model.lychee") as model:
    chat = model.create_chat_session(system_prompt="You are a helpful assistant.")
    reply = chat.send(
        "Explain Mixture of Experts in two sentences.",
        max_tokens=128,
        on_token=lambda tok: print(tok, end="", flush=True),
    )
```

Or use the interactive CLI:
```bash
python -m lychee.cli chat model.lychee
```

### 4. Load & Talk to `.lychee` in a Web Page (WebGPU + WASM SIMD128)

#### Via jsDelivr CDN (zero build step, works in any HTML page)

```html
<!DOCTYPE html>
<html>
<body>
  <pre id="out"></pre>
  <script type="module">
    // From github
    import { LycheeModel } from "https://cdn.jsdelivr.net/gh/inexplicabilis/lychee@main/js/lychee.js";

    // Automatically uses WebGPU (GPU compute) -> WASM SIMD128 Web Worker fallback
    // URL weights are automatically cached on disk (OPFS / IndexedDB) for instant reloads!
    const model = await LycheeModel.load("https://example.com/model.lychee", {
      maxSeqLen: 1024,
      onProgress: (loaded, total, phase) => {
        console.log(`${phase || "loading"}: ${((loaded / total) * 100).toFixed(0)}%`);
      },
    });

    console.log("Running on:", model.backendLabel, model.fromCache ? "(from cache)" : "(downloaded & cached)");
    const chat = model.createChatSession({ systemPrompt: "You are concise." });

    const res = await chat.send("Hello from jsDelivr!", {
      maxTokens: 128,
      onToken: (piece) => {
        document.getElementById("out").textContent += piece;
      },
    });
    console.log(`${res.tokens} tokens at ${res.tokensPerSec.toFixed(1)} tok/s`);
  </script>
</body>
</html>
```

*(Sibling files `lychee_webgpu.js`, `lychee_worker.js`, and `lychee_wasm.wasm` are resolved automatically relative to `lychee.js` — including cross-origin jsDelivr Worker loading!)*

#### Built-in Weight Caching (Browser)

`LycheeModel.load(url)` automatically caches downloaded `.lychee` weights in the browser's **Origin Private File System (OPFS)** (with automatic **IndexedDB** fallback), streaming chunks directly to disk so subsequent page loads start instantly offline without re-downloading.

```js
// Default: cache-first (instant reload on repeat visits)
await LycheeModel.load(url);

// Control cache behavior
await LycheeModel.load(url, { cache: "revalidate" }); // Check ETag/Last-Modified first
await LycheeModel.load(url, { cache: "reload" });     // Force re-download & update cache
await LycheeModel.load(url, { cache: false });        // Bypass cache

// Inspect or clear cached models
const cached = await LycheeModel.listCache();
await LycheeModel.deleteCache(url);
await LycheeModel.clearCache();
```

#### Via Local Files

```html
<script type="module">
  import { LycheeModel } from "./js/lychee.js";

  const model = await LycheeModel.load("./model.lychee", {
    wasmUrl: "./js/lychee_wasm.wasm",
  });
  const chat = model.createChatSession({ systemPrompt: "You are concise." });

  await chat.send("Hello from WebGPU / WebAssembly!", {
    maxTokens: 128,
    onToken: (piece) => {
      document.getElementById("out").textContent += piece;
    },
  });
</script>
```

Open [`web/index.html`](web/index.html) via any static HTTP server (e.g. `python -m http.server 8000`) to drag-and-drop or load any `.lychee` file and chat on desktop or mobile!

### 5. Rebuild WebAssembly Runtime (Rust)

```bash
cd wasm
cargo build --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/lychee_wasm.wasm ../js/lychee_wasm.wasm
```
