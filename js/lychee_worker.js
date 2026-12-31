/**
 * Lychee Dedicated Web Worker (`lychee_worker.js`)
 *
 * Runs SIMD128 WebAssembly inference completely off the main UI thread so mobile
 * browsers (iOS Safari, Android Chrome) stay at 60/120 FPS with zero jank and
 * zero `setTimeout(0)` 4ms timer clamping!
 *
 * Also streams `File`/`Blob` models in 4 MB chunks directly into WASM linear memory
 * via `lychee_alloc_owned` + `lychee_load_owned` (1.0x peak RAM instead of 3.0x!).
 */

const textDecoder = new TextDecoder("utf-8");

let wasm = null;
let handle = -1;
let aborted = false;
let eosIds = new Set();

function lastError() {
  if (!wasm) return "WASM not initialized";
  const ptr = wasm.lychee_last_error_ptr();
  const len = wasm.lychee_last_error_len();
  return textDecoder.decode(new Uint8Array(wasm.memory.buffer, ptr, len));
}

async function initWasm(wasmUrl, wasmBytes) {
  if (wasm) return wasm;
  let bytes = wasmBytes;
  if (!bytes) {
    const resp = await fetch(wasmUrl);
    if (!resp.ok) throw new Error(`Failed to fetch WASM (${resp.status})`);
    bytes = await resp.arrayBuffer();
  }
  const { instance } = await WebAssembly.instantiate(bytes, {});
  wasm = instance.exports;
  return wasm;
}

async function loadIntoWasm(source, maxSeqLen) {
  if (handle >= 0) {
    wasm.lychee_unload(handle);
    handle = -1;
  }

  let totalSize = 0;
  let ptr = 0;

  if (typeof Blob !== "undefined" && source instanceof Blob) {
    // Streaming 4 MB chunk load directly into owned WASM buffer -> 1.0x peak RAM on phones!
    totalSize = source.size;
    ptr = wasm.lychee_alloc_owned(totalSize);
    if (!ptr) throw new Error(`WASM allocation failed (${(totalSize / 1048576).toFixed(1)} MB)`);
    const CHUNK = 4 * 1024 * 1024;
    for (let off = 0; off < totalSize; off += CHUNK) {
      const slice = source.slice(off, Math.min(off + CHUNK, totalSize));
      const ab = await slice.arrayBuffer();
      const view = new Uint8Array(ab);
      new Uint8Array(wasm.memory.buffer, ptr + off, view.byteLength).set(view);
      self.postMessage({ type: "progress", loaded: Math.min(off + view.byteLength, totalSize), total: totalSize });
    }
  } else if (typeof source === "string") {
    const resp = await fetch(source);
    if (!resp.ok) throw new Error(`Failed to fetch model: HTTP ${resp.status}`);
    const contentLen = Number(resp.headers.get("content-length") || 0);
    if (contentLen > 0 && resp.body) {
      totalSize = contentLen;
      ptr = wasm.lychee_alloc_owned(totalSize);
      if (!ptr) throw new Error(`WASM allocation failed (${(totalSize / 1048576).toFixed(1)} MB)`);
      const reader = resp.body.getReader();
      let off = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (off + value.byteLength <= totalSize) {
          new Uint8Array(wasm.memory.buffer, ptr + off, value.byteLength).set(value);
        }
        off += value.byteLength;
        self.postMessage({ type: "progress", loaded: off, total: totalSize });
      }
      totalSize = off;
    } else {
      const ab = await resp.arrayBuffer();
      const view = new Uint8Array(ab);
      totalSize = view.byteLength;
      ptr = wasm.lychee_alloc_owned(totalSize);
      if (!ptr) throw new Error("WASM allocation failed");
      new Uint8Array(wasm.memory.buffer, ptr, totalSize).set(view);
      self.postMessage({ type: "progress", loaded: totalSize, total: totalSize });
    }
  } else {
    const view = source instanceof Uint8Array ? source : new Uint8Array(source);
    totalSize = view.byteLength;
    ptr = wasm.lychee_alloc_owned(totalSize);
    if (!ptr) throw new Error("WASM allocation failed");
    new Uint8Array(wasm.memory.buffer, ptr, totalSize).set(view);
    self.postMessage({ type: "progress", loaded: totalSize, total: totalSize });
  }

  // Zero-copy ownership transfer into LycheeRuntime!
  handle = wasm.lychee_load_owned(ptr, totalSize, maxSeqLen);
  if (handle < 0) {
    throw new Error(`Failed to parse .lychee model: ${lastError()}`);
  }

  const metaPtr = wasm.lychee_get_metadata_ptr(handle);
  const metaLen = wasm.lychee_get_metadata_len(handle);
  const metadata = JSON.parse(textDecoder.decode(new Uint8Array(wasm.memory.buffer, metaPtr, metaLen)));

  const tokPtr = wasm.lychee_get_tokenizer_ptr(handle);
  const tokLen = wasm.lychee_get_tokenizer_len(handle);
  const tokenizerData = JSON.parse(textDecoder.decode(new Uint8Array(wasm.memory.buffer, tokPtr, tokLen)));

  eosIds = new Set(Array.isArray(tokenizerData.eos_ids) ? tokenizerData.eos_ids : []);
  if (typeof tokenizerData.eos_id === "number" && tokenizerData.eos_id >= 0) {
    eosIds.add(tokenizerData.eos_id);
  }

  const isSimd = typeof wasm.lychee_is_simd === "function" ? wasm.lychee_is_simd() === 1 : false;
  return { metadata, tokenizerData, fileSizeBytes: totalSize, isSimd };
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  const { id, type } = msg;

  try {
    if (type === "load") {
      await initWasm(msg.wasmUrl, msg.wasmBytes);
      const info = await loadIntoWasm(msg.source, msg.maxSeqLen ?? 2048);
      self.postMessage({ id, type: "loaded", ...info });
      return;
    }

    if (type === "abort") {
      aborted = true;
      return;
    }

    if (type === "reset") {
      if (handle >= 0) wasm.lychee_reset(handle);
      self.postMessage({ id, type: "ok" });
      return;
    }

    if (type === "truncate") {
      if (handle >= 0 && typeof wasm.lychee_truncate === "function") {
        wasm.lychee_truncate(handle, msg.pos >>> 0);
      }
      self.postMessage({ id, type: "ok" });
      return;
    }

    if (type === "dispose") {
      if (handle >= 0) {
        wasm.lychee_unload(handle);
        handle = -1;
      }
      self.postMessage({ id, type: "ok" });
      return;
    }

    if (type === "generate") {
      aborted = false;
      const {
        promptIds,
        maxTokens = 128,
        temperature = 0.7,
        topK = 40,
        topP = 0.9,
        repeatPenalty = 1.1,
        seed = 0,
        resetState = true,
        truncateTo = -1,
      } = msg;

      if (resetState) {
        wasm.lychee_reset(handle);
      } else if (truncateTo >= 0 && typeof wasm.lychee_truncate === "function") {
        wasm.lychee_truncate(handle, truncateTo >>> 0);
      }

      const t0 = performance.now();
      // Fast batched prompt prefill (skips LM head on tokens 0..N-2!)
      if (promptIds.length > 0) {
        const n = promptIds.length;
        const pPtr = wasm.lychee_alloc(n * 4);
        const u32 = new Uint32Array(wasm.memory.buffer, pPtr, n);
        for (let i = 0; i < n; i++) u32[i] = promptIds[i] >>> 0;
        const rc = wasm.lychee_forward_tokens(handle, pPtr, n);
        wasm.lychee_free(pPtr, n * 4);
        if (rc !== 0) throw new Error(`Prefill failed: ${lastError()}`);
      }
      const prefillMs = performance.now() - t0;

      const tDecode0 = performance.now();
      let stepSeed = BigInt(seed || Math.floor(Math.random() * 0x7fffffff));
      let generatedCount = 0;

      for (let step = 0; step < maxTokens; step++) {
        if (aborted) break;
        const nextId = wasm.lychee_sample_next(
          handle,
          temperature,
          topK >>> 0,
          topP,
          repeatPenalty,
          step === 0 ? stepSeed : 0n
        );
        if (nextId < 0 || eosIds.has(nextId)) break;

        generatedCount++;
        self.postMessage({ id, type: "token", tokenId: nextId });

        // Yield micro-slice occasionally only to process abort messages
        if ((step & 3) === 3) {
          await new Promise((r) => setTimeout(r, 0));
          if (aborted) break;
        }

        if (step + 1 < maxTokens) {
          const rc = wasm.lychee_forward_token(handle, nextId >>> 0);
          if (rc !== 0) break;
        }
      }

      const decodeMs = performance.now() - tDecode0;
      const pos = typeof wasm.lychee_get_pos === "function" ? wasm.lychee_get_pos(handle) : 0;
      self.postMessage({
        id,
        type: "done",
        tokens: generatedCount,
        promptTokens: promptIds.length,
        prefillMs,
        decodeMs,
        pos,
      });
      return;
    }
  } catch (err) {
    self.postMessage({ id, type: "error", message: err?.message || String(err) });
  }
};
