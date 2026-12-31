import fs from "node:fs/promises";
import { LycheeModel } from "../js/lychee.js";

const manifestPath = process.argv[2];
if (!manifestPath) {
  console.error("Usage: node test_wasm_parity.mjs <manifest.json>");
  process.exit(1);
}

const manifest = JSON.parse(await fs.readFile(manifestPath, "utf-8"));

for (const item of manifest) {
  const model = await LycheeModel.load(item.path, { maxSeqLen: 64 });
  const info = model.info();

  // 1. Run exact same prompt_ids through WASM forwardToken
  let wasmLogits = null;
  for (const tid of item.prompt_ids) {
    wasmLogits = model.forwardToken(tid);
  }

  if (!wasmLogits || wasmLogits.length !== item.py_logits.length) {
    throw new Error(`[${item.label}] Logits length mismatch: ${wasmLogits?.length} vs ${item.py_logits.length}`);
  }

  let maxAbsDiff = 0;
  for (let i = 0; i < wasmLogits.length; i++) {
    const diff = Math.abs(wasmLogits[i] - item.py_logits[i]);
    if (diff > maxAbsDiff) maxAbsDiff = diff;
    if (!Number.isFinite(wasmLogits[i])) {
      throw new Error(`[${item.label}] Non-finite WASM logit at index ${i}`);
    }
  }

  if (maxAbsDiff > 1e-3) {
    throw new Error(`[${item.label}] Max logit diff ${maxAbsDiff} exceeded 1e-3!`);
  }

  // 2. Greedy continuation parity check
  model.reset();
  for (const tid of item.prompt_ids) {
    model.forwardToken(tid);
  }
  const wasmGreedy = [];
  for (let step = 0; step < item.py_greedy_ids.length; step++) {
    // Argmax on current logits (temperature = 0, repeatPenalty = 1.0)
    const nextId = model._wasm.lychee_sample_next(model._handle, 0.0, 0, 1.0, 1.0, 0n);
    if (model.tokenizer.eosIds.has(nextId)) break;
    wasmGreedy.push(nextId);
    model.forwardToken(nextId);
  }

  if (JSON.stringify(wasmGreedy) !== JSON.stringify(item.py_greedy_ids)) {
    throw new Error(
      `[${item.label}] Greedy token mismatch!\n  Python: ${JSON.stringify(item.py_greedy_ids)}\n  WASM:   ${JSON.stringify(wasmGreedy)}`
    );
  }

  // 3. Chat session smoke test in JS/WASM
  const session = model.createChatSession({ systemPrompt: "Hi" });
  const chatRes = await session.send("hello", { maxTokens: 4, temperature: 0.7, seed: 123 });
  if (typeof chatRes.text !== "string") {
    throw new Error(`[${item.label}] Chat response was not a string`);
  }

  console.log(
    `  PASS [${item.label.padEnd(26)}] arch=${info.architecture.padEnd(10)} | ` +
    `${info.lychee.avg_bits_per_weight} bpw (${info.lychee.compression_vs_fp16}x vs FP16) | ` +
    `max_logit_diff=${maxAbsDiff.toExponential(2)} | greedy_match=100%`
  );

  model.dispose();
}

console.log("  ALL WASM/JS PARITY & CHAT TESTS PASSED!");
