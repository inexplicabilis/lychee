/**
 * Lychee JS / WebGPU / WebAssembly SIMD128 Runtime Library (`lychee.js`)
 * Works in Web Browsers (Desktop & Mobile iOS/Android) and Node.js (v18+).
 *
 * Automatic backend hierarchy (fastest available):
 *   1. WebGPU Compute Shaders (`lychee_webgpu.js`) — 20x–50x+ faster than CPU WASM (`wllama`),
 *      zero-copy streaming upload to GPU arenas, GPU-resident KV cache & argmax!
 *   2. WASM SIMD128 (`i32x4_dot_i16x8` + 32 KB LQ3 LUT) in Dedicated Web Worker —
 *      zero UI jank on phones, 1.0x peak RAM streaming load, 7x+ faster than naive WASM!
 *   3. Direct WASM SIMD128 (Node.js or environments without Web Workers).
 */

import { LycheeWebGPUEngine, parseLycheeStructure } from "./lychee_webgpu.js";

const textDecoder = new TextDecoder("utf-8");
const textEncoder = new TextEncoder();

// Standard GPT-2 bytes <-> unicode table (matches Python lychee/tokenizer.py 1:1)
function buildByteUnicodeTables() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const b2u = new Array(256);
  const u2b = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]);
    b2u[bs[i]] = ch;
    u2b.set(ch, bs[i]);
  }
  return { b2u, u2b };
}

const { b2u: BYTES_TO_UNICODE, u2b: UNICODE_TO_BYTES } = buildByteUnicodeTables();

// Standard GPT-2 pre-tokenization pattern (matches Python lychee/tokenizer.py 1:1)
const GPT2_PRE_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F]+| ?[0-9]+| ?[^\sA-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F0-9]+|\s+(?!\S)|\s+/g;

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export class LycheeTokenizer {
  constructor(data) {
    this.type = data.type || "bpe";
    this.vocab = Array.isArray(data.vocab) ? data.vocab : [];
    this.tokenToId = new Map();
    for (let i = 0; i < this.vocab.length; i++) {
      this.tokenToId.set(this.vocab[i], i);
    }
    this.merges = Array.isArray(data.merges) ? data.merges : [];
    this.mergeRanks = new Map();
    for (let i = 0; i < this.merges.length; i++) {
      this.mergeRanks.set(this.merges[i], i);
    }
    this.specialTokens = data.special_tokens || {};
    this.specialIds = new Set(Object.values(this.specialTokens));
    this.bosId = typeof data.bos_id === "number" ? data.bos_id : -1;
    this.eosId = typeof data.eos_id === "number" ? data.eos_id : -1;
    this.eosIds = new Set(Array.isArray(data.eos_ids) ? data.eos_ids : []);
    if (this.eosId >= 0) this.eosIds.add(this.eosId);
    this.padId = typeof data.pad_id === "number" ? data.pad_id : -1;
    this.addBos = Boolean(data.add_bos);
    this.byteLevel = Boolean(data.byte_level);
    this.spmSpace = Boolean(data.spm_space);
    this.chatFormat = data.chat_format || "plain";

    const specials = Object.keys(this.specialTokens).sort((a, b) => b.length - a.length);
    this._specialRe = specials.length
      ? new RegExp("(" + specials.map(escapeRegExp).join("|") + ")", "g")
      : null;
  }

  get vocabSize() {
    return this.vocab.length;
  }

  _bpeWord(word) {
    if (!word) return [];
    let symbols = Array.from(word);
    if (this.mergeRanks.size === 0) return symbols;
    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = this.mergeRanks.get(symbols[i] + " " + symbols[i + 1]);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx < 0) break;
      const merged = symbols[bestIdx] + symbols[bestIdx + 1];
      symbols.splice(bestIdx, 2, merged);
    }
    return symbols;
  }

  _fallbackBytes(str) {
    const out = [];
    const bytes = textEncoder.encode(str);
    for (const b of bytes) {
      const hex = "<0x" + b.toString(16).toUpperCase().padStart(2, "0") + ">";
      if (this.tokenToId.has(hex)) {
        out.push(this.tokenToId.get(hex));
      } else if (b < this.vocab.length) {
        out.push(b);
      } else {
        out.push(0);
      }
    }
    return out;
  }

  _encodeSegment(text) {
    if (!text) return [];
    if (this.type === "byte") {
      const bytes = textEncoder.encode(text);
      const ids = [];
      for (const b of bytes) ids.push(b < this.vocab.length ? b : 0);
      return ids;
    }

    if (this.byteLevel) {
      const chunks = text.match(GPT2_PRE_RE) || [text];
      const ids = [];
      for (const rawChunk of chunks) {
        const bytes = textEncoder.encode(rawChunk);
        let mapped = "";
        for (const b of bytes) mapped += BYTES_TO_UNICODE[b];
        for (const tok of this._bpeWord(mapped)) {
          const tid = this.tokenToId.get(tok);
          if (tid !== undefined) {
            ids.push(tid);
          } else {
            for (const ch of tok) {
              ids.push(this.tokenToId.get(ch) ?? 0);
            }
          }
        }
      }
      return ids;
    }

    let proc = this.spmSpace ? text.replace(/ /g, "▁") : text;
    if (this.spmSpace && !proc.startsWith("▁")) proc = "▁" + proc;

    if (this.mergeRanks.size > 0) {
      const ids = [];
      for (const tok of this._bpeWord(proc)) {
        const tid = this.tokenToId.get(tok);
        if (tid !== undefined) ids.push(tid);
        else ids.push(...this._fallbackBytes(tok));
      }
      return ids;
    }

    // Greedy longest-match fallback (Unigram / SPM)
    const chars = Array.from(proc);
    const ids = [];
    let i = 0;
    while (i < chars.length) {
      let bestLen = 0;
      let bestId = -1;
      const maxL = Math.min(32, chars.length - i);
      for (let l = maxL; l > 0; l--) {
        const sub = chars.slice(i, i + l).join("");
        const tid = this.tokenToId.get(sub);
        if (tid !== undefined) {
          bestLen = l;
          bestId = tid;
          break;
        }
      }
      if (bestId >= 0) {
        ids.push(bestId);
        i += bestLen;
      } else {
        ids.push(...this._fallbackBytes(chars[i]));
        i += 1;
      }
    }
    return ids;
  }

  encode(text, addBos = null) {
    const ids = [];
    const useBos = addBos === null ? this.addBos : Boolean(addBos);
    if (useBos && this.bosId >= 0) ids.push(this.bosId);

    if (this._specialRe) {
      const parts = text.split(this._specialRe);
      for (const part of parts) {
        if (!part) continue;
        if (Object.prototype.hasOwnProperty.call(this.specialTokens, part)) {
          ids.push(this.specialTokens[part]);
        } else {
          ids.push(...this._encodeSegment(part));
        }
      }
    } else {
      ids.push(...this._encodeSegment(text));
    }
    return ids;
  }

  decode(ids, skipSpecialTokens = true) {
    const pieces = [];
    let byteBuf = [];

    const flushBytes = () => {
      if (byteBuf.length > 0) {
        pieces.push(textDecoder.decode(new Uint8Array(byteBuf)));
        byteBuf = [];
      }
    };

    for (const tid of ids) {
      if (skipSpecialTokens && this.specialIds.has(tid)) continue;
      if (tid < 0 || tid >= this.vocab.length) continue;
      const tok = this.vocab[tid];
      if (tok.length === 6 && tok.startsWith("<0x") && tok.endsWith(">")) {
        const parsed = parseInt(tok.slice(3, 5), 16);
        if (!Number.isNaN(parsed)) {
          byteBuf.push(parsed);
          continue;
        }
      }
      if (this.byteLevel) {
        for (const ch of tok) {
          const b = UNICODE_TO_BYTES.get(ch);
          if (b !== undefined) {
            byteBuf.push(b);
          } else {
            flushBytes();
            pieces.push(ch);
          }
        }
      } else {
        flushBytes();
        pieces.push(this.spmSpace ? tok.replace(/▁/g, " ") : tok);
      }
    }

    flushBytes();
    let out = pieces.join("");
    if (this.spmSpace && out.startsWith(" ")) out = out.slice(1);
    return out;
  }

  /**
   * O(1) incremental streaming decoder (properly buffers incomplete multi-byte UTF-8 sequences!).
   */
  createStreamDecoder(skipSpecialTokens = true) {
    const byteBuf = [];
    const utf8 = new TextDecoder("utf-8", { fatal: false });
    let started = false;
    return {
      push: (tid) => {
        if (skipSpecialTokens && this.specialIds.has(tid)) return "";
        if (tid < 0 || tid >= this.vocab.length) return "";
        const tok = this.vocab[tid];
        let out = "";
        if (tok.length === 6 && tok.startsWith("<0x") && tok.endsWith(">")) {
          const parsed = parseInt(tok.slice(3, 5), 16);
          if (!Number.isNaN(parsed)) {
            byteBuf.push(parsed);
            out = utf8.decode(new Uint8Array(byteBuf), { stream: true });
            byteBuf.length = 0;
          }
        } else if (this.byteLevel) {
          for (const ch of tok) {
            const b = UNICODE_TO_BYTES.get(ch);
            if (b !== undefined) {
              byteBuf.push(b);
            } else {
              if (byteBuf.length > 0) {
                out += utf8.decode(new Uint8Array(byteBuf), { stream: true });
                byteBuf.length = 0;
              }
              out += ch;
            }
          }
          if (byteBuf.length > 0) {
            out += utf8.decode(new Uint8Array(byteBuf), { stream: true });
            byteBuf.length = 0;
          }
        } else {
          out = this.spmSpace ? tok.replace(/▁/g, " ") : tok;
        }
        if (!started && out.length > 0) {
          started = true;
          if (this.spmSpace && out.startsWith(" ")) out = out.slice(1);
        }
        return out;
      },
      flush: () => utf8.decode(),
    };
  }

  formatChat(messages, addGenerationPrompt = true) {
    const fmt = this.chatFormat;
    if (fmt === "chatml") {
      let s = "";
      for (const m of messages) s += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
      if (addGenerationPrompt) s += "<|im_start|>assistant\n";
      return s;
    }
    if (fmt === "llama3") {
      let s = "";
      for (const m of messages) {
        s += `<|start_header_id|>${m.role}<|end_header_id|>\n\n${m.content}<|eot_id|>`;
      }
      if (addGenerationPrompt) s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
      return s;
    }
    if (fmt === "gemma") {
      let s = "";
      for (const m of messages) {
        const role = m.role === "assistant" ? "model" : "user";
        s += `<start_of_turn>{role}\n${m.content}<end_of_turn>\n`.replace("{role}", role);
      }
      if (addGenerationPrompt) s += "<start_of_turn>model\n";
      return s;
    }
    if (fmt === "phi3") {
      let s = "";
      for (const m of messages) s += `<|${m.role}|>\n${m.content}<|end|>\n`;
      if (addGenerationPrompt) s += "<|assistant|>\n";
      return s;
    }
    if (fmt === "mistral") {
      let s = "";
      for (const m of messages) {
        if (m.role === "assistant") s += ` ${m.content}</s>`;
        else s += `[INST] ${m.content} [/INST]`;
      }
      return s;
    }
    let s = "";
    for (const m of messages) {
      const role = m.role.charAt(0).toUpperCase() + m.role.slice(1);
      s += `${role}: ${m.content}\n`;
    }
    if (addGenerationPrompt) s += "Assistant:";
    return s;
  }
}

// ---------------------------------------------------------------------------
// Universal Binary + WASM helpers (Browser & Node.js)
// ---------------------------------------------------------------------------

const isNode =
  typeof process !== "undefined" &&
  process.versions != null &&
  process.versions.node != null;

const hasWorker = !isNode && typeof Worker !== "undefined";

// ---------------------------------------------------------------------------
// Persistent Browser Model Weight Cache (OPFS primary + IndexedDB fallback)
// ---------------------------------------------------------------------------

const OPFS_CACHE_DIR = "lychee-model-cache-v1";
const IDB_CACHE_NAME = "lychee_cache_v1";
const IDB_STORE_NAME = "models";

function hashCacheKey(key) {
  const bytes = textEncoder.encode(key);
  let h1 = 0xcbf29ce484222325n;
  let h2 = 0x84222325cbf29ce4n;
  const prime1 = 0x100000001b3n;
  const prime2 = 0x100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (let i = 0; i < bytes.length; i++) {
    const b = BigInt(bytes[i]);
    h1 = ((h1 ^ b) * prime1) & mask;
    h2 = ((h2 ^ (b + BigInt((i + 1) & 0xff))) * prime2) & mask;
  }
  return h1.toString(16).padStart(16, "0") + h2.toString(16).padStart(16, "0");
}

function normalizeCacheKey(source, explicitKey = null) {
  if (explicitKey != null && String(explicitKey).length > 0) {
    return String(explicitKey);
  }
  if (source instanceof URL) return source.href;
  if (typeof source === "string") {
    try {
      const base = typeof location !== "undefined" ? location.href : undefined;
      return new URL(source, base).href;
    } catch {
      return source;
    }
  }
  if (typeof File !== "undefined" && source instanceof File && source.name) {
    return source.name;
  }
  return null;
}

function inferModelName(keyOrUrl) {
  if (!keyOrUrl) return "model.lychee";
  try {
    const u = new URL(keyOrUrl);
    const seg = u.pathname.split("/").filter(Boolean).pop();
    if (seg) return decodeURIComponent(seg);
  } catch {}
  const seg = String(keyOrUrl).split("/").filter(Boolean).pop();
  return seg || String(keyOrUrl);
}

function opfsHasWritable() {
  return (
    !isNode &&
    typeof navigator !== "undefined" &&
    navigator.storage != null &&
    typeof navigator.storage.getDirectory === "function" &&
    typeof FileSystemFileHandle !== "undefined" &&
    typeof FileSystemFileHandle.prototype.createWritable === "function"
  );
}

async function getOpfsDir(create = true) {
  if (
    isNode ||
    typeof navigator === "undefined" ||
    !navigator.storage ||
    typeof navigator.storage.getDirectory !== "function"
  ) {
    return null;
  }
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(OPFS_CACHE_DIR, { create });
  } catch {
    return null;
  }
}

function openCacheIDB() {
  return new Promise((resolve, reject) => {
    if (isNode || typeof indexedDB === "undefined") {
      return reject(new Error("IndexedDB unavailable"));
    }
    const req = indexedDB.open(IDB_CACHE_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(IDB_STORE_NAME)) {
        req.result.createObjectStore(IDB_STORE_NAME, { keyPath: "key" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function opfsGet(key) {
  const dir = await getOpfsDir(false);
  if (!dir) return null;
  const id = hashCacheKey(key);
  try {
    const metaHandle = await dir.getFileHandle(`${id}.meta.json`);
    const metaFile = await metaHandle.getFile();
    const meta = JSON.parse(await metaFile.text());
    if (!meta || !meta.complete || meta.key !== key) return null;
    const dataHandle = await dir.getFileHandle(`${id}.lychee`);
    const file = await dataHandle.getFile();
    if (!file || file.size === 0) return null;
    if (meta.size > 0 && file.size !== meta.size) return null;
    return { file, meta, storage: "opfs" };
  } catch {
    return null;
  }
}

async function opfsWriteMeta(dir, id, meta) {
  const metaHandle = await dir.getFileHandle(`${id}.meta.json`, { create: true });
  const mw = await metaHandle.createWritable();
  await mw.write(JSON.stringify(meta));
  await mw.close();
}

async function opfsPutBlob(key, blob, meta = {}) {
  if (!opfsHasWritable()) return null;
  const dir = await getOpfsDir(true);
  if (!dir) return null;
  const id = hashCacheKey(key);
  let writable = null;
  try {
    try { await dir.removeEntry(`${id}.meta.json`); } catch {}
    const dataHandle = await dir.getFileHandle(`${id}.lychee`, { create: true });
    writable = await dataHandle.createWritable();
    const CHUNK = 8 * 1024 * 1024;
    for (let off = 0; off < blob.size; off += CHUNK) {
      const slice = blob.slice(off, Math.min(off + CHUNK, blob.size));
      await writable.write(slice);
    }
    await writable.close();
    writable = null;
    const savedMeta = {
      key,
      name: meta.name || inferModelName(key),
      url: meta.url || null,
      size: blob.size,
      etag: meta.etag || null,
      lastModified: meta.lastModified || null,
      savedAt: Date.now(),
      complete: true,
    };
    await opfsWriteMeta(dir, id, savedMeta);
    const file = await dataHandle.getFile();
    return { file, meta: savedMeta, storage: "opfs" };
  } catch {
    if (writable) {
      try { await writable.abort(); } catch {}
    }
    try { await dir.removeEntry(`${id}.lychee`); } catch {}
    try { await dir.removeEntry(`${id}.meta.json`); } catch {}
    return null;
  }
}

async function opfsPutStream(key, readable, meta = {}, onProgress = null) {
  if (!opfsHasWritable()) return null;
  const dir = await getOpfsDir(true);
  if (!dir) return null;
  const id = hashCacheKey(key);
  let writable = null;
  let received = 0;
  const expectedTotal = meta.expectedSize || 0;
  try {
    try { await dir.removeEntry(`${id}.meta.json`); } catch {}
    const dataHandle = await dir.getFileHandle(`${id}.lychee`, { create: true });
    writable = await dataHandle.createWritable();
    const reader = readable.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        await writable.write(value);
        received += value.byteLength;
        if (onProgress) onProgress(received, expectedTotal || received, "download");
      }
    }
    await writable.close();
    writable = null;
    if (received === 0 || (expectedTotal > 0 && !meta.isCompressed && received !== expectedTotal)) {
      try { await dir.removeEntry(`${id}.lychee`); } catch {}
      throw new Error(`Incomplete download (${received} / ${expectedTotal} bytes)`);
    }
    const savedMeta = {
      key,
      name: meta.name || inferModelName(key),
      url: meta.url || null,
      size: received,
      etag: meta.etag || null,
      lastModified: meta.lastModified || null,
      savedAt: Date.now(),
      complete: true,
    };
    await opfsWriteMeta(dir, id, savedMeta);
    const file = await dataHandle.getFile();
    return { file, meta: savedMeta, storage: "opfs" };
  } catch (err) {
    if (writable) {
      try { await writable.abort(); } catch {}
    }
    try { await dir.removeEntry(`${id}.lychee`); } catch {}
    try { await dir.removeEntry(`${id}.meta.json`); } catch {}
    throw err;
  }
}

async function opfsList() {
  const dir = await getOpfsDir(false);
  if (!dir) return [];
  const items = [];
  try {
    for await (const [entryName, handle] of dir.entries()) {
      if (!entryName.endsWith(".meta.json") || handle.kind !== "file") continue;
      try {
        const f = await handle.getFile();
        const meta = JSON.parse(await f.text());
        if (meta && meta.complete && meta.key) {
          items.push({
            key: meta.key,
            name: meta.name || inferModelName(meta.key),
            url: meta.url || null,
            size: meta.size || 0,
            etag: meta.etag || null,
            lastModified: meta.lastModified || null,
            savedAt: meta.savedAt || 0,
            storage: "opfs",
          });
        }
      } catch {}
    }
  } catch {}
  return items;
}

async function opfsDelete(key) {
  const dir = await getOpfsDir(false);
  if (!dir) return false;
  const id = hashCacheKey(key);
  let removed = false;
  try { await dir.removeEntry(`${id}.meta.json`); removed = true; } catch {}
  try { await dir.removeEntry(`${id}.lychee`); removed = true; } catch {}
  return removed;
}

async function opfsClear() {
  const dir = await getOpfsDir(false);
  if (!dir) return;
  try {
    const names = [];
    for await (const [entryName] of dir.entries()) names.push(entryName);
    for (const n of names) {
      try { await dir.removeEntry(n); } catch {}
    }
  } catch {}
}

async function idbGet(key) {
  try {
    const db = await openCacheIDB();
    const rec = await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE_NAME, "readonly");
      const req = tx.objectStore(IDB_STORE_NAME).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
    if (!rec || !(rec.blob instanceof Blob) || rec.blob.size === 0) return null;
    return {
      file: rec.blob,
      meta: {
        key: rec.key,
        name: rec.name || inferModelName(rec.key),
        url: rec.url || null,
        size: rec.size || rec.blob.size,
        etag: rec.etag || null,
        lastModified: rec.lastModified || null,
        savedAt: rec.savedAt || 0,
      },
      storage: "indexeddb",
    };
  } catch {
    return null;
  }
}

async function idbPut(key, blob, meta = {}) {
  try {
    const db = await openCacheIDB();
    const record = {
      key,
      name: meta.name || inferModelName(key),
      url: meta.url || null,
      size: blob.size,
      etag: meta.etag || null,
      lastModified: meta.lastModified || null,
      savedAt: Date.now(),
      blob,
    };
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE_NAME, "readwrite");
      tx.objectStore(IDB_STORE_NAME).put(record);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
    return true;
  } catch {
    return false;
  }
}

async function idbList() {
  try {
    const db = await openCacheIDB();
    const rows = await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE_NAME, "readonly");
      const req = tx.objectStore(IDB_STORE_NAME).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
    return rows.map((r) => ({
      key: r.key,
      name: r.name || inferModelName(r.key),
      url: r.url || null,
      size: r.size || r.blob?.size || 0,
      etag: r.etag || null,
      lastModified: r.lastModified || null,
      savedAt: r.savedAt || 0,
      storage: "indexeddb",
    }));
  } catch {
    return [];
  }
}

async function idbDelete(key) {
  try {
    const db = await openCacheIDB();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE_NAME, "readwrite");
      tx.objectStore(IDB_STORE_NAME).delete(key);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
    return true;
  } catch {
    return false;
  }
}

async function idbClear() {
  try {
    const db = await openCacheIDB();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE_NAME, "readwrite");
      tx.objectStore(IDB_STORE_NAME).clear();
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
  } catch {}
}

/**
 * Persistent browser weight cache backed by OPFS (Origin Private File System)
 * with automatic IndexedDB fallback. Streams large `.lychee` models directly to
 * disk without extra RAM spikes and returns disk-backed `File`/`Blob` handles.
 */
export class LycheeCache {
  static normalizeKey(urlOrKey) {
    return normalizeCacheKey(urlOrKey);
  }

  static async get(keyOrUrl) {
    if (isNode) return null;
    const key = normalizeCacheKey(keyOrUrl);
    if (!key) return null;
    const fromOpfs = await opfsGet(key);
    if (fromOpfs) return fromOpfs;
    return await idbGet(key);
  }

  static async has(keyOrUrl) {
    const entry = await LycheeCache.get(keyOrUrl);
    return entry !== null;
  }

  static async put(keyOrUrl, data, meta = {}) {
    if (isNode) return false;
    const key = normalizeCacheKey(keyOrUrl);
    if (!key) return false;
    let blob;
    if (typeof Blob !== "undefined" && data instanceof Blob) {
      blob = data;
    } else if (data instanceof Uint8Array || data instanceof ArrayBuffer || ArrayBuffer.isView(data)) {
      blob = new Blob([data], { type: "application/octet-stream" });
    } else {
      throw new TypeError("LycheeCache.put expects Blob, File, Uint8Array, or ArrayBuffer");
    }
    if (opfsHasWritable()) {
      const saved = await opfsPutBlob(key, blob, meta);
      if (saved) return true;
    }
    return await idbPut(key, blob, meta);
  }

  static async list() {
    if (isNode) return [];
    const [oItems, iItems] = await Promise.all([opfsList(), idbList()]);
    const byKey = new Map();
    for (const item of iItems) byKey.set(item.key, item);
    for (const item of oItems) byKey.set(item.key, item);
    return Array.from(byKey.values()).sort((a, b) => (b.savedAt || 0) - (a.savedAt || 0));
  }

  static async delete(keyOrUrl) {
    if (isNode) return false;
    const key = normalizeCacheKey(keyOrUrl);
    if (!key) return false;
    const [a, b] = await Promise.all([opfsDelete(key), idbDelete(key)]);
    return a || b;
  }

  static async clear() {
    if (isNode) return;
    await Promise.all([opfsClear(), idbClear()]);
  }

  static async fetchAndCache(url, options = {}) {
    const href = url instanceof URL ? url.href : String(url);
    const cacheMode = options.cache ?? true; // true | false | "reload" | "revalidate"
    const cacheKey = normalizeCacheKey(href, options.cacheKey);
    const onProgress = options.onProgress || null;

    if (!isNode && cacheMode !== false && cacheMode !== "reload" && cacheKey) {
      const cached = await LycheeCache.get(cacheKey);
      if (cached) {
        if (cacheMode === "revalidate" && (cached.meta.etag || cached.meta.lastModified)) {
          try {
            const head = await fetch(href, { method: "HEAD" });
            if (head.ok) {
              const remoteEtag = head.headers.get("etag");
              const remoteMod = head.headers.get("last-modified");
              const unchanged =
                (cached.meta.etag && remoteEtag && cached.meta.etag === remoteEtag) ||
                (!cached.meta.etag && cached.meta.lastModified && remoteMod && cached.meta.lastModified === remoteMod);
              if (unchanged) {
                return { source: cached.file, fromCache: true, cacheKey, storage: cached.storage };
              }
            }
          } catch {
            // Offline or CORS HEAD blocked -> serve cached copy
            return { source: cached.file, fromCache: true, cacheKey, storage: cached.storage };
          }
        } else {
          return { source: cached.file, fromCache: true, cacheKey, storage: cached.storage };
        }
      }
    }

    const resp = await fetch(href);
    if (!resp.ok) throw new Error(`Failed to fetch ${href}: HTTP ${resp.status}`);
    const contentLen = Number(resp.headers.get("content-length") || 0);
    const isCompressed = Boolean(resp.headers.get("content-encoding"));
    const meta = {
      name: options.cacheName || inferModelName(href),
      url: href,
      expectedSize: contentLen,
      isCompressed,
      etag: resp.headers.get("etag") || null,
      lastModified: resp.headers.get("last-modified") || null,
    };

    // Fast zero-RAM-spike path: stream directly from network -> OPFS disk file!
    if (!isNode && cacheMode !== false && cacheKey && resp.body && opfsHasWritable()) {
      try {
        const saved = await opfsPutStream(cacheKey, resp.body, meta, onProgress);
        if (saved) {
          return { source: saved.file, fromCache: false, cacheKey, storage: "opfs" };
        }
      } catch (err) {
        // If the network stream itself failed, rethrow unless it's a storage quota error
        if (err && /Incomplete download|network|Failed to fetch/i.test(String(err.message))) {
          throw err;
        }
        // Storage write failed after consuming body: fall through to fresh fetch without OPFS
        return await LycheeCache._fetchToBlobFallback(href, cacheMode, cacheKey, meta, onProgress);
      }
    }

    return await LycheeCache._readResponseToBlob(resp, cacheMode, cacheKey, meta, onProgress);
  }

  static async _fetchToBlobFallback(href, cacheMode, cacheKey, meta, onProgress) {
    const resp = await fetch(href);
    if (!resp.ok) throw new Error(`Failed to fetch ${href}: HTTP ${resp.status}`);
    return await LycheeCache._readResponseToBlob(resp, cacheMode, cacheKey, meta, onProgress);
  }

  static async _readResponseToBlob(resp, cacheMode, cacheKey, meta, onProgress) {
    const total = Number(resp.headers.get("content-length") || 0);
    let blob;
    if (resp.body && onProgress) {
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        onProgress(received, total || received, "download");
      }
      blob = new Blob(chunks, { type: "application/octet-stream" });
    } else {
      blob = await resp.blob();
      if (onProgress) onProgress(blob.size, blob.size, "download");
    }

    let storage = null;
    if (!isNode && cacheMode !== false && cacheKey) {
      const ok = await LycheeCache.put(cacheKey, blob, meta).catch(() => false);
      if (ok) storage = opfsHasWritable() ? "opfs" : "indexeddb";
    }
    return { source: blob, fromCache: false, cacheKey, storage };
  }
}

async function readBinarySource(source, onProgress) {
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  if (ArrayBuffer.isView(source)) {
    return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  }
  if (typeof Blob !== "undefined" && source instanceof Blob) {
    const ab = await source.arrayBuffer();
    if (onProgress) onProgress(ab.byteLength, ab.byteLength);
    return new Uint8Array(ab);
  }
  if (typeof source === "string" || source instanceof URL) {
    const str = source instanceof URL ? source.href : source;
    if (isNode && !str.startsWith("http://") && !str.startsWith("https://")) {
      const fs = await import("node:fs/promises");
      const fileUrl = str.startsWith("file://") ? new URL(str) : str;
      const buf = await fs.readFile(fileUrl);
      const arr = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
      if (onProgress) onProgress(arr.byteLength, arr.byteLength);
      return arr;
    }
    const resp = await fetch(str);
    if (!resp.ok) throw new Error(`Failed to fetch ${str}: HTTP ${resp.status}`);
    const total = Number(resp.headers.get("content-length") || 0);
    if (resp.body && onProgress) {
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        onProgress(received, total || received);
      }
      const out = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return out;
    }
    const ab = await resp.arrayBuffer();
    if (onProgress) onProgress(ab.byteLength, ab.byteLength);
    return new Uint8Array(ab);
  }
  throw new TypeError("Unsupported model source: expected URL, path, File/Blob, ArrayBuffer, or Uint8Array");
}

let cachedWasmModule = null;

async function instantiateLycheeWasm(options = {}) {
  if (options.wasmBytes) {
    const { instance } = await WebAssembly.instantiate(options.wasmBytes, {});
    return instance.exports;
  }
  if (!cachedWasmModule) {
    const wasmUrl = options.wasmUrl || new URL("./lychee_wasm.wasm", import.meta.url);
    const bytes = await readBinarySource(wasmUrl);
    cachedWasmModule = await WebAssembly.compile(bytes);
  }
  const instance = await WebAssembly.instantiate(cachedWasmModule, {});
  return instance.exports;
}

// ---------------------------------------------------------------------------
// Dedicated Worker Client (WASM SIMD128 off main thread)
// ---------------------------------------------------------------------------

class WasmWorkerClient {
  constructor(workerUrl) {
    const resolved = new URL(workerUrl, typeof location !== "undefined" ? location.href : import.meta.url);
    this._blobUrl = null;
    if (typeof location !== "undefined" && resolved.origin !== location.origin) {
      // Cross-origin CDN (e.g. jsDelivr): wrap in a same-origin module Blob Worker
      const blob = new Blob([`import ${JSON.stringify(resolved.href)};`], { type: "text/javascript" });
      this._blobUrl = URL.createObjectURL(blob);
      this.worker = new Worker(this._blobUrl, { type: "module" });
    } else {
      this.worker = new Worker(resolved, { type: "module" });
    }
    this._nextId = 1;
    this._pending = new Map();
    this._onProgress = null;

    this.worker.onmessage = (ev) => {
      const msg = ev.data;
      if (msg.type === "progress") {
        if (this._onProgress) this._onProgress(msg.loaded, msg.total, "load");
        return;
      }
      const entry = this._pending.get(msg.id);
      if (!entry) return;
      if (msg.type === "token") {
        if (entry.onTokenId) entry.onTokenId(msg.tokenId);
        return;
      }
      this._pending.delete(msg.id);
      if (msg.type === "error") {
        entry.reject(new Error(msg.message));
      } else {
        entry.resolve(msg);
      }
    };
    this.worker.onerror = (err) => {
      for (const [, entry] of this._pending) {
        entry.reject(new Error(err.message || "Worker error"));
      }
      this._pending.clear();
    };
  }

  _call(payload, onTokenId = null) {
    const id = this._nextId++;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject, onTokenId });
      this.worker.postMessage({ ...payload, id });
    });
  }

  async load(source, options = {}) {
    this._onProgress = options.onProgress || null;
    const wasmUrl = String(options.wasmUrl || new URL("./lychee_wasm.wasm", import.meta.url));
    const res = await this._call({
      type: "load",
      source: source instanceof URL ? source.href : source,
      wasmUrl,
      wasmBytes: options.wasmBytes || null,
      maxSeqLen: options.maxSeqLen ?? 2048,
    });
    this._onProgress = null;
    return res;
  }

  abort() {
    this.worker.postMessage({ type: "abort" });
  }

  reset() {
    return this._call({ type: "reset" });
  }

  truncate(pos) {
    return this._call({ type: "truncate", pos });
  }

  generate(params, onTokenId) {
    return this._call({ type: "generate", ...params }, onTokenId);
  }

  dispose() {
    try {
      this.worker.postMessage({ type: "dispose", id: 0 });
    } catch {}
    this.worker.terminate();
    if (this._blobUrl) {
      URL.revokeObjectURL(this._blobUrl);
      this._blobUrl = null;
    }
  }
}

// ---------------------------------------------------------------------------
// LycheeModel (Unified WebGPU + WASM SIMD128 Worker + Direct WASM API)
// ---------------------------------------------------------------------------

export class LycheeModel {
  constructor({
    backend,
    backendLabel,
    wasm = null,
    handle = -1,
    gpu = null,
    worker = null,
    metadata,
    tokenizer,
    fileSizeBytes,
    maxSeqLen,
    fromCache = false,
    cacheKey = null,
    cacheStorage = null,
  }) {
    this.backend = backend; // "webgpu" | "wasm-worker" | "wasm"
    this.backendLabel = backendLabel;
    this._wasm = wasm;
    this._handle = handle;
    this._gpu = gpu;
    this._worker = worker;
    this.metadata = metadata;
    this.architecture = metadata.architecture || "llama";
    this.config = metadata.config || {};
    this.tokenizer = tokenizer;
    this.fileSizeBytes = fileSizeBytes;
    this.maxSeqLen = maxSeqLen;
    this.fromCache = fromCache;
    this.cacheKey = cacheKey;
    this.cacheStorage = cacheStorage;
    this._pos = 0;
    this._disposed = false;
  }

  /**
   * Detect available acceleration backends in the current environment.
   */
  static async detectCapabilities() {
    const webgpu = await LycheeWebGPUEngine.isAvailable();
    let wasmSimd = false;
    try {
      // Minimal valid WASM SIMD128 validation probe (v128.const)
      wasmSimd = WebAssembly.validate(
        new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11])
      );
    } catch {}
    return {
      webgpu,
      wasmSimd,
      worker: hasWorker,
      opfs: opfsHasWritable(),
      indexedDB: !isNode && typeof indexedDB !== "undefined",
      isMobile: typeof navigator !== "undefined" && /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent),
    };
  }

  static isCached(urlOrKey) {
    return LycheeCache.has(urlOrKey);
  }

  static listCache() {
    return LycheeCache.list();
  }

  static async getCached(urlOrKey) {
    const entry = await LycheeCache.get(urlOrKey);
    return entry ? entry.file : null;
  }

  static putCache(key, data, meta = {}) {
    return LycheeCache.put(key, data, meta);
  }

  static deleteCache(urlOrKey) {
    return LycheeCache.delete(urlOrKey);
  }

  static clearCache() {
    return LycheeCache.clear();
  }

  /**
   * Load a `.lychee` model from URL, File/Blob, Node file path, ArrayBuffer, or Uint8Array.
   *
   * In web browsers, URL-based models are **automatically cached on disk** (OPFS primary with
   * IndexedDB fallback) so subsequent visits load instantly without re-downloading.
   * Pass `{ cache: false }` to disable caching, `{ cache: "reload" }` to force a fresh download,
   * or `{ cache: "revalidate" }` to check ETag/Last-Modified before reusing cache.
   *
   * Automatically picks WebGPU (fastest!) -> WASM SIMD128 Web Worker -> Direct WASM SIMD128.
   */
  static async load(source, options = {}) {
    const requestedBackend = options.backend || "auto"; // "auto" | "webgpu" | "wasm"
    const maxSeqLen = options.maxSeqLen ?? 2048;
    const onLoadProgress = options.onProgress ? (l, t) => options.onProgress(l, t, "load") : null;

    let resolvedSource = source;
    let fromCache = false;
    let cacheKey = null;
    let cacheStorage = null;
    let pendingBlobCache = null;

    const isUrlSource = typeof source === "string" || source instanceof URL;
    const isBlobSource = typeof Blob !== "undefined" && source instanceof Blob;

    // 0. Resolve & automatically cache URL sources in the browser (single fetch + disk-backed File/Blob!)
    if (!isNode && isUrlSource) {
      const cacheOpt = options.cache ?? true;
      if (cacheOpt !== false) {
        const res = await LycheeCache.fetchAndCache(source, {
          cache: cacheOpt,
          cacheKey: options.cacheKey,
          cacheName: options.cacheName,
          onProgress: options.onProgress,
        });
        resolvedSource = res.source;
        fromCache = res.fromCache;
        cacheKey = res.cacheKey;
        cacheStorage = res.storage;
      }
    } else if (!isNode && isBlobSource && (options.cache === true || options.cacheKey)) {
      cacheKey = normalizeCacheKey(source, options.cacheKey);
      if (cacheKey) {
        pendingBlobCache = {
          key: cacheKey,
          blob: source,
          name: options.cacheName || (typeof File !== "undefined" && source instanceof File ? source.name : cacheKey),
        };
      }
    }

    const finalizeModel = async (model) => {
      if (pendingBlobCache) {
        const ok = await LycheeCache.put(pendingBlobCache.key, pendingBlobCache.blob, {
          name: pendingBlobCache.name,
        }).catch(() => false);
        if (ok) {
          model.cacheStorage = opfsHasWritable() ? "opfs" : "indexeddb";
        }
      }
      return model;
    };

    // 1. Try WebGPU first in browser when requestedBackend is "auto" or "webgpu"
    if (!isNode && (requestedBackend === "auto" || requestedBackend === "webgpu")) {
      const gpuAvail = await LycheeWebGPUEngine.isAvailable();
      if (gpuAvail) {
        try {
          if (typeof resolvedSource === "string" || resolvedSource instanceof URL) {
            const bytes = await readBinarySource(resolvedSource, options.onProgress);
            resolvedSource = bytes;
          }
          const parsed = await parseLycheeStructure(resolvedSource);
          if (LycheeWebGPUEngine.supportsModel(parsed.metadata, parsed.tensors)) {
            const gpu = await LycheeWebGPUEngine.create(parsed, {
              maxSeqLen,
              onProgress: onLoadProgress,
            });
            return await finalizeModel(
              new LycheeModel({
                backend: "webgpu",
                backendLabel: `WebGPU (${gpu.gpuName})`,
                gpu,
                metadata: gpu.metadata,
                tokenizer: new LycheeTokenizer(gpu.tokenizerData),
                fileSizeBytes: gpu.fileSizeBytes,
                maxSeqLen: gpu.maxSeqLen,
                fromCache,
                cacheKey,
                cacheStorage,
              })
            );
          } else if (requestedBackend === "webgpu") {
            throw new Error("This architecture (MoE/Mamba) requires the WASM SIMD128 backend");
          }
        } catch (err) {
          if (requestedBackend === "webgpu") throw err;
          console.warn("[lychee] WebGPU init failed, falling back to WASM SIMD128:", err.message);
        }
      } else if (requestedBackend === "webgpu") {
        throw new Error("WebGPU is not available in this browser");
      }
    }

    // 2. Browser WASM SIMD128 inside Dedicated Web Worker (zero UI freeze + 1.0x peak RAM!)
    const useWorker = hasWorker && options.useWorker !== false;
    if (useWorker) {
      try {
        const workerUrl = options.workerUrl || new URL("./lychee_worker.js", import.meta.url);
        const worker = new WasmWorkerClient(workerUrl);
        const res = await worker.load(resolvedSource, { ...options, onProgress: onLoadProgress, maxSeqLen });
        return await finalizeModel(
          new LycheeModel({
            backend: "wasm-worker",
            backendLabel: res.isSimd ? "WASM SIMD128 (Worker)" : "WASM (Worker)",
            worker,
            metadata: res.metadata,
            tokenizer: new LycheeTokenizer(res.tokenizerData),
            fileSizeBytes: res.fileSizeBytes,
            maxSeqLen: Math.min(maxSeqLen, res.metadata.config?.max_position_embeddings || maxSeqLen),
            fromCache,
            cacheKey,
            cacheStorage,
          })
        );
      } catch (err) {
        console.warn("[lychee] Worker init failed, falling back to direct WASM:", err.message);
      }
    }

    // 3. Direct WASM SIMD128 (Node.js or main-thread fallback) with zero-copy owned allocation!
    const [wasm, modelBytes] = await Promise.all([
      instantiateLycheeWasm(options),
      readBinarySource(resolvedSource, onLoadProgress),
    ]);

    let handle = -1;
    if (typeof wasm.lychee_alloc_owned === "function" && typeof wasm.lychee_load_owned === "function") {
      const ptr = wasm.lychee_alloc_owned(modelBytes.byteLength);
      if (!ptr) throw new Error("WASM memory allocation failed for .lychee model");
      new Uint8Array(wasm.memory.buffer, ptr, modelBytes.byteLength).set(modelBytes);
      handle = wasm.lychee_load_owned(ptr, modelBytes.byteLength, maxSeqLen);
    } else {
      const ptr = wasm.lychee_alloc(modelBytes.byteLength);
      if (!ptr) throw new Error("WASM memory allocation failed for .lychee model");
      new Uint8Array(wasm.memory.buffer, ptr, modelBytes.byteLength).set(modelBytes);
      handle = wasm.lychee_load(ptr, modelBytes.byteLength, maxSeqLen);
      wasm.lychee_free(ptr, modelBytes.byteLength);
    }

    if (handle < 0) {
      const errPtr = wasm.lychee_last_error_ptr();
      const errLen = wasm.lychee_last_error_len();
      const msg = textDecoder.decode(new Uint8Array(wasm.memory.buffer, errPtr, errLen));
      throw new Error(`Failed to load .lychee model: ${msg}`);
    }

    const metaPtr = wasm.lychee_get_metadata_ptr(handle);
    const metaLen = wasm.lychee_get_metadata_len(handle);
    const metadata = JSON.parse(textDecoder.decode(new Uint8Array(wasm.memory.buffer, metaPtr, metaLen)));

    const tokPtr = wasm.lychee_get_tokenizer_ptr(handle);
    const tokLen = wasm.lychee_get_tokenizer_len(handle);
    const tokenizer = new LycheeTokenizer(
      JSON.parse(textDecoder.decode(new Uint8Array(wasm.memory.buffer, tokPtr, tokLen)))
    );

    const isSimd = typeof wasm.lychee_is_simd === "function" ? wasm.lychee_is_simd() === 1 : false;

    return await finalizeModel(
      new LycheeModel({
        backend: "wasm",
        backendLabel: isSimd ? "WASM SIMD128" : "WASM",
        wasm,
        handle,
        metadata,
        tokenizer,
        fileSizeBytes: modelBytes.byteLength,
        maxSeqLen: Math.min(maxSeqLen, metadata.config?.max_position_embeddings || maxSeqLen),
        fromCache,
        cacheKey,
        cacheStorage,
      })
    );
  }

  _checkAlive() {
    if (this._disposed) throw new Error("LycheeModel has been disposed");
  }

  _lastError() {
    const ptr = this._wasm.lychee_last_error_ptr();
    const len = this._wasm.lychee_last_error_len();
    return textDecoder.decode(new Uint8Array(this._wasm.memory.buffer, ptr, len));
  }

  get pos() {
    if (this._gpu) return this._gpu.pos;
    if (this._wasm && this._handle >= 0 && typeof this._wasm.lychee_get_pos === "function") {
      return this._wasm.lychee_get_pos(this._handle);
    }
    return this._pos;
  }

  info() {
    return {
      modelName: this.metadata.model_name || "unknown",
      architecture: this.architecture,
      backend: this.backend,
      backendLabel: this.backendLabel,
      fileSizeBytes: this.fileSizeBytes,
      maxSeqLen: this.maxSeqLen,
      fromCache: this.fromCache,
      cacheKey: this.cacheKey,
      cacheStorage: this.cacheStorage,
      config: this.config,
      lychee: this.metadata.lychee || {},
      vocabSize: this.tokenizer.vocabSize,
      chatFormat: this.tokenizer.chatFormat,
    };
  }

  tokenize(text, addBos = null) {
    return this.tokenizer.encode(text, addBos);
  }

  detokenize(ids, skipSpecial = true) {
    return this.tokenizer.decode(ids, skipSpecial);
  }

  reset() {
    this._checkAlive();
    this._pos = 0;
    if (this._gpu) {
      this._gpu.reset();
    } else if (this._worker) {
      this._worker.reset();
    } else {
      this._wasm.lychee_reset(this._handle);
    }
  }

  truncatePos(newPos) {
    this._checkAlive();
    this._pos = Math.min(this._pos, newPos);
    if (this._gpu) {
      this._gpu.truncatePos(newPos);
    } else if (this._worker) {
      this._worker.truncate(newPos);
    } else if (typeof this._wasm.lychee_truncate === "function") {
      this._wasm.lychee_truncate(this._handle, newPos >>> 0);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (this._gpu) this._gpu.dispose();
    if (this._worker) this._worker.dispose();
    if (this._wasm && this._handle >= 0) this._wasm.lychee_unload(this._handle);
  }

  /**
   * Synchronous single-token forward pass (Direct WASM backend; used by Node parity tests).
   */
  forwardToken(tokenId) {
    this._checkAlive();
    if (this._gpu) {
      return this._gpu.forwardToken(tokenId);
    }
    if (!this._wasm) {
      throw new Error("forwardToken() is only available on direct WASM or WebGPU backend");
    }
    const rc = this._wasm.lychee_forward_token(this._handle, tokenId >>> 0);
    if (rc !== 0) throw new Error(`WASM forwardToken failed (${rc}): ${this._lastError()}`);
    const ptr = this._wasm.lychee_get_logits_ptr(this._handle);
    const len = this._wasm.lychee_get_logits_len(this._handle);
    return new Float32Array(this._wasm.memory.buffer, ptr, len).slice();
  }

  /**
   * Core generation helper supporting pre-tokenized IDs, KV prefix reuse, streaming callback,
   * abort signal, and detailed performance telemetry.
   */
  async generateFromIds(promptIds, options = {}) {
    this._checkAlive();
    const maxTokens = options.maxTokens ?? 128;
    const temperature = options.temperature ?? 0.7;
    const topK = options.topK ?? 40;
    const topP = options.topP ?? 0.9;
    const repeatPenalty = options.repeatPenalty ?? 1.1;
    const seed = options.seed ?? Math.floor(Math.random() * 0x7fffffff);
    const resetState = options.resetState ?? true;
    const truncateTo = options.truncateTo ?? -1;
    const signal = options.signal ?? null;
    const onToken = options.onToken ?? null;

    if (!promptIds || promptIds.length === 0) {
      promptIds = [Math.max(0, this.tokenizer.bosId)];
    }

    const decoder = this.tokenizer.createStreamDecoder(true);
    const generatedIds = [];
    let text = "";
    const tStart = performance.now();
    let prefillMs = 0;
    let decodeMs = 0;
    let ttftMs = 0;

    // --- Path A: WebGPU Compute Engine ---
    if (this._gpu) {
      if (resetState) this._gpu.reset();
      else if (truncateTo >= 0) this._gpu.truncatePos(truncateTo);

      const useGpuArgmax = temperature <= 0 && Math.abs(repeatPenalty - 1.0) <= 1e-6;
      const tPre0 = performance.now();
      let result = await this._gpu.forwardTokensPrefill(promptIds, useGpuArgmax);
      prefillMs = performance.now() - tPre0;

      const tDec0 = performance.now();
      const seedBig = BigInt(seed);

      for (let step = 0; step < maxTokens; step++) {
        if (signal?.aborted) break;
        const nextId = useGpuArgmax
          ? result
          : this._gpu.sampleFromLogits(result, temperature, topK, topP, repeatPenalty, step === 0 ? seedBig : 0n);

        if (nextId < 0 || this.tokenizer.eosIds.has(nextId)) break;

        if (generatedIds.length === 0) ttftMs = performance.now() - tStart;
        generatedIds.push(nextId);
        const piece = decoder.push(nextId);
        if (piece) {
          text += piece;
          if (onToken) onToken(piece);
        }

        if (step + 1 < maxTokens && this._gpu.pos < this._gpu.maxSeqLen) {
          result = await this._gpu.stepAndRead(nextId, useGpuArgmax);
        } else {
          break;
        }
      }
      const tail = decoder.flush();
      if (tail) {
        text += tail;
        if (onToken) onToken(tail);
      }
      decodeMs = performance.now() - tDec0;
      this._pos = this._gpu.pos;
    }
    // --- Path B: WASM SIMD128 Dedicated Web Worker ---
    else if (this._worker) {
      const onAbort = () => this._worker.abort();
      if (signal) signal.addEventListener("abort", onAbort, { once: true });
      try {
        const res = await this._worker.generate(
          {
            promptIds,
            maxTokens,
            temperature,
            topK,
            topP,
            repeatPenalty,
            seed,
            resetState,
            truncateTo,
          },
          (tokenId) => {
            if (generatedIds.length === 0) ttftMs = performance.now() - tStart;
            generatedIds.push(tokenId);
            const piece = decoder.push(tokenId);
            if (piece) {
              text += piece;
              if (onToken) onToken(piece);
            }
          }
        );
        const tail = decoder.flush();
        if (tail) {
          text += tail;
          if (onToken) onToken(tail);
        }
        prefillMs = res.prefillMs;
        decodeMs = res.decodeMs;
        this._pos = res.pos;
      } finally {
        if (signal) signal.removeEventListener("abort", onAbort);
      }
    }
    // --- Path C: Direct WASM SIMD128 (Node.js / fallback) ---
    else {
      if (resetState) this._wasm.lychee_reset(this._handle);
      else if (truncateTo >= 0 && typeof this._wasm.lychee_truncate === "function") {
        this._wasm.lychee_truncate(this._handle, truncateTo >>> 0);
      }

      const tPre0 = performance.now();
      if (typeof this._wasm.lychee_forward_tokens === "function") {
        const n = promptIds.length;
        const pPtr = this._wasm.lychee_alloc(n * 4);
        const u32 = new Uint32Array(this._wasm.memory.buffer, pPtr, n);
        for (let i = 0; i < n; i++) u32[i] = promptIds[i] >>> 0;
        const rc = this._wasm.lychee_forward_tokens(this._handle, pPtr, n);
        this._wasm.lychee_free(pPtr, n * 4);
        if (rc !== 0) throw new Error(`Prompt prefill failed: ${this._lastError()}`);
      } else {
        for (const tid of promptIds) {
          const rc = this._wasm.lychee_forward_token(this._handle, tid >>> 0);
          if (rc !== 0) throw new Error(`Prompt prefill failed: ${this._lastError()}`);
        }
      }
      prefillMs = performance.now() - tPre0;

      const tDec0 = performance.now();
      const seedBig = BigInt(seed);
      for (let step = 0; step < maxTokens; step++) {
        if (signal?.aborted) break;
        const nextId = this._wasm.lychee_sample_next(
          this._handle,
          temperature,
          topK >>> 0,
          topP,
          repeatPenalty,
          step === 0 ? seedBig : 0n
        );
        if (nextId < 0 || this.tokenizer.eosIds.has(nextId)) break;

        if (generatedIds.length === 0) ttftMs = performance.now() - tStart;
        generatedIds.push(nextId);
        const piece = decoder.push(nextId);
        if (piece) {
          text += piece;
          if (onToken) onToken(piece);
        }

        if (step + 1 < maxTokens) {
          const rc = this._wasm.lychee_forward_token(this._handle, nextId >>> 0);
          if (rc !== 0) break;
        }
      }
      const tail = decoder.flush();
      if (tail) {
        text += tail;
        if (onToken) onToken(tail);
      }
      decodeMs = performance.now() - tDec0;
      this._pos = this._wasm.lychee_get_pos(this._handle);
    }

    const elapsedMs = performance.now() - tStart;
    const tokens = generatedIds.length;
    return {
      text,
      tokenIds: generatedIds,
      tokens,
      promptTokens: promptIds.length,
      prefillMs,
      decodeMs,
      ttftMs: ttftMs || prefillMs,
      elapsedMs,
      tokensPerSec: decodeMs > 0 ? (tokens * 1000) / decodeMs : 0,
      overallTokensPerSec: elapsedMs > 0 ? (tokens * 1000) / elapsedMs : 0,
      prefillTokensPerSec: prefillMs > 0 ? (promptIds.length * 1000) / prefillMs : 0,
      backend: this.backendLabel,
    };
  }

  /**
   * Async generator streaming decoded text pieces token-by-token.
   */
  async *stream(prompt, options = {}) {
    const queue = [];
    let done = false;
    let error = null;
    let notify = null;

    const promptIds = this.tokenize(prompt);
    const promise = this.generateFromIds(promptIds, {
      ...options,
      onToken: (piece) => {
        queue.push(piece);
        if (notify) {
          const fn = notify;
          notify = null;
          fn();
        }
      },
    })
      .then(() => {
        done = true;
        if (notify) {
          const fn = notify;
          notify = null;
          fn();
        }
      })
      .catch((err) => {
        error = err;
        done = true;
        if (notify) {
          const fn = notify;
          notify = null;
          fn();
        }
      });

    while (!done || queue.length > 0) {
      if (queue.length > 0) {
        yield queue.shift();
      } else {
        await new Promise((r) => (notify = r));
      }
    }
    await promise;
    if (error) throw error;
  }

  /**
   * Generate a full response for a raw text prompt.
   */
  async generate(prompt, options = {}) {
    const promptIds = this.tokenize(prompt);
    return this.generateFromIds(promptIds, options);
  }

  /**
   * Generate a chat completion from `[{ role: "user" | "assistant" | "system", content: "..." }]`.
   */
  async chat(messages, options = {}) {
    const prompt = this.tokenizer.formatChat(messages, true);
    return this.generate(prompt, options);
  }

  createChatSession({ systemPrompt = null } = {}) {
    return new LycheeChatSession(this, systemPrompt);
  }
}

export class LycheeChatSession {
  constructor(model, systemPrompt = null) {
    this.model = model;
    this.messages = [];
    this._cachedIds = [];
    if (systemPrompt) {
      this.messages.push({ role: "system", content: systemPrompt });
    }
  }

  async send(userMessage, options = {}) {
    this.messages.push({ role: "user", content: userMessage });
    const prompt = this.model.tokenizer.formatChat(this.messages, true);
    const fullPromptIds = this.model.tokenize(prompt);

    // Prefix KV-cache reuse! Only process the new delta tokens on multi-turn chats!
    const isMamba = (this.model.config.layer_types || []).some((t) => String(t).startsWith("mamba"));
    let prefixLen = 0;
    if (!isMamba && this._cachedIds.length > 0 && this.model.pos >= this._cachedIds.length) {
      const maxCheck = Math.min(this._cachedIds.length, fullPromptIds.length - 1);
      while (prefixLen < maxCheck && this._cachedIds[prefixLen] === fullPromptIds[prefixLen]) {
        prefixLen++;
      }
    }

    let result;
    const usedPrefix = prefixLen > 0 ? prefixLen : 0;
    const deltaIds = usedPrefix > 0 ? fullPromptIds.slice(usedPrefix) : fullPromptIds;
    if (usedPrefix > 0) {
      result = await this.model.generateFromIds(deltaIds, {
        ...options,
        resetState: false,
        truncateTo: usedPrefix,
      });
    } else {
      result = await this.model.generateFromIds(fullPromptIds, {
        ...options,
        resetState: true,
      });
    }

    this.messages.push({ role: "assistant", content: result.text });
    // Keep exact token list currently resident in the KV cache (matches model.pos 1:1!)
    const allIds = fullPromptIds.concat(result.tokenIds || []);
    this._cachedIds = allIds.slice(0, this.model.pos);
    return result;
  }

  reset(keepSystem = true) {
    if (keepSystem && this.messages.length > 0 && this.messages[0].role === "system") {
      this.messages = [this.messages[0]];
    } else {
      this.messages = [];
    }
    this._cachedIds = [];
    this.model.reset();
  }
}
