export type LycheeCacheMode = boolean | "reload" | "revalidate";

export interface LycheeCacheEntry {
  key: string;
  name: string;
  url: string | null;
  size: number;
  etag: string | null;
  lastModified: string | null;
  savedAt: number;
  storage: "opfs" | "indexeddb";
}

export interface LycheeLoadOptions {
  backend?: "auto" | "webgpu" | "wasm";
  useWorker?: boolean;
  wasmUrl?: string | URL;
  workerUrl?: string | URL;
  wasmBytes?: ArrayBuffer | Uint8Array;
  maxSeqLen?: number;
  /** Persistent browser weight cache (OPFS + IndexedDB fallback). Defaults to `true` for URL loads. */
  cache?: LycheeCacheMode;
  /** Custom cache key (defaults to normalized URL or File.name). */
  cacheKey?: string;
  /** Optional friendly display name stored with cached metadata. */
  cacheName?: string;
  onProgress?: (loaded: number, total: number, phase?: "download" | "load") => void;
}

export interface LycheeGenerateOptions {
  maxTokens?: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  repeatPenalty?: number;
  seed?: number;
  resetState?: boolean;
  truncateTo?: number;
  signal?: AbortSignal;
  onToken?: (piece: string) => void;
}

export interface LycheeGenerateResult {
  text: string;
  tokenIds: number[];
  tokens: number;
  promptTokens: number;
  prefillMs: number;
  decodeMs: number;
  ttftMs: number;
  elapsedMs: number;
  tokensPerSec: number;
  overallTokensPerSec: number;
  prefillTokensPerSec: number;
  backend: string;
}

export interface LycheeChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export declare class LycheeTokenizer {
  readonly type: string;
  readonly vocabSize: number;
  readonly chatFormat: string;
  encode(text: string, addBos?: boolean | null): number[];
  decode(ids: number[], skipSpecialTokens?: boolean): string;
  formatChat(messages: LycheeChatMessage[], addGenerationPrompt?: boolean): string;
}

export declare class LycheeChatSession {
  messages: LycheeChatMessage[];
  send(userMessage: string, options?: LycheeGenerateOptions): Promise<LycheeGenerateResult>;
  reset(keepSystem?: boolean): void;
}

export declare class LycheeCache {
  static normalizeKey(urlOrKey: string | URL): string | null;
  static has(keyOrUrl: string | URL): Promise<boolean>;
  static get(keyOrUrl: string | URL): Promise<{
    file: File | Blob;
    meta: Omit<LycheeCacheEntry, "storage">;
    storage: "opfs" | "indexeddb";
  } | null>;
  static put(
    keyOrUrl: string | URL,
    data: Blob | File | Uint8Array | ArrayBuffer,
    meta?: Partial<Omit<LycheeCacheEntry, "key" | "size" | "savedAt" | "storage">>
  ): Promise<boolean>;
  static list(): Promise<LycheeCacheEntry[]>;
  static delete(keyOrUrl: string | URL): Promise<boolean>;
  static clear(): Promise<void>;
}

export declare class LycheeModel {
  readonly backend: "webgpu" | "wasm-worker" | "wasm";
  readonly backendLabel: string;
  readonly metadata: Record<string, any>;
  readonly architecture: string;
  readonly config: Record<string, any>;
  readonly tokenizer: LycheeTokenizer;
  readonly fileSizeBytes: number;
  readonly maxSeqLen: number;
  readonly fromCache: boolean;
  readonly cacheKey: string | null;
  readonly cacheStorage: "opfs" | "indexeddb" | null;
  readonly pos: number;

  static detectCapabilities(): Promise<{
    webgpu: boolean;
    wasmSimd: boolean;
    worker: boolean;
    opfs: boolean;
    indexedDB: boolean;
    isMobile: boolean;
  }>;

  static isCached(urlOrKey: string | URL): Promise<boolean>;
  static listCache(): Promise<LycheeCacheEntry[]>;
  static getCached(urlOrKey: string | URL): Promise<File | Blob | null>;
  static putCache(
    key: string | URL,
    data: Blob | File | Uint8Array | ArrayBuffer,
    meta?: Partial<Omit<LycheeCacheEntry, "key" | "size" | "savedAt" | "storage">>
  ): Promise<boolean>;
  static deleteCache(urlOrKey: string | URL): Promise<boolean>;
  static clearCache(): Promise<void>;

  static load(
    source: string | URL | Blob | File | ArrayBuffer | Uint8Array,
    options?: LycheeLoadOptions
  ): Promise<LycheeModel>;

  info(): {
    modelName: string;
    architecture: string;
    backend: string;
    backendLabel: string;
    fileSizeBytes: number;
    maxSeqLen: number;
    fromCache: boolean;
    cacheKey: string | null;
    cacheStorage: "opfs" | "indexeddb" | null;
    config: Record<string, any>;
    lychee: Record<string, any>;
    vocabSize: number;
    chatFormat: string;
  };

  tokenize(text: string, addBos?: boolean | null): number[];
  detokenize(ids: number[], skipSpecial?: boolean): string;
  forwardToken(tokenId: number): Float32Array | Promise<Float32Array>;
  reset(): void;
  truncatePos(newPos: number): void;
  dispose(): void;
  stream(prompt: string, options?: LycheeGenerateOptions): AsyncGenerator<string, void, unknown>;
  generate(prompt: string, options?: LycheeGenerateOptions): Promise<LycheeGenerateResult>;
  chat(messages: LycheeChatMessage[], options?: LycheeGenerateOptions): Promise<LycheeGenerateResult>;
  createChatSession(opts?: { systemPrompt?: string | null }): LycheeChatSession;
}
