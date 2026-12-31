"""
Self-contained tokenizer extraction, encoding, decoding, and chat template formatting
for `.lychee` models.

Supports:
  - BPE (GPT-2 / LLaMA-3 / Qwen / Mistral / DeepSeek ByteLevel & standard BPE)
  - Unigram / SentencePiece (LLaMA-1/2, Gemma, Mixtral, Phi-3)
  - WordPiece (BERT-style)
  - Simple character / whitespace fallback

The serialized tokenizer JSON stored inside `.lychee` is compact and directly consumable
by BOTH the Python runtime and the Rust/WebAssembly runtime!
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Standard GPT-2 bytes-to-unicode reversible mapping (used by GPT-2, LLaMA 3, Qwen, DeepSeek)
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTES_TO_UNICODE = _bytes_to_unicode()
UNICODE_TO_BYTES = {v: k for k, v in BYTES_TO_UNICODE.items()}

# Standard GPT-2 pre-tokenization pattern (splits contractions, words, digits, punctuation, newlines)
_GPT2_PRE_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F]+| ?[0-9]+| ?[^\sA-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F0-9]+|\s+(?!\S)|\s+"""
)


def extract_hf_tokenizer(model_dir: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a self-contained Lychee tokenizer dict from a HuggingFace model directory."""
    tok_json_path = model_dir / "tokenizer.json"
    tok_cfg_path = model_dir / "tokenizer_config.json"

    tok_cfg: Dict[str, Any] = {}
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))

    bos_id = config.get("bos_token_id")
    eos_id = config.get("eos_token_id")
    pad_id = config.get("pad_token_id")
    if isinstance(eos_id, list):
        eos_ids = [int(x) for x in eos_id]
        eos_id = eos_ids[0] if eos_ids else 2
    else:
        eos_ids = [int(eos_id)] if eos_id is not None else []

    chat_template = tok_cfg.get("chat_template")
    if isinstance(chat_template, list) and chat_template:
        chat_template = chat_template[0].get("template", "")

    if tok_json_path.exists():
        raw = json.loads(tok_json_path.read_text(encoding="utf-8"))
        model = raw.get("model", {})
        mtype = model.get("type", "BPE").lower()

        vocab_raw = model.get("vocab", {})
        scores: List[float] = []
        if isinstance(vocab_raw, dict):
            max_id = max(vocab_raw.values()) if vocab_raw else -1
            vocab = [""] * (max_id + 1)
            for tok, idx in vocab_raw.items():
                vocab[int(idx)] = tok
        elif isinstance(vocab_raw, list):
            # Unigram format: [[token, score], ...]
            vocab = [item[0] for item in vocab_raw]
            scores = [float(item[1]) for item in vocab_raw]
        else:
            vocab = []

        # Merge added_tokens into vocab
        special_tokens: Dict[str, int] = {}
        for item in raw.get("added_tokens", []):
            idx = int(item["id"])
            content = item["content"]
            if idx >= len(vocab):
                vocab.extend([""] * (idx - len(vocab) + 1))
                if scores:
                    scores.extend([0.0] * (idx - len(scores) + 1))
            vocab[idx] = content
            if item.get("special", False):
                special_tokens[content] = idx

        # Merges (either ["a b", ...] or [["a", "b"], ...])
        merges_raw = model.get("merges", [])
        merges: List[str] = []
        for m in merges_raw:
            if isinstance(m, list):
                merges.append(f"{m[0]} {m[1]}")
            elif isinstance(m, str):
                merges.append(m)

        # Detect byte-level vs sentencepiece space prefix
        pre_tok = json.dumps(raw.get("pre_tokenizer", {}))
        decoder = json.dumps(raw.get("decoder", {}))
        byte_level = "ByteLevel" in pre_tok or "ByteLevel" in decoder or "Ġ" in "".join(vocab[:500])
        spm_space = "Metaspace" in pre_tok or "Metaspace" in decoder or "▁" in "".join(vocab[:500])

        return {
            "type": "bpe" if mtype == "bpe" else ("unigram" if mtype == "unigram" else mtype),
            "vocab": vocab,
            "merges": merges,
            "scores": scores,
            "special_tokens": special_tokens,
            "bos_id": int(bos_id) if bos_id is not None else -1,
            "eos_id": int(eos_id) if eos_id is not None else -1,
            "eos_ids": eos_ids,
            "pad_id": int(pad_id) if pad_id is not None else -1,
            "add_bos": bool(tok_cfg.get("add_bos_token", bos_id is not None)),
            "byte_level": byte_level,
            "spm_space": spm_space,
            "chat_format": _detect_chat_format(chat_template, special_tokens, config),
        }

    # Fallback: vocab.json + merges.txt (GPT-2 style)
    vocab_json = model_dir / "vocab.json"
    if vocab_json.exists():
        vmap = json.loads(vocab_json.read_text(encoding="utf-8"))
        max_id = max(vmap.values()) if vmap else -1
        vocab = [""] * (max_id + 1)
        for tok, idx in vmap.items():
            vocab[int(idx)] = tok
        merges = []
        merges_txt = model_dir / "merges.txt"
        if merges_txt.exists():
            for line in merges_txt.read_text(encoding="utf-8").splitlines():
                if line and not line.startswith("#"):
                    merges.append(line.strip())
        return {
            "type": "bpe",
            "vocab": vocab,
            "merges": merges,
            "scores": [],
            "special_tokens": {},
            "bos_id": int(bos_id) if bos_id is not None else -1,
            "eos_id": int(eos_id) if eos_id is not None else -1,
            "eos_ids": eos_ids,
            "pad_id": int(pad_id) if pad_id is not None else -1,
            "add_bos": False,
            "byte_level": True,
            "spm_space": False,
            "chat_format": "plain",
        }

    # Minimal fallback tokenizer (e.g. for custom/synthetic models without tokenizer files)
    vocab_size = int(config.get("vocab_size", 256))
    vocab = [chr(i) if 32 <= i < 127 else f"<0x{i:02X}>" for i in range(min(256, vocab_size))]
    while len(vocab) < vocab_size:
        vocab.append(f"<tok_{len(vocab)}>")
    return {
        "type": "byte",
        "vocab": vocab,
        "merges": [],
        "scores": [],
        "special_tokens": {},
        "bos_id": int(bos_id) if bos_id is not None else 1,
        "eos_id": int(eos_id) if eos_id is not None else 2,
        "eos_ids": eos_ids or [2],
        "pad_id": int(pad_id) if pad_id is not None else 0,
        "add_bos": False,
        "byte_level": False,
        "spm_space": False,
        "chat_format": "plain",
    }


def _detect_chat_format(
    chat_template: Optional[str],
    special_tokens: Dict[str, int],
    config: Dict[str, Any],
) -> str:
    tpl = chat_template or ""
    if "<|im_start|>" in tpl or "<|im_start|>" in special_tokens:
        return "chatml"
    if "<|start_header_id|>" in tpl or "<|start_header_id|>" in special_tokens:
        return "llama3"
    if "<start_of_turn>" in tpl or "<start_of_turn>" in special_tokens:
        return "gemma"
    if "[INST]" in tpl:
        return "mistral"
    if "<|user|>" in tpl or "<|user|>" in special_tokens:
        return "phi3"
    arch = str(config.get("model_type", "")).lower()
    if "qwen" in arch:
        return "chatml"
    if "gemma" in arch:
        return "gemma"
    if "phi" in arch:
        return "phi3"
    return "plain"


class LycheeTokenizer:
    """Fast pure-Python tokenizer matching the Rust/WASM tokenizer 1:1."""

    def __init__(self, data: Dict[str, Any]) -> None:
        self.type: str = data.get("type", "bpe")
        self.vocab: List[str] = list(data.get("vocab", []))
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.merges: List[str] = list(data.get("merges", []))
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(self.merges):
            parts = m.split(" ", 1)
            if len(parts) == 2:
                self.merge_ranks[(parts[0], parts[1])] = rank
        self.scores: List[float] = list(data.get("scores", []))
        self.special_tokens: Dict[str, int] = dict(data.get("special_tokens", {}))
        self.bos_id: int = int(data.get("bos_id", -1))
        self.eos_id: int = int(data.get("eos_id", -1))
        self.eos_ids: set[int] = set(int(x) for x in data.get("eos_ids", []))
        if self.eos_id >= 0:
            self.eos_ids.add(self.eos_id)
        self.pad_id: int = int(data.get("pad_id", -1))
        self.add_bos: bool = bool(data.get("add_bos", False))
        self.byte_level: bool = bool(data.get("byte_level", False))
        self.spm_space: bool = bool(data.get("spm_space", False))
        self.chat_format: str = str(data.get("chat_format", "plain"))

        # Precompile special-token split regex (longest first)
        if self.special_tokens:
            ordered = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re: Optional[re.Pattern[str]] = re.compile(
                "(" + "|".join(re.escape(s) for s in ordered) + ")"
            )
        else:
            self._special_re = None

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _bpe_word(self, word: str) -> List[str]:
        if not word:
            return []
        symbols = list(word)
        if not self.merge_ranks:
            return symbols
        while len(symbols) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(symbols) - 1):
                r = self.merge_ranks.get((symbols[i], symbols[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            merged = symbols[best_idx] + symbols[best_idx + 1]
            symbols = symbols[:best_idx] + [merged] + symbols[best_idx + 2 :]
        return symbols

    def _encode_segment(self, text: str) -> List[int]:
        if not text:
            return []

        if self.type == "byte":
            return [b if b < len(self.vocab) else 0 for b in text.encode("utf-8")]

        if self.byte_level:
            chunks = _GPT2_PRE_RE.findall(text) or [text]
            ids: List[int] = []
            for raw_chunk in chunks:
                mapped = "".join(BYTES_TO_UNICODE[b] for b in raw_chunk.encode("utf-8"))
                for tok in self._bpe_word(mapped):
                    tid = self.token_to_id.get(tok)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        for ch in tok:
                            ids.append(self.token_to_id.get(ch, 0))
            return ids

        # SentencePiece / Unigram / standard BPE
        proc = text.replace(" ", "▁") if self.spm_space else text
        if self.spm_space and not proc.startswith("▁"):
            proc = "▁" + proc

        if self.merge_ranks:
            ids = []
            for tok in self._bpe_word(proc):
                tid = self.token_to_id.get(tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    ids.extend(self._fallback_bytes(tok))
            return ids

        # Longest-match greedy / score-guided encoding for Unigram/SPM
        ids = []
        i = 0
        n = len(proc)
        while i < n:
            best_len = 0
            best_id = -1
            max_l = min(32, n - i)
            for l in range(max_l, 0, -1):
                sub = proc[i : i + l]
                tid = self.token_to_id.get(sub)
                if tid is not None:
                    best_len = l
                    best_id = tid
                    break
            if best_id >= 0:
                ids.append(best_id)
                i += best_len
            else:
                ids.extend(self._fallback_bytes(proc[i]))
                i += 1
        return ids

    def _fallback_bytes(self, s: str) -> List[int]:
        out: List[int] = []
        for b in s.encode("utf-8"):
            hex_tok = f"<0x{b:02X}>"
            if hex_tok in self.token_to_id:
                out.append(self.token_to_id[hex_tok])
            elif b < len(self.vocab):
                out.append(b)
            else:
                out.append(0)
        return out

    def encode(self, text: str, add_bos: Optional[bool] = None) -> List[int]:
        ids: List[int] = []
        use_bos = self.add_bos if add_bos is None else add_bos
        if use_bos and self.bos_id >= 0:
            ids.append(self.bos_id)

        if self._special_re is not None:
            parts = self._special_re.split(text)
            for part in parts:
                if not part:
                    continue
                if part in self.special_tokens:
                    ids.append(self.special_tokens[part])
                else:
                    ids.extend(self._encode_segment(part))
        else:
            ids.extend(self._encode_segment(text))
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        special_ids = set(self.special_tokens.values()) if skip_special_tokens else set()
        pieces: List[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                pieces.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if tid in special_ids or tid < 0 or tid >= len(self.vocab):
                continue
            tok = self.vocab[tid]
            if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                try:
                    byte_buf.append(int(tok[3:5], 16))
                    continue
                except ValueError:
                    pass
            if self.byte_level:
                for ch in tok:
                    b = UNICODE_TO_BYTES.get(ch)
                    if b is not None:
                        byte_buf.append(b)
                    else:
                        flush_bytes()
                        pieces.append(ch)
            else:
                flush_bytes()
                pieces.append(tok.replace("▁", " ") if self.spm_space else tok)

        flush_bytes()
        text = "".join(pieces)
        if self.spm_space and text.startswith(" "):
            text = text[1:]
        return text

    def format_chat(self, messages: List[Dict[str, str]], add_generation_prompt: bool = True) -> str:
        fmt = self.chat_format
        if fmt == "chatml":
            parts = []
            for m in messages:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
            return "".join(parts)

        if fmt == "llama3":
            parts = []
            for m in messages:
                parts.append(
                    f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"
                )
            if add_generation_prompt:
                parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return "".join(parts)

        if fmt == "gemma":
            parts = []
            for m in messages:
                role = "model" if m["role"] == "assistant" else "user"
                parts.append(f"<start_of_turn>{role}\n{m['content']}<end_of_turn>\n")
            if add_generation_prompt:
                parts.append("<start_of_turn>model\n")
            return "".join(parts)

        if fmt == "phi3":
            parts = []
            for m in messages:
                parts.append(f"<|{m['role']}|>\n{m['content']}<|end|>\n")
            if add_generation_prompt:
                parts.append("<|assistant|>\n")
            return "".join(parts)

        if fmt == "mistral":
            parts = []
            for m in messages:
                if m["role"] == "user":
                    parts.append(f"[INST] {m['content']} [/INST]")
                elif m["role"] == "assistant":
                    parts.append(f" {m['content']}</s>")
                else:
                    parts.append(f"[INST] {m['content']} [/INST]")
            return "".join(parts)

        # Plain fallback
        parts = []
        for m in messages:
            role = m["role"].capitalize()
            parts.append(f"{role}: {m['content']}\n")
        if add_generation_prompt:
            parts.append("Assistant:")
        return "".join(parts)
