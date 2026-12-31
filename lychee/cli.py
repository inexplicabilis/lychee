"""
Command-line interface for inspecting and chatting with `.lychee` models in Python.

Usage:
  python -m lychee.cli inspect model.lychee
  python -m lychee.cli chat model.lychee --system "You are a helpful assistant."
  python -m lychee.cli generate model.lychee --prompt "Hello world" --max-tokens 64
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from .format import inspect_lychee
from .runtime import LycheeModel


def main() -> None:
    parser = argparse.ArgumentParser(prog="lychee", description="Lychee AI model CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a .lychee file header, architecture, and compression")
    p_ins.add_argument("model", help="Path to .lychee file")

    p_gen = sub.add_parser("generate", help="Generate text from a prompt")
    p_gen.add_argument("model", help="Path to .lychee file")
    p_gen.add_argument("--prompt", required=True, help="Input prompt")
    p_gen.add_argument("--max-tokens", type=int, default=128)
    p_gen.add_argument("--temperature", type=float, default=0.7)
    p_gen.add_argument("--top-k", type=int, default=40)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.add_argument("--seed", type=int, default=None)

    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat in the terminal")
    p_chat.add_argument("model", help="Path to .lychee file")
    p_chat.add_argument("--system", default=None, help="Optional system prompt")
    p_chat.add_argument("--max-tokens", type=int, default=256)
    p_chat.add_argument("--temperature", type=float, default=0.7)

    args = parser.parse_args()

    if args.command == "inspect":
        info = inspect_lychee(args.model)
        print(json.dumps(info, indent=2))
        return

    if args.command == "generate":
        with LycheeModel.load(args.model) as model:
            t0 = time.perf_counter()
            count = 0

            def _cb(tok: str) -> None:
                nonlocal count
                count += 1
                sys.stdout.write(tok)
                sys.stdout.flush()

            model.generate(
                args.prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                seed=args.seed,
                on_token=_cb,
            )
            dt = time.perf_counter() - t0
            print(f"\n\n[{count} chunks in {dt:.2f}s ({count / max(dt, 1e-6):.1f} tok/s)]")
        return

    if args.command == "chat":
        with LycheeModel.load(args.model) as model:
            meta = model.info()
            print(
                f"Loaded {meta['model_name']} ({meta['architecture']}, "
                f"{meta['lychee'].get('avg_bits_per_weight', '?')} bpw). Type /exit or /reset."
            )
            session = model.create_chat_session(system_prompt=args.system)
            while True:
                try:
                    user = input("\nYou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not user:
                    continue
                if user in ("/exit", "/quit"):
                    break
                if user == "/reset":
                    session.reset()
                    print("[session reset]")
                    continue
                sys.stdout.write("AI> ")
                sys.stdout.flush()
                session.send(
                    user,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    on_token=lambda t: (sys.stdout.write(t), sys.stdout.flush()),
                )
                print()


if __name__ == "__main__":
    main()
