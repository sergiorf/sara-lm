"""Train and benchmark the standalone Sara LM engineering pilot."""

import argparse
from array import array
import ctypes
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int = 512
    width: int = 320
    heads: int = 5
    layers: int = 8


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width, bias=False),
        )

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.attention_norm(x))
        qkv = qkv.reshape(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        x = x + self.attention_out(attention.transpose(1, 2).reshape(batch, length, width))
        return x + self.feed_forward(x)


class SaraLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.positions = nn.Embedding(config.context, config.width)
        self.blocks = nn.Sequential(*(Block(config) for _ in range(config.layers)))
        self.norm = nn.LayerNorm(config.width)
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens):
        # Index selection avoids the dense embedding backward that failed on Arc 140V.
        embeddings = self.tokens.weight.index_select(0, tokens.flatten())
        embeddings = embeddings.reshape(*tokens.shape, self.tokens.embedding_dim)
        hidden = self.blocks(embeddings + self.positions.weight[:tokens.size(1)])
        return F.linear(self.norm(hidden), self.tokens.weight)


def make_batch(tokens, generator, batch_size, context, device):
    starts = torch.randint(len(tokens) - context, (batch_size, 1), generator=generator)
    offsets = torch.arange(context + 1)
    rows = tokens[starts + offsets].to(device)
    return rows[:, :-1], rows[:, 1:]


def read_tokens(data, expected, vocab_size, context):
    tokens = array("H")
    tokens.frombytes(data)
    if sys.byteorder != "little":
        tokens.byteswap()
    if len(tokens) != expected or len(tokens) <= context or max(tokens) >= vocab_size:
        raise ValueError("Token file does not match the corpus manifest or context size")
    return torch.tensor(tokens, dtype=torch.long)


def windows_memory_used():
    if sys.platform != "win32":
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("load", ctypes.c_uint32),
            ("total_physical", ctypes.c_uint64),
            ("available_physical", ctypes.c_uint64),
            ("total_page_file", ctypes.c_uint64),
            ("available_page_file", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("available_virtual", ctypes.c_uint64),
            ("available_extended_virtual", ctypes.c_uint64),
        ]

    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.total_physical - status.available_physical


@torch.inference_mode()
def evaluate(model, tokens, get_loss):
    model.eval()
    generator = torch.Generator().manual_seed(777)
    loss = sum(get_loss(tokens, generator).item() for _ in range(12)) / 12
    model.train()
    if not math.isfinite(loss):
        raise RuntimeError("Validation loss is non-finite")
    return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--steps", type=int, required=True, help="Total optimizer steps")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", choices=("xpu", "cpu"), default="xpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.steps < 1:
        parser.error("steps and batch size must be positive")
    if args.checkpoint.exists() != args.resume:
        parser.error("Use --resume for an existing checkpoint or choose a new path")
    xpu = args.device == "xpu"
    if args.precision == "bf16" and not xpu:
        parser.error("This pilot uses BF16 only on XPU")
    if xpu and not torch.xpu.is_available():
        raise SystemExit("PyTorch could not initialize an Intel XPU. Use --device cpu for a separate run.")
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    initial_system_memory = windows_memory_used()
    peak_system_memory = initial_system_memory

    manifest = json.loads((args.corpus / "manifest.json").read_text(encoding="utf-8"))
    config = Config(manifest["vocab_size"])
    signature = {
        "model": asdict(config),
        "batch_size": args.batch_size,
        "precision": args.precision,
    }
    signature["tokenizer_sha256"] = hashlib.sha256(
        (args.corpus / "tokenizer.json").read_bytes()
    ).hexdigest()
    corpus = {}
    for split in ("train", "validation"):
        data = (args.corpus / f"{split}.bin").read_bytes()
        signature[f"{split}_sha256"] = hashlib.sha256(data).hexdigest()
        corpus[split] = read_tokens(data, manifest[split]["tokens"], config.vocab_size, config.context)

    model = SaraLM(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    generator = torch.Generator().manual_seed(2027)
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["signature"] != signature:
            parser.error("Checkpoint corpus, architecture, or batch size differs")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["sampler"])
        start_step = checkpoint["step"]
        del checkpoint
    if args.steps <= start_step:
        parser.error("steps must exceed the checkpoint step")

    def get_loss(tokens, sampler):
        inputs, targets = make_batch(tokens, sampler, args.batch_size, config.context, args.device)
        with torch.autocast(
            args.device, dtype=torch.bfloat16, enabled=args.precision == "bf16"
        ):
            logits = model(inputs)
            return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))

    device_name = torch.xpu.get_device_name(0) if xpu else "CPU"
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"device={device_name} torch={torch.__version__} parameters={parameters:,} "
          f"context={config.context} batch_size={args.batch_size}", flush=True)
    before = evaluate(model, corpus["validation"], get_loss)
    print(f"step={start_step} validation_loss={before:.4f}", flush=True)
    if xpu:
        torch.xpu.reset_peak_memory_stats()
    warmup = min(4, args.steps - start_step - 1)
    timed_seconds = 0.0
    for step in range(start_step + 1, args.steps + 1):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = get_loss(corpus["train"], generator)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        optimizer.step()
        last_loss = loss.item()
        if xpu:
            torch.xpu.synchronize()
        if step > start_step + warmup:
            timed_seconds += time.perf_counter() - started
        system_memory = windows_memory_used()
        if system_memory is not None:
            peak_system_memory = max(peak_system_memory or 0, system_memory)
        if step == start_step + 1 or step % 8 == 0 or step == args.steps:
            print(f"step={step} train_loss={last_loss:.4f}", flush=True)

    peak_mib = round(torch.xpu.max_memory_allocated() / 2**20, 1) if xpu else None
    after = evaluate(model, corpus["validation"], get_loss)
    metrics = {
        "device": device_name,
        "parameters": parameters,
        "precision": args.precision,
        "first_step": start_step,
        "last_step": args.steps,
        "optimizer_tokens": (args.steps - start_step) * args.batch_size * config.context,
        "validation_loss_before": before,
        "validation_loss_after": after,
        "tokens_per_second": round(
            (args.steps - start_step - warmup) * args.batch_size * config.context / timed_seconds, 1
        ),
        "xpu_peak_allocated_mib": peak_mib,
        "windows_initial_used_mib": (
            round(initial_system_memory / 2**20, 1) if initial_system_memory is not None else None
        ),
        "windows_sampled_peak_used_mib": (
            round(peak_system_memory / 2**20, 1) if peak_system_memory is not None else None
        ),
    }
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    partial = args.checkpoint.with_name(args.checkpoint.name + ".partial")
    torch.save({
        "signature": signature,
        "step": args.steps,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "sampler": generator.get_state(),
        "metrics": metrics,
    }, partial)
    partial.replace(args.checkpoint)
    args.checkpoint.with_suffix(f".step{args.steps}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
