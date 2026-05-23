"""
benchmark/compare_precision.py

Comprehensive benchmark comparing FP32, BF16, and INT8 inference.
Reports perplexity, latency (p50/p95/p99), throughput, and memory usage.

This is the experiment design and reporting component —
demonstrating ability to design, execute, and report ML experiments clearly.
"""

import argparse
import json
import time
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset


@dataclass
class BenchmarkResult:
    precision:       str
    model_size_mb:   float
    perplexity:      float
    p50_latency_ms:  float
    p95_latency_ms:  float
    p99_latency_ms:  float
    throughput_toks: float
    memory_mb:       Optional[float]
    ppl_delta:       Optional[float] = None   # vs FP32 baseline
    speedup:         Optional[float] = None   # vs FP32 baseline
    size_reduction:  Optional[float] = None   # % vs FP32


def model_size_mb(model: nn.Module) -> float:
    return round(sum(p.numel() * p.element_size()
                     for p in model.parameters()) / 1e6, 1)


def compute_perplexity(model, tokenizer, n_samples=50, seq_len=128,
                        device="cpu") -> float:
    model.eval()
    dataset = load_dataset("wikitext", "wikitext-103-v1", split="validation")
    texts = [t for t in dataset["text"] if len(t.strip()) > 50][:n_samples]

    total_loss, count = 0.0, 0
    with torch.no_grad():
        for text in texts:
            try:
                inputs = tokenizer(text, return_tensors="pt",
                                   truncation=True, max_length=seq_len)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                labels = inputs["input_ids"].clone()
                outputs = model(**inputs, labels=labels)
                total_loss += outputs.loss.item()
                count += 1
            except Exception:
                continue

    return torch.exp(torch.tensor(total_loss / max(count, 1))).item()


def benchmark_latency(model, tokenizer, n_runs=50, seq_len=128,
                       device="cpu") -> dict:
    model.eval()
    dummy = tokenizer("The quick brown fox jumps over the lazy dog " * 5,
                      return_tensors="pt", truncation=True,
                      max_length=seq_len, padding="max_length")
    dummy = {k: v.to(device) for k, v in dummy.items()}

    latencies = []
    with torch.no_grad():
        for _ in range(5): model(**dummy)  # warmup
        for _ in range(n_runs):
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(**dummy)
            if device == "cuda": torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    s = sorted(latencies); n = len(s)
    return {
        "p50": round(s[n//2], 2),
        "p95": round(s[int(n*.95)], 2),
        "p99": round(s[int(n*.99)], 2),
        "throughput": round(seq_len * 1000 / (sum(latencies)/n), 1),
    }


def run_benchmark(model_name: str, precision: str,
                   checkpoint: Optional[str] = None) -> BenchmarkResult:
    """Run full benchmark for a given precision configuration."""
    print(f"\n--- Benchmarking {precision} ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Load model in correct dtype
    if precision == "FP32":
        model = GPT2LMHeadModel.from_pretrained(model_name, torch_dtype=torch.float32)
    elif precision == "BF16":
        model = GPT2LMHeadModel.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    elif precision == "INT8":
        model = GPT2LMHeadModel.from_pretrained(model_name, torch_dtype=torch.float32)
        from torch.quantization import quantize_dynamic
        model = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        device = "cpu"  # Dynamic quant on CPU

    if precision != "INT8":
        model = model.to(device)
    model.eval()

    # Load checkpoint if provided
    if checkpoint and precision != "INT8":
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state.get("model_state_dict", state))

    # Memory usage
    mem_mb = None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        dummy = tokenizer("test", return_tensors="pt").to(device)
        with torch.no_grad(): model(**dummy)
        mem_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1)

    ppl  = compute_perplexity(model, tokenizer, device=device)
    lat  = benchmark_latency(model, tokenizer, device=device)
    size = model_size_mb(model)

    print(f"  PPL: {ppl:.2f} | Size: {size}MB | "
          f"p50: {lat['p50']}ms | Throughput: {lat['throughput']} tok/s")

    return BenchmarkResult(
        precision=precision,
        model_size_mb=size,
        perplexity=ppl,
        p50_latency_ms=lat["p50"],
        p95_latency_ms=lat["p95"],
        p99_latency_ms=lat["p99"],
        throughput_toks=lat["throughput"],
        memory_mb=mem_mb,
    )


def print_comparison_table(results: list[BenchmarkResult]):
    """Print a formatted comparison table with relative metrics."""
    baseline = next(r for r in results if r.precision == "FP32")

    for r in results:
        if r.precision != "FP32":
            r.ppl_delta      = round(r.perplexity - baseline.perplexity, 2)
            r.speedup        = round(baseline.p50_latency_ms / r.p50_latency_ms, 2)
            r.size_reduction = round((1 - r.model_size_mb / baseline.model_size_mb) * 100, 1)

    print("\n" + "="*75)
    print("  Precision Comparison Report")
    print("="*75)
    header = f"  {'Metric':<28} {'FP32':>10} {'BF16':>12} {'INT8':>12}"
    print(header)
    print("  " + "-"*70)

    def row(label, attr, fmt="{:.2f}", suffix=""):
        vals = {r.precision: getattr(r, attr) for r in results}
        cells = {p: fmt.format(v) + suffix if v is not None else "—"
                 for p, v in vals.items()}
        print(f"  {label:<28} {cells.get('FP32','—'):>10} "
              f"{cells.get('BF16','—'):>12} {cells.get('INT8','—'):>12}")

    row("Perplexity",            "perplexity")
    row("PPL Delta vs FP32",     "ppl_delta", fmt="{:+.2f}")
    row("Model Size (MB)",       "model_size_mb", fmt="{:.1f}")
    row("Size Reduction (%)",    "size_reduction", fmt="{:.1f}", suffix="%")
    row("P50 Latency (ms)",      "p50_latency_ms")
    row("P95 Latency (ms)",      "p95_latency_ms")
    row("Throughput (tok/s)",    "throughput_toks", fmt="{:.1f}")
    row("Speedup vs FP32",       "speedup", fmt="{:.2f}", suffix="x")
    row("GPU Memory (MB)",       "memory_mb", fmt="{:.1f}")

    print("="*75)


def main(args):
    print("="*75)
    print("  Distributed ML — Precision Efficiency Benchmark")
    print(f"  Model: {args.model} | Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("="*75)

    precisions = ["FP32", "BF16", "INT8"]
    results = [run_benchmark(args.model, p, args.checkpoint) for p in precisions]

    print_comparison_table(results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      default="gpt2")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output",     default="benchmark_results.json")
    main(parser.parse_args())
