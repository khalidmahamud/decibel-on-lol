#!/usr/bin/env python
"""Benchmarking script for inference time measurement."""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from tqdm import tqdm

from freqgan import FrequencyGAN


def measure_inference_time(model, device, input_size, warmup_runs=50, test_runs=200):
    """Measure inference time statistics."""
    model.generator.eval()
    model.generator.to(device)

    # Create dummy input
    dummy_input = torch.randn(input_size).to(device)
    dummy_input = torch.clamp(dummy_input, -1.0, 1.0)
    dummy_input_01 = (dummy_input + 1.0) / 2.0

    # Warmup
    print(f"Warming up with {warmup_runs} runs...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.generator(dummy_input_01)

    if device == 'cuda':
        torch.cuda.synchronize()

    # Measure
    print(f"Measuring inference time over {test_runs} runs...")
    times = []

    with torch.no_grad():
        for _ in tqdm(range(test_runs), desc="Timing"):
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()

            _ = model.generator(dummy_input_01)

            if device == 'cuda':
                torch.cuda.synchronize()
            end = time.perf_counter()

            times.append((end - start) * 1000)

    times = np.array(times)

    return {
        'input_size': f"{input_size[2]}x{input_size[3]}",
        'batch_size': input_size[0],
        'device': device,
        'mean_ms': np.mean(times),
        'std_ms': np.std(times),
        'min_ms': np.min(times),
        'max_ms': np.max(times),
        'median_ms': np.median(times),
        'fps': 1000.0 / np.mean(times),
    }


def benchmark_for_paper(model, device='cuda'):
    """Generate paper-ready benchmark results."""
    print("="*60)
    print("FREQUENCYGAN INFERENCE BENCHMARK")
    print("="*60)

    results = measure_inference_time(
        model,
        device=device,
        input_size=(1, 3, 256, 256),
        warmup_runs=100,
        test_runs=300
    )

    print("\n" + "="*60)
    print("RESULTS (256x256 resolution)")
    print("="*60)
    print(f"Device: {device.upper()}")
    print(f"Input Size: {results['input_size']}")
    print(f"Inference Time: {results['mean_ms']:.2f} +/- {results['std_ms']:.2f} ms")
    print(f"FPS: {results['fps']:.1f}")
    print(f"Min/Max: {results['min_ms']:.2f} / {results['max_ms']:.2f} ms")
    print("="*60)

    return results


def main():
    parser = argparse.ArgumentParser(description='Benchmark FrequencyGAN')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'

    # Load model
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = FrequencyGAN(num_bands=3, lpips_net='alex')
    model.generator.load_state_dict(checkpoint['generator_state_dict'])
    model.to(device)

    # Run benchmark
    benchmark_for_paper(model, device=device)


if __name__ == '__main__':
    main()
