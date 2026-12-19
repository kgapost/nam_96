"""
Time and memory per training step for the 96 kHz WaveNets on your GPU, to pick
batch_size / accumulate_grad_batches in learning/hq_96k.json.

    python experiments/bench_gpu.py
"""

import time

import torch

from nam.models.factory import init as init_model


def wavenet_config(channels: int, num_layers: int) -> dict:
    dilations = [2**i for i in range(num_layers)]
    half = channels // 2
    return {
        "layers_configs": [
            {
                "condition_size": 1,
                "input_size": 1,
                "channels": channels,
                "head": {"out_channels": half, "kernel_size": 1, "bias": False},
                "kernel_size": 3,
                "dilations": dilations,
                "activation": "Tanh",
            },
            {
                "condition_size": 1,
                "input_size": channels,
                "channels": half,
                "head": {"out_channels": 1, "kernel_size": 1, "bias": True},
                "kernel_size": 3,
                "dilations": dilations,
                "activation": "Tanh",
            },
        ],
        "head_scale": 0.02,
    }


def bench(name: str, channels: int, num_layers: int, ny: int, batch_sizes):
    net = init_model(
        name="WaveNet", kwargs={"config": wavenet_config(channels, num_layers)}
    ).cuda()
    rf = net.receptive_field
    optimizer = torch.optim.Adam(net.parameters(), 1e-3)
    print(f"{name}: {channels}/{channels // 2} channels, receptive field {rf}")
    for batch_size in batch_sizes:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn(batch_size, ny + rf - 1, device="cuda")
            y = torch.randn(batch_size, ny, device="cuda")
            for i in range(8):
                if i == 3:
                    torch.cuda.synchronize()
                    t0 = time.time()
                optimizer.zero_grad()
                loss = torch.mean((net(x, pad_start=False) - y) ** 2)
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 5
            print(
                f"  batch {batch_size:2d}: {1000 * dt:5.0f} ms/step, "
                f"{1000 * dt * 16 / batch_size:5.0f} ms per 16 segments, "
                f"peak {torch.cuda.max_memory_allocated() / 2**20:5.0f} MiB"
            )
        except torch.OutOfMemoryError:
            print(f"  batch {batch_size:2d}: out of memory")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found.")
    torch.backends.cudnn.benchmark = True
    for name, channels in (("standard", 16), ("large", 24), ("xl", 32)):
        bench(name, channels, num_layers=11, ny=16_384, batch_sizes=(16, 8, 4))


if __name__ == "__main__":
    main()
