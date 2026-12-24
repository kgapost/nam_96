"""
Time and memory per training step for every model in the 85/341/683 ms x
48/96/192 kHz grid, on this GPU, so the total training time can be planned
before the grid is started.

    python experiments/bench_grid.py                 # TF32 off (full FP32)
    python experiments/bench_grid.py --tf32 both     # compare TF32 off/on
    python experiments/bench_grid.py --batch-sizes 16 8

Prints ms per segment, which is what the cost table in the README is in, plus
peak memory, and an estimate of the hours for the whole grid.
"""

import argparse
import time

import torch

from nam.models.factory import init as init_model

# window (ms) -> max dilation per sample rate, from the handoff's config table.
MAX_DILATION = {
    85: {48_000: 512, 96_000: 1024, 192_000: 2048},
    341: {48_000: 2048, 96_000: 4096, 192_000: 8192},
    683: {48_000: 4096, 96_000: 8192, 192_000: 16384},
}
RATES = (48_000, 96_000, 192_000)
WINDOWS = (85, 341, 683)
CHANNELS = 24  # Large
NY_AT_48K = 8192
SEGMENTS_PER_EPOCH = 2_100  # the extended capture file, at every rate
EPOCHS = 800  # run_grid.py's default
# Two rigs x nine models, plus one 683 ms / 96 kHz control per rig.
MODELS_IN_GRID = 2 * 9 + 2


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


def num_layers_for(window_ms: int, rate: int) -> int:
    return MAX_DILATION[window_ms][rate].bit_length()


def set_tf32(enabled: bool) -> None:
    torch.backends.cudnn.allow_tf32 = enabled
    torch.backends.cuda.matmul.allow_tf32 = enabled


def bench_one(window_ms: int, rate: int, batch_size: int, steps: int = 8):
    """Returns (ms per segment, peak MiB, receptive field, parameters)."""
    net = init_model(
        name="WaveNet",
        kwargs={"config": wavenet_config(CHANNELS, num_layers_for(window_ms, rate))},
    ).cuda()
    n_params = sum(p.numel() for p in net.parameters())
    rf = net.receptive_field
    ny = NY_AT_48K * rate // 48_000
    optimizer = torch.optim.Adam(net.parameters(), 1e-3)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        x = torch.randn(batch_size, ny + rf - 1, device="cuda")
        y = torch.randn(batch_size, ny, device="cuda")
        warmup = 3
        for i in range(steps):
            if i == warmup:
                torch.cuda.synchronize()
                t0 = time.time()
            optimizer.zero_grad()
            loss = torch.mean((net(x, pad_start=False) - y) ** 2)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        per_step = (time.time() - t0) / (steps - warmup)
        peak = torch.cuda.max_memory_allocated() / 2**20
        return 1000 * per_step / batch_size, peak, rf, n_params
    except torch.OutOfMemoryError:
        return None, None, rf, n_params
    finally:
        del net, optimizer
        torch.cuda.empty_cache()


def run(batch_size: int, tf32: bool):
    set_tf32(tf32)
    print(f"\nbatch {batch_size}, TF32 {'on' if tf32 else 'off'}")
    print(f"{'':>8} " + " ".join(f"{w:>18d} ms" for w in WINDOWS))
    ms_per_segment = {}
    for rate in RATES:
        cells = []
        for window_ms in WINDOWS:
            ms, peak, rf, n_params = bench_one(window_ms, rate, batch_size)
            ms_per_segment[(window_ms, rate)] = ms
            if ms is None:
                cells.append(f"{'OOM':>21}")
            else:
                cells.append(f"{ms:9.1f} ms {peak / 1024:6.1f} GiB")
        print(f"{rate // 1000:>5d} kHz " + " ".join(cells))
    return ms_per_segment


def report_total(ms_per_segment):
    per_model_h = {
        key: ms * SEGMENTS_PER_EPOCH * EPOCHS / 1000 / 3600
        for key, ms in ms_per_segment.items()
        if ms is not None
    }
    if len(per_model_h) < len(WINDOWS) * len(RATES):
        print("\nSome models did not fit; the total below is for those that did.")
    one_rig = sum(per_model_h.values())
    control = per_model_h.get((683, 96_000), 0.0)
    total = 2 * (one_rig + control)
    print(
        f"\n{EPOCHS} epochs, {SEGMENTS_PER_EPOCH} segments per epoch, "
        f"{MODELS_IN_GRID} models (two rigs + two controls):"
    )
    for (window_ms, rate), hours in sorted(per_model_h.items()):
        print(f"  {window_ms:>3d} ms / {rate // 1000:>3d} kHz: {hours:6.1f} h per rig")
    print(f"  one rig (nine models):      {one_rig:6.1f} h")
    print(f"  whole grid, training only:  {total:6.1f} h")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tf32",
        choices=("off", "on", "both"),
        default="off",
        help="TF32 convolutions and matmuls. Default off (full FP32).",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found.")
    torch.backends.cudnn.benchmark = True
    print(f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    print(f"Large {CHANNELS}/{CHANNELS // 2}, Tanh, kernel 3, ny = {NY_AT_48K} x rate/48k")
    settings = {"off": [False], "on": [True], "both": [False, True]}[args.tf32]
    for batch_size in args.batch_sizes:
        for tf32 in settings:
            ms_per_segment = run(batch_size, tf32)
            if not tf32:
                report_total(ms_per_segment)


if __name__ == "__main__":
    main()
