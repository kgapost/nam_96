"""
Training cost per segment for each NAM approach this repo offers, so you can
estimate how long a model for your own gear will take.

    python experiments/bench_approaches.py

Multiply ms/segment by the segments per epoch (about 1,000 for the standard v3
capture at any rate, about 2,100 for the extended one), by the epochs, and add
about 20% for validation, checkpointing and data loading.
"""

import time

import torch

from bench_grid import set_tf32, wavenet_config
from nam.models.factory import init as init_model

set_tf32(False)
torch.backends.cudnn.benchmark = True
NY48 = 8192
BATCH = 16

CASES = [
    # label, channels, layers, rate
    ("standard 16/8, 85 ms", 16, 10, 48_000),
    ("large 24/12, 85 ms", 24, 10, 48_000),
    ("xl 32/16, 85 ms", 32, 10, 48_000),
    ("large 24/12, 341 ms", 24, 12, 48_000),
    ("large 24/12, 683 ms", 24, 13, 48_000),
    ("standard 16/8, 85 ms", 16, 11, 96_000),
    ("large 24/12, 85 ms", 24, 11, 96_000),   # anchor: 2.6 ms/segment when idle
    ("xl 32/16, 85 ms", 32, 11, 96_000),
    ("large 24/12, 341 ms", 24, 13, 96_000),
    ("large 24/12, 683 ms", 24, 14, 96_000),
    ("standard 16/8, 85 ms", 16, 12, 192_000),
    ("large 24/12, 85 ms", 24, 12, 192_000),
    ("large 24/12, 341 ms", 24, 14, 192_000),
    ("large 24/12, 683 ms", 24, 15, 192_000),
]

for label, ch, layers, rate in CASES:
    net = init_model(name="WaveNet", kwargs={"config": wavenet_config(ch, layers)}).cuda()
    n_params = sum(p.numel() for p in net.parameters())
    rf = net.receptive_field
    ny = NY48 * rate // 48_000
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    torch.cuda.empty_cache()
    x = torch.randn(BATCH, ny + rf - 1, device="cuda")
    y = torch.randn(BATCH, ny, device="cuda")
    for i in range(8):
        if i == 3:
            torch.cuda.synchronize(); t0 = time.time()
        opt.zero_grad()
        loss = torch.mean((net(x, pad_start=False) - y) ** 2)
        loss.backward(); opt.step()
    torch.cuda.synchronize()
    ms = 1000 * (time.time() - t0) / 5 / BATCH
    print(f"{rate//1000:>4} kHz | {label:<22} | RF {rf:>6} ({1000*rf/rate:5.1f} ms) | "
          f"{n_params/1000:6.1f} k params | {ms:6.2f} ms/segment")
    del net, opt, x, y
    torch.cuda.empty_cache()
