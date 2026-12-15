"""Single-device LoRA experiment. All examples are generated on the CPU."""

import math
import torch
from torch import nn
from torch.nn import functional as F

WIDTH, VOCAB, RANK, LENGTH = 64, 16, 4, 16
MAX_STEP = 10000
RECIPE = "relay-v1-fp32-w64-v16-r4-t16-b8-adamw"


class LoRA(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.base = nn.Linear(WIDTH, outputs, bias=False).requires_grad_(False)
        self.down = nn.Linear(WIDTH, RANK, bias=False)
        self.up = nn.Linear(RANK, outputs, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class TinyLM(nn.Module):
    """A single causal attention head and a token prediction layer."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH).requires_grad_(False)
        self.q = LoRA(WIDTH)
        self.k = nn.Linear(WIDTH, WIDTH, bias=False).requires_grad_(False)
        self.v = LoRA(WIDTH)
        self.head = LoRA(VOCAB)
        self.register_buffer(
            "mask",
            torch.ones(LENGTH, LENGTH, dtype=torch.bool).triu(1),
            persistent=False,
        )

    def forward(self, ids):
        x = self.embed(ids)
        weights = (self.q(x) @ self.k(x).transpose(-1, -2)) / math.sqrt(WIDTH)
        attention = weights.masked_fill(self.mask, -math.inf).softmax(-1)
        return self.head(x + attention @ self.v(x))


def make(device):
    # Build the frozen base and adapter on CPU first on every backend.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        model = TinyLM()
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=lr(0),
        foreach=False,
        fused=False,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    return model, optimizer


def lr(completed):
    # Independent of the number of steps requested in any single invocation.
    return 0.005 / (1 + completed / 100)


def batch(step, device):
    gen = torch.Generator().manual_seed(71000 + step)
    start = torch.randint(VOCAB, (8, 1), generator=gen)
    tokens = (start + torch.arange(LENGTH + 1)) % VOCAB
    return tokens[:, :-1].contiguous().to(device), tokens[:, 1:].contiguous().to(device)


def loss_at(model, step):
    x, y = batch(step, next(model.parameters()).device)
    return F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))


@torch.no_grad()
def probe(model):
    return float(loss_at(model, -1).item())


def train(model, optimizer, start, stop):
    if not 0 <= start < stop <= MAX_STEP:
        raise ValueError("Expected a later target step within the supported range")
    for step in range(start, stop):
        optimizer.param_groups[0]["lr"] = lr(step)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_at(model, step)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
    optimizer.param_groups[0]["lr"] = lr(stop)
