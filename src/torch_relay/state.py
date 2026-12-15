"""A fixed, versioned checkpoint for the synthetic experiment only."""

import os
from pathlib import Path
import tempfile

import torch
from safetensors.torch import load_file, save_file
from .lab import MAX_STEP, RECIPE, lr, make


def tensors(model, optimizer, completed):
    state = {
        "model." + k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
    }
    state["completed"] = torch.tensor(completed, dtype=torch.int64)
    state["recipe"] = torch.tensor(list(RECIPE.encode()), dtype=torch.uint8)
    for name, p in model.named_parameters():
        if p.requires_grad:
            for key in ("step", "exp_avg", "exp_avg_sq"):
                state[f"adam.{name}.{key}"] = (
                    optimizer.state[p][key].detach().cpu().contiguous()
                )
    return state


def save(path, model, optimizer, completed):
    path = Path(path)
    state = tensors(model, optimizer, completed)
    if any(not torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Refusing non-finite state")
    # Publish a complete file without clobbering a previous checkpoint.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "state"
        save_file(state, tmp)
        os.link(tmp, path)


def restore(path, device):
    state = load_file(path, device="cpu")

    def take(key, shape, dtype):
        value = state.pop(key, None)
        if value is None or value.shape != shape or value.dtype != dtype:
            raise ValueError(f"Bad or missing tensor for {key}")
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite checkpoint")
        return value

    if bytes(take("recipe", (len(RECIPE),), torch.uint8).tolist()) != RECIPE.encode():
        raise ValueError("Recipe mismatch")
    step = int(take("completed", (), torch.int64))
    if not 1 <= step <= MAX_STEP:
        raise ValueError("Invalid completed step")
    model, optimizer = make(device)
    model.load_state_dict(
        {k: take("model." + k, v.shape, v.dtype) for k, v in model.state_dict().items()}
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        prefix = f"adam.{name}."
        counter = take(prefix + "step", (), torch.float32)
        if counter.item() != step:
            raise ValueError("Optimizer step mismatch")
        # Non-capturable, unfused AdamW uses a CPU scalar counter.
        moments = {
            k: take(prefix + k, p.shape, p.dtype).to(device)
            for k in ("exp_avg", "exp_avg_sq")
        }
        if (moments["exp_avg_sq"] < 0).any().item():
            raise ValueError("Negative second moment")
        optimizer.state[p] = dict(step=counter, **moments)
    if state:
        raise ValueError("Unexpected checkpoint tensors")
    optimizer.param_groups[0]["lr"] = lr(step)
    return model, optimizer, step
