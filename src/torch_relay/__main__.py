import argparse
import json
import time

import torch
from safetensors.torch import load_file
from .lab import make, probe, train, batch
from .state import restore, save


@torch.no_grad()
def compare(left, right):
    a, _, i = restore(left, "cpu")
    b, _, j = restore(right, "cpu")
    if i != j:
        raise ValueError("Endpoints must have the same step")
    for k, v in a.named_parameters():
        if not v.requires_grad and not torch.equal(v, b.get_parameter(k)):
            raise ValueError("Frozen weights differ")
    lstate, rstate = load_file(left), load_file(right)

    def max_gap(prefix):
        return max(
            (v - rstate[k]).abs().max().item()
            for k, v in lstate.items()
            if k.startswith(prefix)
        )

    x = batch(-1, "cpu")[0]
    u, v = a(x), b(x)
    return dict(
        step=i,
        max_weight_gap=max_gap("model."),
        max_optimizer_gap=max_gap("adam."),
        loss_gap=abs(probe(a) - probe(b)),
        max_logit_gap=(u - v).abs().max().item(),
        prediction_agreement=(u.argmax(-1) == v.argmax(-1)).float().mean().item(),
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--device", choices=("cpu", "cuda", "xpu"), required=True)
    run.add_argument("--resume")
    run.add_argument("--out", required=True)
    run.add_argument("--until", type=int, required=True, help="Absolute optimizer step")
    check = commands.add_parser("compare")
    check.add_argument("left")
    check.add_argument("right")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "compare":
        result = compare(args.left, args.right)
    else:
        if args.device != "cpu" and not getattr(torch, args.device).is_available():
            parser.error("Requested accelerator unavailable")
        if args.resume:
            model, optimizer, start = restore(args.resume, args.device)
        else:
            model, optimizer = make(args.device)
            start = 0
        before = probe(model)
        begin = time.monotonic()
        train(model, optimizer, start, args.until)
        after = probe(model)
        elapsed = time.monotonic() - begin
        save(args.out, model, optimizer, args.until)
        result = dict(
            device=next(model.parameters()).device.type,
            start=start,
            step=args.until,
            probe_before=before,
            probe_after=after,
            seconds=round(elapsed, 4),
        )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
