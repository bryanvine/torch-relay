# torch-relay

A small experiment in moving a LoRA training run between NVIDIA CUDA, Intel XPU and CPU at an optimizer step boundary. It runs offline after installation. All weights start from scratch and the examples are generated. No dataset, model download, account or network service is needed to run it.

## What worked

A GeForce RTX 4080 SUPER trained the first 20 steps. An Intel Arc Pro B70 took over for 100 more, including a process restart at step 70. A separate run moved back to CUDA for the last 50 steps. The table compares all endpoints at step 120 on the same CPU, using one fixed probe batch of 128 token positions.

| Path | Reference | Largest absolute weight difference | Largest absolute logit difference | Matching top tokens |
| --- | --- | ---: | ---: | ---: |
| CUDA → XPU → XPU | CUDA → XPU, no XPU restart | 0 | 0 | 128/128 |
| CUDA → XPU → XPU | CUDA only | 2.09e-7 | 9.54e-6 | 128/128 |
| CUDA → XPU → CUDA | CUDA only | 2.05e-7 | 4.77e-6 | 128/128 |
| CUDA → XPU → XPU | CUDA → CPU | 1.94e-7 | 9.54e-6 | 128/128 |

The XPU restart also reproduced every AdamW moment and step counter exactly in this trial. The synthetic task is deliberately easy. These results test state transfer and say little about generalization, production throughput or large models. Other hardware and software versions can give different results.

Tested with PyTorch 2.8.0+cu128 on CUDA and 2.11.0+xpu on XPU. Each process used one device and FP32. The CPU reference used PyTorch 2.11.0.

## Try it

Use a fresh Python 3.10+ environment on each host and install the [PyTorch build for that device](https://pytorch.org/get-started/locally/). For Intel see [PyTorch XPU setup](https://docs.pytorch.org/docs/main/notes/get_start_xpu.html). From a clone of the same revision on each host, run the following.

```sh
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
```

Start on CUDA in a fresh directory. The second command creates an independent baseline.

```sh
torch-relay run --device cuda --until 20 --out start.safetensors
torch-relay run --device cuda --until 120 --out baseline.safetensors
```

Copy only your synthetic start.safetensors to the XPU machine. Verify the file checksum after moving it. Each command launches a fresh process.

```sh
torch-relay run --device xpu --resume start.safetensors --until 70 --out mid.safetensors
torch-relay run --device xpu --resume mid.safetensors --until 120 --out split.safetensors
torch-relay run --device xpu --resume start.safetensors --until 120 --out direct.safetensors
torch-relay compare split.safetensors direct.safetensors
```

Bring mid.safetensors and split.safetensors back to the CUDA machine.

```sh
torch-relay run --device cuda --resume mid.safetensors --until 120 --out returned.safetensors
torch-relay compare baseline.safetensors split.safetensors
torch-relay compare baseline.safetensors returned.safetensors
```

A CPU-only smoke test works by replacing both device names with cpu. The target step is absolute. Pick new filenames for a rerun. The CLI refuses to overwrite a checkpoint or silently fall back to CPU. The compare command reports measurements without enforcing a numerical tolerance. Its inputs must have the same step and identical frozen parameters.

## How it works

- A single causal attention head learns a cyclic sequence over 16 tokens. The base is frozen. Rank-4 LoRA layers train the query, value and output projections.
- Each synthetic batch is a function of its step index. There is no dropout. The CPU generates the examples, so the experiment needs no accelerator random state transfer.
- A single SafeTensors file holds the model including its frozen base, named AdamW moments, step counters, recipe version and batch position. The learning rate is derived from the completed step. Optimizer counters stay on CPU, while moments follow each parameter. AdamW uses neither fused nor foreach updates.
- Restore checks required keys, shapes, dtypes, finite values, optimizer counters and second moments. Checkpoints are published using a hard link on the destination filesystem. Use a local filesystem that supports hard links and load only files you trust.

## Scope

This proof of concept accepts only its own fixed checkpoint format. Importing Transformers or PEFT checkpoints, BF16, dropout, shuffled datasets, gradient accumulation, distributed runs, frozen-base fingerprinting and device-specific fused optimizers remain untested. The recorded times include synchronization and a probe. Use a separate benchmark for performance comparisons.

## License

Apache-2.0. See [LICENSE](LICENSE).
