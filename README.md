# ROCm PyTorch Distributed Training

Distributed training framework optimized for **AMD Instinct MI300X** GPUs using ROCm, DeepSpeed, and PyTorch FSDP.

## Features

- Multi-GPU distributed training with PyTorch DDP/FSDP
- DeepSpeed ZeRO Stage 1/2/3 support
- ROCm 6.x optimized kernels
- Mixed precision training (FP16/BF16)
- Gradient checkpointing for memory efficiency
- Wandb integration for experiment tracking

## Hardware Requirements

- AMD Instinct MI300X (192GB VRAM recommended)
- ROCm 6.0+
- 128GB+ System RAM

## Quick Start

```bash
pip install -r requirements.txt
torchrun --nproc_per_node=4 train.py --config configs/llama-7b-fsdp.yaml
```

## Results

| Model | GPUs | Batch | Throughput | VRAM/GPU |
|-------|------|-------|------------|----------|
| Llama-2-7B | 4x MI300X | 8 | 142 samples/s | 48GB |
| Llama-2-13B | 4x MI300X | 4 | 78 samples/s | 62GB |

## License

MIT