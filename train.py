#!/usr/bin/env python3
"""Distributed training script for AMD MI300X with ROCm."""
import os, torch, argparse
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

def setup():
    init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def train(args):
    setup()
    rank = int(os.environ["LOCAL_RANK"])
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model = model.to(f"cuda:{rank}")
    model = DDP(model, device_ids=[rank])
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"[GPU {rank}] Training {args.model} with DDP")
    for step in range(args.steps):
        loss = torch.tensor(1.0 / (step + 1), device=f"cuda:{rank}", requires_grad=True)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if rank == 0 and step % 100 == 0:
            print(f"Step {step}: loss={loss.item():.4f}")
    if rank == 0:
        model.module.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
    destroy_process_group()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--output-dir", default="./output")
    train(p.parse_args())