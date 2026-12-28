"""A fixed-window causal training run. Use one torchrun worker per GPU."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import socket
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from budget import designs
from seats import Block

class Decoder(nn.Module):
    def __init__(self, design, recompute):
        super().__init__()
        if design == "tiny":
            layers, d, heads, groups, f, vocab = 2, 32, 4, 2, 64, 512
        else:
            layers, d, groups, f, _, _ = designs[ord(design)-65]
            heads, vocab = d//128, 65536
        self.recompute = recompute
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, groups, f)
                                    for _ in range(layers))
        self.norm = nn.RMSNorm(d)
        for w in self.parameters():
            if w.ndim == 2:
                nn.init.normal_(w, std=.02)
        for block in self.blocks:
            for w in (block.out.weight, block.down.weight):
                nn.init.normal_(w, std=.02/math.sqrt(2*layers))

    def forward(self, x):
        h = self.embed(x)
        for block in self.blocks:
            if self.recompute and self.training:
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        return F.linear(self.norm(h), self.embed.weight)

def batches(row, sizes, rank, accum):
    # Same global sequence of row IDs for every partition of this batch.
    for j in range(accum):
        start = row + j*sum(sizes) + sum(sizes[:rank])
        yield start, start + sizes[rank]

def window(data, lo, hi, length, vocab, device):
    if data is None:
        # Deterministic timing input, independent of rank or world size.
        ids = torch.arange(lo*length, hi*length+1, device=device)
        ids = (ids*37 + ids//7) % vocab
    else:
        a = data[lo*length:hi*length+1]
        if a.min() < 0 or a.max() >= vocab:
            raise ValueError("token outside the vocabulary")
        ids = torch.from_numpy(a.astype(np.int64)).to(device)
    return (ids[:-1].view(-1, length), ids[1:].view(-1, length))

def backward(net, x, y, scale, bf16, last):
    ctx = net.no_sync() if isinstance(net, DDP) and not last else nullcontext()
    with ctx:
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = net(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(),
                                   reduction="sum")
        (loss*scale).backward()
    return loss.detach()

def distribute(net, device, shard, hybrid):
    if shard or hybrid:
        from torch.distributed.fsdp import fully_shard
        mesh = None
        if hybrid:
            from torch.distributed.device_mesh import init_device_mesh
            local = int(os.environ["LOCAL_WORLD_SIZE"])
            world = dist.get_world_size()
            if local < 2 or world % local or world <= local:
                raise ValueError("hybrid needs at least two multi-GPU nodes")
            mesh = init_device_mesh("cuda", (world//local, local),
                                    mesh_dim_names=("replica", "shard"))
        for layer in net.blocks:
            fully_shard(layer, mesh=mesh)
        fully_shard(net, mesh=mesh)
        return net, mesh
    if dist.is_initialized():
        ids = [device.index] if device.type == "cuda" else None
        return DDP(net, device_ids=ids, broadcast_buffers=False,
                   gradient_as_bucket_view=True), None
    return net, None

def barrier():
    if dist.is_initialized():
        dist.barrier()

def save(path, net, opt, signature, step, rank, mesh):
    target = path / f"step-{step:08d}"
    if rank == 0:
        target.mkdir(parents=True, exist_ok=False)
    barrier()
    model, optimizer = get_state_dict(net, opt)
    if mesh is None or mesh.get_local_rank("replica") == 0:
        group = None if mesh is None else mesh["shard"].get_group()
        dcp.save({"model": model, "optimizer": optimizer},
                 checkpoint_id=target/"state", process_group=group)
    barrier()
    if rank == 0:
        meta = dict(step=step, signature=signature)
        pending = target/"pending.json"
        pending.write_text(json.dumps(meta), encoding="utf-8")
        pending.replace(target/"complete.json")
    barrier()

def restore(path, net, opt, signature, mesh):
    meta = json.loads((path/"complete.json").read_text(encoding="utf-8"))
    if meta["signature"] != signature:
        raise ValueError("run parameters or corpus revision changed")
    model, optimizer = get_state_dict(net, opt)
    group = None if mesh is None else mesh["shard"].get_group()
    dcp.load({"model": model, "optimizer": optimizer},
             checkpoint_id=path/"state", process_group=group)
    set_state_dict(net, opt, model_state_dict=model, optim_state_dict=optimizer)
    return meta["step"]

@torch.no_grad()
def evaluate(net, data, length, vocab, device, bf16, rank, world):
    net.eval()
    n = (len(data)-1)//length
    total = torch.zeros((), device=device, dtype=torch.float64)
    # Every process makes the same number of forward calls, even under FSDP.
    for start in range(0, n, world):
        row = min(start+rank, n-1)
        x, y = window(data, row, row+1, length, vocab, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            scores = net(x)
            if start+rank < n:
                total += F.cross_entropy(scores.flatten(0, 1), y.flatten(),
                                         reduction="sum")
    if world > 1:
        dist.all_reduce(total)
    net.train()
    return total.item()/(n*length)

def run(a):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    gpu = a.device == "gpu"
    device = torch.device("cuda", local) if gpu else torch.device("cpu")
    if gpu:
        torch.cuda.set_device(device)
        if a.bf16 and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("native BF16 support required")
    else:
        torch.set_num_threads(1)
    if world > 1:
        dist.init_process_group("nccl" if gpu else "gloo")
    if (a.shard or a.hybrid) and (world < 2 or not gpu):
        raise ValueError("sharding needs multiple GPU workers")
    sizes = list(map(int, a.micro.split(",")))
    if len(sizes) == 1:
        sizes *= world
    if len(sizes) != world or min(*sizes, a.accum, a.length, a.steps,
                                 a.log_every, a.save_every) < 1:
        raise ValueError("check per-rank microbatches and positive counts")
    rows = sum(sizes)*a.accum
    tokens = rows*a.length
    if not 0 <= a.warmup < a.steps or a.lr <= 0:
        raise ValueError("use 0 <= warmup < steps and a positive lr")
    data = None
    if a.data:
        data = np.load(a.data, mmap_mode="r", allow_pickle=False)
        if (data.ndim != 1 or data.dtype.kind not in 'iu'
                or len(data) < tokens*a.steps+1 or not a.revision):
            raise ValueError("need a long enough integer vector and --revision")
    valid = None
    if a.valid:
        if not a.data or a.valid.samefile(a.data):
            raise ValueError("use a separate validation stream")
        valid = np.load(a.valid, mmap_mode="r", allow_pickle=False)
        if valid.ndim != 1 or valid.dtype.kind not in 'iu' or len(valid) <= a.length:
            raise ValueError("need at least one complete validation window")
    sig = dict(design=a.design, length=a.length, rows=rows, lr=a.lr,
               steps=a.steps, warmup=a.warmup, bf16=a.bf16,
               data=a.revision if a.data else None, format=1)
    if world > 1:
        plans = [None]*world
        plan = (sig, sizes, a.shard, a.hybrid, a.checkpoint, a.resume, a.save_every,
                a.stop_at, a.log_every, a.recompute, len(valid) if a.valid else 0,
                os.environ.get("LOCAL_WORLD_SIZE"),
                torch.version.hip, torch.version.cuda)
        dist.all_gather_object(plans, plan)
        if any(p != plan for p in plans):
            raise ValueError("ranks disagree on the run configuration")
    torch.manual_seed(413)
    net = Decoder(a.design, a.recompute).to(device)
    vocab = net.embed.num_embeddings
    count = sum(p.numel() for p in net.parameters())
    net, mesh = distribute(net, device, a.shard, a.hybrid)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(.9,.95),
                            weight_decay=.1, foreach=False)
    start = restore(a.resume, net, opt, sig, mesh) if a.resume else 0
    stop = a.steps if a.stop_at is None else a.stop_at
    if not start < stop <= a.steps:
        raise ValueError("expected resume step < stop-at <= steps")
    print(dict(host=socket.gethostname(), rank=rank, local_rank=local,
               chip=torch.cuda.get_device_name(device) if gpu else "cpu",
               torch=str(torch.__version__), cuda=torch.version.cuda,
               hip=torch.version.hip, weights=count, micro=sizes[rank],
               tokens_per_step=tokens, start=start, data=sig["data"]), flush=True)
    # Check the default group before entering the timed loop.
    if world > 1:
        test = torch.tensor(rank+1, device=device, dtype=torch.long)
        dist.all_reduce(test)
        assert test.item() == world*(world+1)//2
    barrier()
    total = torch.zeros((), device=device, dtype=torch.float64)
    previous = start
    for step in range(start, stop):
        if step == previous:
            if gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        rate = a.lr*min(1., (step+1)/max(1, a.warmup))
        for group in opt.param_groups:
            group["lr"] = rate
        spans = batches(step*rows, sizes, rank, a.accum)
        for j, (lo, hi) in enumerate(spans):
            x, y = window(data, lo, hi, a.length, vocab, device)
            total += backward(net, x, y, world/tokens, a.bf16,
                              j == a.accum-1)
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        end = step+1
        due = a.checkpoint and (end % a.save_every == 0 or end == stop)
        if end % a.log_every == 0 or end == stop or due:
            if gpu:
                torch.cuda.synchronize()
            elapsed = time.perf_counter()-tick
            peak = torch.cuda.max_memory_allocated() if gpu else 0
            reserved = torch.cuda.max_memory_reserved() if gpu else 0
            if world > 1:
                dist.all_reduce(total)
                times = torch.tensor(elapsed, device=device, dtype=torch.float64)
                dist.all_reduce(times, op=dist.ReduceOp.MAX)
                duration = times.item()
            else:
                duration = elapsed
            n = (end-previous)*tokens
            print(json.dumps(dict(rank=rank, step=end, lr=rate,
                  window_s=elapsed, global_targets_s=n/duration,
                  loss=total.item()/n, peak_allocated=peak,
                  peak_reserved=reserved)), flush=True)
            previous = end
            total.zero_()
        if due:
            save(a.checkpoint, net, opt, sig, end, rank, mesh)
        if valid is not None and (due or end == stop):
            score = evaluate(net, valid, a.length, vocab, device, a.bf16,
                             rank, world)
            if rank == 0:
                print(json.dumps(dict(step=end, validation_nll=score)), flush=True)
    return net, opt

def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu","gpu"], default="cpu")
    p.add_argument("--design", choices=["tiny", *"ABCDE"], default="tiny")
    p.add_argument("--micro", default="2", help="one size or one per global rank")
    for key, default in (("steps", 4), ("accum", 2), ("length", 32),
                         ("log-every", 2), ("save-every", 100), ("warmup", 1)):
        p.add_argument("--"+key, type=int, default=default)
    placement = p.add_mutually_exclusive_group()
    placement.add_argument("--shard", action="store_true")
    placement.add_argument("--hybrid", action="store_true")
    for key in ("bf16", "recompute"):
        p.add_argument("--"+key, action="store_true")
    for key in ("data", "valid", "resume", "checkpoint"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--revision")
    p.add_argument("--stop-at", type=int)
    p.add_argument("--lr", type=float, default=.0003)
    return p.parse_args(argv)

if __name__ == "__main__":
    try:
        run(arguments())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
