"""
pipeline_handoff_demo.py

Prototype of dynamic pipeline handoff mechanism (two GPUs).
- Uses VGG16 features split via handoff modules.
- Rank 0 acts as executor + upstream GPU (sender + executor).
- Rank 1 acts as downstream GPU (receiver).
- Uses torch.distributed (NCCL) send/recv for activations and a small tensor "header"
  for versioning and metadata.

Run with:
  torchrun --nproc_per_node=2 pipeline_handoff_demo.py
"""

import os
import time
import argparse
from typing import List, Tuple, Dict
import torch
import torch.nn as nn
import torch.multiprocessing as mp
import torch.distributed as dist
import torchvision.models as models
import random

# ---- Configuration ----
MICROBATCHES = 8
BATCH_SIZE = 4
SEQ_LEN = 1  # not used for VGG, placeholder
NUM_RECONFIG = 1  # how many reconfig events to perform
CANDIDATE_HANDOFFS = [4, 8, 12, 16, 20]  # indices into VGG features layers (coarse)
INITIAL_HANDOFF_INDEX = 2  # index into the CANDIDATE_HANDOFFS list
DEVICE_TEMPLATE = "cuda:{}"
WORLD_SIZE = 2

# Header format (all small tensors)
# [version, handoff_id, microbatch_id, shape0, shape1, shape2, shape3]
HEADER_LEN = 7


def make_vgg_features():
    # Use torchvision VGG16 features (convenient)
    vgg = models.vgg16(pretrained=False)
    # We'll use vgg.features (Sequential)
    features = vgg.features  # many conv/relu/pool ops
    classifier = vgg.classifier
    return features, classifier


class HandoffModule(nn.Module):
    """A lightweight handoff module inserted at candidate positions."""
    def __init__(self, handoff_id: int):
        super().__init__()
        self.handoff_id = handoff_id
        # Active flag is controlled by config broadcasted by executor.
        # We'll keep it as a buffer to allow device-side read if needed.
        self.register_buffer("active_flag", torch.zeros(1, dtype=torch.uint8))
        # No-op adapter in prototype. Add small linear if necessary.

    def set_active(self, v: bool):
        self.active_flag.fill_(1 if v else 0)

    def forward(self, x):
        # If not active, pass through with minimal overhead.
        if int(self.active_flag.item()) == 0:
            return x
        # If active, mark the activation to be sent by the sender logic outside.
        # The capture/send will be handled by the training loop code in this prototype.
        return x


def build_partitioned_vgg(handoff_points: List[int]) -> Tuple[nn.Module, Dict[int, nn.Module]]:
    """
    Build a simple container that runs VGG features sequentially,
    and contains handoff modules at candidate positions.
    Returns (features_with_handoffs, dict_of_handoff_modules)
    """
    features, classifier = make_vgg_features()
    layers = []
    handoff_map = {}
    for i, layer in enumerate(features):
        layers.append(layer)
        # If this index is a candidate handoff, insert a HandoffModule
        if i in handoff_points:
            hid = i
            hm = HandoffModule(handoff_id=hid)
            layers.append(hm)
            handoff_map[hid] = hm
    seq = nn.Sequential(*layers)
    return seq, handoff_map


# --------------------------
# Helper distributed utilities
# --------------------------
def init_process_group(rank, world_size):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


def broadcast_config(version: int, active_handoff_id: int, rank: int):
    """
    Pack config into a small tensor and broadcast from rank 0 to all ranks.
    Format: [version, active_handoff_id]
    """
    t = torch.tensor([version, active_handoff_id], dtype=torch.long, device=f"cuda:{rank}")
    dist.broadcast(t, src=0)
    return t.cpu().tolist()


def recv_config(rank: int):
    t = torch.zeros(2, dtype=torch.long, device=f"cuda:{rank}")
    dist.broadcast(t, src=0)
    return t.cpu().tolist()


def send_activation(tensor: torch.Tensor, header: torch.Tensor, dst: int, tag: int, device: torch.device):
    """
    Send header (small) then tensor via dist.isend (blocking isend->wait).
    Using blocking send/recv simplifies this prototype.
    """
    # Send header first (on GPU)
    dist.send(header, dst=dst, tag=tag)
    # Now send tensor. For big tensors, ensure contiguous
    dist.send(tensor, dst=dst, tag=tag + 1000)


def recv_activation(shape: Tuple[int], dtype: torch.dtype, src: int, tag: int, device: torch.device):
    # receive header then tensor
    header = torch.zeros(HEADER_LEN, dtype=torch.long, device=device)
    dist.recv(header, src=src, tag=tag)
    # allocate tensor
    rec = torch.empty(shape, dtype=dtype, device=device)
    dist.recv(rec, src=src, tag=tag + 1000)
    return header, rec


# --------------------------
# Worker logic (per rank)
# --------------------------
def worker(rank: int, world_size: int):
    print(f"[rank {rank}] starting on GPU {rank}")
    init_process_group(rank, world_size)
    torch.cuda.set_device(rank)
    device = torch.device(DEVICE_TEMPLATE.format(rank))

    # Build model with candidate handoff points (absolute layer indices)
    features, handoff_map = build_partitioned_vgg(CANDIDATE_HANDOFFS)
    features = features.to(device)

    # We'll keep a simple mapping: rank0 runs layers up to active_handoff layer inclusive,
    # and rank1 runs the remainder.
    # The Executor (rank0) will broadcast (version, active_handoff_id) periodically.

    # local "config version"
    local_version = 0
    active_handoff_id = CANDIDATE_HANDOFFS[INITIAL_HANDOFF_INDEX]

    # Make a small random input generator
    def make_input(batch_size=BATCH_SIZE):
        return torch.randn(batch_size, 3, 224, 224, device=device)

    # A minimal sender/receiver uses dist.send/dist.recv with headers
    # Loop over microbatches
    NUM_MICROBATCHES = MICROBATCHES

    # We'll simulate a small number of reconfig events triggered by rank 0
    reconfigs_done = 0
    max_reconfigs = NUM_RECONFIG

    # Train-time-like loop (inference pipeline)
    for mb in range(NUM_MICROBATCHES):
        # Executor (rank 0) may broadcast new config occasionally
        # --- CONFIG BROADCAST (every iteration, symmetric) ---
        if rank == 0:
            # Decide whether to change config
            if mb == 0:
                local_version = 1
                active_handoff_id = CANDIDATE_HANDOFFS[INITIAL_HANDOFF_INDEX]
                print(f"[rank 0] broadcast initial config v={local_version}, handoff={active_handoff_id}")
            elif mb == NUM_MICROBATCHES // 2 and reconfigs_done < max_reconfigs:
                reconfigs_done += 1
                local_version += 1
                choices = list(CANDIDATE_HANDOFFS)
                choices.remove(active_handoff_id)
                active_handoff_id = random.choice(choices)
                print(f"[rank 0] broadcast RECONFIG v={local_version}, handoff={active_handoff_id}")
            # Always broadcast the current (version, handoff)
            t = torch.tensor([local_version, active_handoff_id], dtype=torch.long, device=device)
            dist.broadcast(t, src=0)
        else:
            t = torch.zeros(2, dtype=torch.long, device=device)
            dist.broadcast(t, src=0)
            local_version = int(t[0].item())
            active_handoff_id = int(t[1].item())
            if mb == 0:
                print(f"[rank {rank}] received config v={local_version}, handoff={active_handoff_id}")


        # Activate/deactivate handoff modules according to active_handoff_id
        for hid, hm in handoff_map.items():
            hm.to(device)
            hm.set_active(hid == active_handoff_id)

        # Now simulate upstream vs downstream behavior
        if rank == 0:
            # Upstream: run features until (and including) handoff module, then send activation
            x = make_input()
            # iterate sequentially and locate the handoff module in the module list
            sent = False
            layer_idx = 0
            for m in features:
                x = m(x)
                # If m is a handoff module and active, send x
                if isinstance(m, HandoffModule) and int(m.active_flag.item()) == 1:
                    # prepare header
                    # header: [version, handoff_id, microbatch_id, shape0, shape1, shape2, shape3]
                    shape = x.shape
                    header = torch.zeros(HEADER_LEN, dtype=torch.long, device=device)
                    header[0] = local_version
                    header[1] = m.handoff_id
                    header[2] = mb
                    header[3] = shape[0]
                    header[4] = shape[1]
                    header[5] = shape[2]
                    header[6] = shape[3]
                    # Do a blocking send in this prototype
                    send_activation(x.contiguous(), header, dst=1, tag=mb, device=device)
                    sent = True
                    # Upstream may stop when it hits the handoff: simulate partition semantics
                    break
                layer_idx += 1
            if not sent:
                # no active handoff found in upstream (shouldn't happen if config validated) -> send empty header
                header = torch.tensor([-1] * HEADER_LEN, dtype=torch.long, device=device)
                dummy = torch.zeros(1, device=device)
                send_activation(dummy, header, dst=1, tag=mb, device=device)
            # Upstream may still compute more layers in some policies; we simulate minimal upstream compute
            print(f"[rank 0] mb={mb} sent activation (version={local_version}, handoff={active_handoff_id})")

        else:
            # Downstream: receive header + activation, then continue compute
            # We need to know shape to allocate receive buffer; but header comes first
            header = torch.zeros(HEADER_LEN, dtype=torch.long, device=device)
            dist.recv(header, src=0, tag=mb)
            # If header[0] == -1 treat as empty
            if int(header[0].item()) == -1:
                print(f"[rank 1] mb={mb} got empty activation")
                continue
            # allocate tensor of indicated shape
            shape = (int(header[3].item()), int(header[4].item()), int(header[5].item()), int(header[6].item()))
            rec = torch.empty(shape, dtype=torch.float32, device=device)  # VGG defaults to float32
            dist.recv(rec, src=0, tag=mb + 1000)
            act_version = int(header[0].item())
            act_handoff = int(header[1].item())
            mb_id = int(header[2].item())
            # Based on the activation's version, lookup where to start (in this prototype: find the handoff module and resume)
            # We will scan features and skip up to that handoff module, then continue from next module
            seen_handoff = False
            out = rec
            # find index of handoff module in the sequence to know where to continue
            modules = list(features)
            for m in modules:
                if isinstance(m, HandoffModule) and m.handoff_id == act_handoff:
                    seen_handoff = True
                    continue  # skip the handoff module itself; we've got the activation
                if not seen_handoff:
                    continue
                out = m(out)
            # After finishing downstream compute, we could produce final logits (skipped classifier here)
            # For prototype we measure that we've completed compute
            print(f"[rank 1] mb={mb_id} received act(version={act_version}, handoff={act_handoff}) and finished compute")

    # Cleanup
    dist.barrier()
    dist.destroy_process_group()
    print(f"[rank {rank}] done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--world_size", type=int, default=WORLD_SIZE)
    args = parser.parse_args()
    # Use torchrun to spawn two processes; when executed directly, each process will get rank auto by torchrun.
    # Here worker() will be called by the torch.distributed launcher per process. We detect rank via environment variables.
    # Extract rank, world_size from env (set by torchrun)
    rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    world_size = int(os.environ.get("WORLD_SIZE", args.world_size))
    # Run worker
    worker(rank, world_size)

