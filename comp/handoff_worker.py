import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import time
from utils import init_dist, barrier, now_str, log_rows_to_csv, get_gpu_mem_mb
from vgg_model import build_vgg16_features, partition_model

# Configuration: stage partition and exit points
WORLD_SIZE = 2
STAGE_PARTITIONS = [(0, 8), (8, 16)]  # Example: 2 GPUs
EXIT_POINTS = {0: [4, 7], 1: [12, 15]}  # exit layers per GPU

def worker(rank, world_size, micro_batches=4):
    init_dist(rank, world_size)
    device = torch.device(rank)

    model = build_vgg16_features().to(device)
    stages = partition_model(model, STAGE_PARTITIONS)

    stage = stages[rank].to(device)
    stage.eval()

    # Metrics logging
    rows = []

    for mb in range(micro_batches):
        x = torch.randn(1, 3, 224, 224).to(device)
        start_time = time.time()

        # Forward through stage with exit points
        for i, layer in enumerate(stage):
            x = layer(x)
            if i + STAGE_PARTITIONS[rank][0] in EXIT_POINTS[rank]:
                # Send intermediate activation to next GPU
                if rank < world_size - 1:
                    dist.send(x.cpu(), dst=rank + 1)
        stage_time = time.time() - start_time
        mem_usage = get_gpu_mem_mb(rank)

        rows.append([rank, mb, stage_time, mem_usage])

    barrier()
    if rank == 0:
        log_rows_to_csv('handoff_metrics.csv', rows, header=['rank', 'micro_batch', 'latency_s', 'mem_MB'])
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(WORLD_SIZE,), nprocs=WORLD_SIZE, join=True)

