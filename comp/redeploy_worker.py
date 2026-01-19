import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import time
from utils import init_dist, barrier, now_str, log_rows_to_csv, get_gpu_mem_mb
from vgg_model import build_vgg16_features, partition_model

WORLD_SIZE = 2
STAGE_PARTITIONS_LIST = [  # simulate redeploying with different partitions
    [(0, 8), (8, 16)],
    [(0, 10), (10, 16)]
]

def worker(rank, world_size, micro_batches=4):
    init_dist(rank, world_size)
    device = torch.device(rank)

    model = build_vgg16_features().to(device)
    rows = []

    for stage_idx, stage_partitions in enumerate(STAGE_PARTITIONS_LIST):
        stage = partition_model(model, stage_partitions)[rank].to(device)
        stage.eval()

        # Simulate redeployment delay
        time.sleep(0.2)

        for mb in range(micro_batches):
            x = torch.randn(1, 3, 224, 224).to(device)
            start_time = time.time()
            x = stage(x)
            stage_time = time.time() - start_time
            mem_usage = get_gpu_mem_mb(rank)
            rows.append([rank, stage_idx, mb, stage_time, mem_usage])

    barrier()
    if rank == 0:
        log_rows_to_csv('redeploy_metrics.csv', rows, header=['rank', 'stage_version', 'micro_batch', 'latency_s', 'mem_MB'])
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(WORLD_SIZE,), nprocs=WORLD_SIZE, join=True)

