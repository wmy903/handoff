import os
import time
import torch
import torch.distributed as dist
import csv
from datetime import datetime
import pynvml

def init_dist(rank, world_size):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group('nccl', rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def barrier():
    if dist.is_initialized():
        dist.barrier()

def now_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def log_rows_to_csv(file_path, rows, header=None):
    file_exists = os.path.isfile(file_path)
    with open(file_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists and header:
            writer.writerow(header)
        writer.writerows(rows)

def get_gpu_mem_mb(dev):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(dev)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    return info.used / 1024 / 1024

