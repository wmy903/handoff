"""
pipeline_comparison_demo.py

Comparative analysis between dynamic handoff vs static re-deployment for pipeline parallelism.
Measures: reaction time, memory footprint, overhead, and end-to-end latency.

Run with:
  torchrun --nproc_per_node=2 pipeline_comparison_demo.py --mode [dynamic|static|compare]
"""

import os
import time
import argparse
import json
from typing import List, Tuple, Dict, Optional
import torch
import torch.nn as nn
import torch.distributed as dist
import torchvision.models as models
from dataclasses import dataclass
import pandas as pd
from contextlib import contextmanager

@dataclass
class Metrics:
    """Metrics collection for pipeline performance"""
    reconfig_time: float = 0.0
    memory_footprint: float = 0.0  # in MB
    throughput_drop: float = 0.0   # percentage
    e2e_latency: List[float] = None
    total_throughput: float = 0.0
    
    def __post_init__(self):
        if self.e2e_latency is None:
            self.e2e_latency = []

class BasePipeline:
    """Base class for both pipeline strategies"""
    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{rank}")
        self.metrics = Metrics()
        
    def init_distributed(self):
        """Initialize distributed process group"""
        if not dist.is_initialized():
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29500")
            dist.init_process_group(backend="nccl", rank=self.rank, world_size=self.world_size)
        torch.cuda.set_device(self.rank)
        
    def make_model(self):
        """Create VGG model"""
        vgg = models.vgg16(pretrained=False)
        return vgg.features, vgg.classifier
        
    def measure_memory(self):
        """Measure current GPU memory usage in MB"""
        if self.rank == 0:
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() / 1024 / 1024
        return 0.0
        
    def make_input(self, batch_size=4):
        """Generate random input"""
        return torch.randn(batch_size, 3, 224, 224, device=self.device)

class HandoffModule(nn.Module):
    """Dynamic handoff module for early exit points"""
    def __init__(self, handoff_id: int):
        super().__init__()
        self.handoff_id = handoff_id
        self.register_buffer("active_flag", torch.zeros(1, dtype=torch.uint8))
        
    def set_active(self, v: bool):
        self.active_flag.fill_(1 if v else 0)
        
    def forward(self, x):
        if int(self.active_flag.item()) == 0:
            return x
        return x

class DynamicHandoffPipeline(BasePipeline):
    """Your dynamic handoff strategy"""
    def __init__(self, rank: int, world_size: int, candidate_handoffs: List[int] = None):
        super().__init__(rank, world_size)
        self.candidate_handoffs = candidate_handoffs or [4, 8, 12, 16, 20]
        self.current_handoff = self.candidate_handoffs[2]  # Start at middle point
        self.features = None
        self.handoff_map = {}
        
    def build_model(self):
        """Build model with handoff modules at candidate positions"""
        features, classifier = self.make_model()
        layers = []
        self.handoff_map = {}
        
        for i, layer in enumerate(features):
            layers.append(layer)
            if i in self.candidate_handoffs:
                hm = HandoffModule(handoff_id=i)
                layers.append(hm)
                self.handoff_map[i] = hm
                
        self.features = nn.Sequential(*layers).to(self.device)
        return self.features
        
    def broadcast_config(self, version: int, handoff_id: int):
        """Broadcast new configuration to all ranks"""
        config_tensor = torch.tensor([version, handoff_id], dtype=torch.long, device=self.device)
        dist.broadcast(config_tensor, src=0)
        return config_tensor.cpu().tolist()
        
    def recv_config(self):
        """Receive configuration from rank 0"""
        config_tensor = torch.zeros(2, dtype=torch.long, device=self.device)
        dist.broadcast(config_tensor, src=0)
        return config_tensor.cpu().tolist()
        
    def switch_handoff(self, new_handoff: int):
        """Switch to new handoff point - the core of dynamic adjustment"""
        start_time = time.time()
        
        # Broadcast new configuration
        if self.rank == 0:
            self.broadcast_config(1, new_handoff)
        else:
            self.recv_config()
            
        # Update local handoff modules
        for hid, hm in self.handoff_map.items():
            hm.set_active(hid == new_handoff)
            
        self.current_handoff = new_handoff
        reconfig_time = time.time() - start_time
        
        if self.rank == 0:
            self.metrics.reconfig_time = reconfig_time
            self.metrics.memory_footprint = self.measure_memory()
            
    def run_inference(self, num_microbatches: int = 8):
        """Run inference with dynamic handoff capability"""
        self.metrics.e2e_latency = []
        
        for mb in range(num_microbatches):
            start_time = time.time()
            
            # Simulate dynamic reconfiguration at midpoint
            if mb == num_microbatches // 2 and self.rank == 0:
                # Switch to a different handoff point
                new_handoff = self.candidate_handoffs[0]  # Switch to first handoff
                self.switch_handoff(new_handoff)
                
            if self.rank == 0:
                # Upstream computation
                x = self.make_input()
                for module in self.features:
                    x = module(x)
                    if isinstance(module, HandoffModule) and module.active_flag.item() == 1:
                        # In full implementation, would send to downstream
                        break
            else:
                # Downstream would receive and continue computation
                # Simplified for demonstration
                x = self.make_input()
                for module in self.features:
                    x = module(x)
                    
            latency = time.time() - start_time
            self.metrics.e2e_latency.append(latency)
            
        # Calculate throughput
        total_time = sum(self.metrics.e2e_latency)
        self.metrics.total_throughput = num_microbatches / total_time if total_time > 0 else 0

class StaticReployPipeline(BasePipeline):
    """Traditional static pipeline with re-deployment"""
    def __init__(self, rank: int, world_size: int):
        super().__init__(rank, world_size)
        self.model_part = None
        self.current_partition = None
        
    def deploy_model(self, partition_point: int):
        """Deploy model with specific partition point - SIMULATES HEAVYWEIGHT OPERATION"""
        start_time = time.time()
        
        # Simulate the expensive re-deployment process
        features, classifier = self.make_model()
        all_layers = list(features)
        
        if self.rank == 0:
            # Upstream gets layers [0:partition_point]
            self.model_part = nn.Sequential(*all_layers[:partition_point])
        else:
            # Downstream gets layers [partition_point:]
            self.model_part = nn.Sequential(*all_layers[partition_point:])
            
        # Simulate weight loading time (this is the expensive part in real systems)
        time.sleep(0.1)  # Simulate I/O and weight transfer
        
        self.model_part = self.model_part.to(self.device)
        self.current_partition = partition_point
        
        reconfig_time = time.time() - start_time
        
        if self.rank == 0:
            self.metrics.reconfig_time = reconfig_time
            self.metrics.memory_footprint = self.measure_memory()
            
    def run_inference(self, num_microbatches: int = 8):
        """Run inference with static partitioning"""
        self.metrics.e2e_latency = []
        
        # Initial deployment
        if self.current_partition is None:
            self.deploy_model(12)  # Start with middle partition
            
        for mb in range(num_microbatches):
            start_time = time.time()
            
            # Simulate re-deployment at midpoint
            if mb == num_microbatches // 2:
                new_partition = 4  # Switch to different partition
                self.deploy_model(new_partition)
                
            # Run inference
            x = self.make_input()
            x = self.model_part(x)
            
            latency = time.time() - start_time
            self.metrics.e2e_latency.append(latency)
            
        # Calculate throughput
        total_time = sum(self.metrics.e2e_latency)
        self.metrics.total_throughput = num_microbatches / total_time if total_time > 0 else 0

def run_dynamic_pipeline(rank: int, world_size: int):
    """Run dynamic handoff pipeline"""
    pipeline = DynamicHandoffPipeline(rank, world_size)
    pipeline.init_distributed()
    pipeline.build_model()
    
    # Initial memory measurement
    initial_memory = pipeline.measure_memory()
    
    # Run inference
    pipeline.run_inference(num_microbatches=10)
    
    if rank == 0:
        pipeline.metrics.memory_footprint = initial_memory
        print(f"=== DYNAMIC HANDOFF RESULTS ===")
        print(f"Reconfiguration Time: {pipeline.metrics.reconfig_time:.6f}s")
        print(f"Memory Footprint: {pipeline.metrics.memory_footprint:.2f} MB")
        print(f"Throughput: {pipeline.metrics.total_throughput:.2f} microbatches/s")
        print(f"Average Latency: {sum(pipeline.metrics.e2e_latency)/len(pipeline.metrics.e2e_latency):.6f}s")
        
    return pipeline.metrics

def run_static_pipeline(rank: int, world_size: int):
    """Run static re-deployment pipeline"""
    pipeline = StaticReployPipeline(rank, world_size)
    pipeline.init_distributed()
    
    # Run inference
    pipeline.run_inference(num_microbatches=10)
    
    if rank == 0:
        print(f"=== STATIC REDEPLOY RESULTS ===")
        print(f"Reconfiguration Time: {pipeline.metrics.reconfig_time:.6f}s")
        print(f"Memory Footprint: {pipeline.metrics.memory_footprint:.2f} MB")
        print(f"Throughput: {pipeline.metrics.total_throughput:.2f} microbatches/s")
        print(f"Average Latency: {sum(pipeline.metrics.e2e_latency)/len(pipeline.metrics.e2e_latency):.6f}s")
        
    return pipeline.metrics

def compare_strategies(dynamic_metrics: Metrics, static_metrics: Metrics):
    """Compare the two strategies and print results"""
    print("\n" + "="*50)
    print("COMPARATIVE ANALYSIS")
    print("="*50)
    
    comparison_data = {
        'Metric': ['Reconfiguration Time (s)', 'Memory Footprint (MB)', 'Throughput (microbatches/s)', 'Avg Latency (s)'],
        'Dynamic Handoff': [
            f"{dynamic_metrics.reconfig_time:.6f}",
            f"{dynamic_metrics.memory_footprint:.2f}",
            f"{dynamic_metrics.total_throughput:.2f}",
            f"{sum(dynamic_metrics.e2e_latency)/len(dynamic_metrics.e2e_latency):.6f}"
        ],
        'Static Re-deploy': [
            f"{static_metrics.reconfig_time:.6f}",
            f"{static_metrics.memory_footprint:.2f}",
            f"{static_metrics.total_throughput:.2f}",
            f"{sum(static_metrics.e2e_latency)/len(static_metrics.e2e_latency):.6f}"
        ],
        'Improvement': [
            f"{((static_metrics.reconfig_time - dynamic_metrics.reconfig_time) / static_metrics.reconfig_time * 100):.1f}%",
            f"{((static_metrics.memory_footprint - dynamic_metrics.memory_footprint) / static_metrics.memory_footprint * 100):.1f}%",
            f"{((dynamic_metrics.total_throughput - static_metrics.total_throughput) / static_metrics.total_throughput * 100):.1f}%",
            f"{((static_metrics.e2e_latency[-1] - dynamic_metrics.e2e_latency[-1]) / static_metrics.e2e_latency[-1] * 100):.1f}%"
        ]
    }
    
    df = pd.DataFrame(comparison_data)
    print(df.to_string(index=False))
    
    # Determine overall advantage
    reconfig_improvement = (static_metrics.reconfig_time - dynamic_metrics.reconfig_time) / static_metrics.reconfig_time
    memory_improvement = (static_metrics.memory_footprint - dynamic_metrics.memory_footprint) / static_metrics.memory_footprint
    
    if reconfig_improvement > 0.5:  # 50% improvement threshold
        print(f"\n🎯 CONCLUSION: Dynamic Handoff provides SIGNIFICANT advantages in:")
        print(f"   - Reconfiguration speed ({reconfig_improvement*100:.1f}% faster)")
        if memory_improvement > 0:
            print(f"   - Memory efficiency ({memory_improvement*100:.1f}% better)")
        print(f"   - This makes it ideal for dynamic environments!")
    else:
        print(f"\n📊 CONCLUSION: Both strategies have trade-offs. Dynamic Handoff excels in reconfiguration speed.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['dynamic', 'static', 'compare'], default='compare',
                       help="Run mode: dynamic, static, or compare both")
    args = parser.parse_args()
    
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 2))
    
    if args.mode == 'dynamic':
        run_dynamic_pipeline(rank, world_size)
    elif args.mode == 'static':
        run_static_pipeline(rank, world_size)
    else:  # compare
        if rank == 0:
            print("Running comparative analysis...")
            
        # Run both strategies (in real scenario, you'd run them separately)
        # For demonstration, we'll simulate the comparison
        dynamic_metrics = run_dynamic_pipeline(rank, world_size)
        dist.barrier()
        static_metrics = run_static_pipeline(rank, world_size)
        
        if rank == 0:
            compare_strategies(dynamic_metrics, static_metrics)

if __name__ == "__main__":
    main()
