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
from typing import List, Tuple, Dict, Optional
import torch
import torch.nn as nn
import torch.distributed as dist
import torchvision.models as models
from dataclasses import dataclass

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
        
    def cleanup_distributed(self):
        """Cleanup distributed process group"""
        if dist.is_initialized():
            dist.destroy_process_group()
        
    def make_model(self):
        """Create VGG model"""
        vgg = models.vgg16(pretrained=False)
        return vgg.features, vgg.classifier
        
    def measure_memory(self):
        """Measure current GPU memory usage in MB"""
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 1024 / 1024
        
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
        
        return self.metrics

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
            if mb == num_microbatches // 2 and self.rank == 0:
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
        
        return self.metrics

def run_dynamic_pipeline(rank: int, world_size: int):
    """Run dynamic handoff pipeline"""
    try:
        pipeline = DynamicHandoffPipeline(rank, world_size)
        pipeline.init_distributed()
        pipeline.build_model()
        
        # Initial memory measurement
        initial_memory = pipeline.measure_memory()
        
        # Run inference
        metrics = pipeline.run_inference(num_microbatches=6)  # Reduced for faster testing
        
        if rank == 0:
            metrics.memory_footprint = initial_memory
            print(f"=== DYNAMIC HANDOFF RESULTS ===")
            print(f"Reconfiguration Time: {metrics.reconfig_time:.6f}s")
            print(f"Memory Footprint: {metrics.memory_footprint:.2f} MB")
            print(f"Throughput: {metrics.total_throughput:.2f} microbatches/s")
            avg_latency = sum(metrics.e2e_latency)/len(metrics.e2e_latency) if metrics.e2e_latency else 0
            print(f"Average Latency: {avg_latency:.6f}s")
            
        return metrics
    finally:
        # Clean up CUDA memory
        torch.cuda.empty_cache()

def run_static_pipeline(rank: int, world_size: int):
    """Run static re-deployment pipeline"""
    try:
        pipeline = StaticReployPipeline(rank, world_size)
        pipeline.init_distributed()
        
        # Run inference
        metrics = pipeline.run_inference(num_microbatches=6)  # Reduced for faster testing
        
        if rank == 0:
            print(f"=== STATIC REDEPLOY RESULTS ===")
            print(f"Reconfiguration Time: {metrics.reconfig_time:.6f}s")
            print(f"Memory Footprint: {metrics.memory_footprint:.2f} MB")
            print(f"Throughput: {metrics.total_throughput:.2f} microbatches/s")
            avg_latency = sum(metrics.e2e_latency)/len(metrics.e2e_latency) if metrics.e2e_latency else 0
            print(f"Average Latency: {avg_latency:.6f}s")
            
        return metrics
    finally:
        # Clean up CUDA memory
        torch.cuda.empty_cache()

def compare_strategies(dynamic_metrics: Metrics, static_metrics: Metrics):
    """Compare the two strategies and print results"""
    print("\n" + "="*60)
    print("COMPARATIVE ANALYSIS")
    print("="*60)
    
    # Calculate averages safely
    dynamic_avg_latency = sum(dynamic_metrics.e2e_latency)/len(dynamic_metrics.e2e_latency) if dynamic_metrics.e2e_latency else 0
    static_avg_latency = sum(static_metrics.e2e_latency)/len(static_metrics.e2e_latency) if static_metrics.e2e_latency else 0
    
    # Prepare comparison data
    headers = ["Metric", "Dynamic Handoff", "Static Re-deploy", "Improvement"]
    data = [
        ["Reconfiguration Time (s)", 
         f"{dynamic_metrics.reconfig_time:.6f}", 
         f"{static_metrics.reconfig_time:.6f}",
         f"{((static_metrics.reconfig_time - dynamic_metrics.reconfig_time) / static_metrics.reconfig_time * 100):.1f}% faster"],
        
        ["Memory Footprint (MB)", 
         f"{dynamic_metrics.memory_footprint:.2f}", 
         f"{static_metrics.memory_footprint:.2f}",
         f"{((static_metrics.memory_footprint - dynamic_metrics.memory_footprint) / static_metrics.memory_footprint * 100):.1f}% better"],
        
        ["Throughput (microbatches/s)", 
         f"{dynamic_metrics.total_throughput:.2f}", 
         f"{static_metrics.total_throughput:.2f}",
         f"{((dynamic_metrics.total_throughput - static_metrics.total_throughput) / static_metrics.total_throughput * 100):.1f}% better"],
        
        ["Average Latency (s)", 
         f"{dynamic_avg_latency:.6f}", 
         f"{static_avg_latency:.6f}",
         f"{((static_avg_latency - dynamic_avg_latency) / static_avg_latency * 100):.1f}% better"]
    ]
    
    # Print formatted table
    col_widths = [25, 20, 20, 25]
    
    # Print headers
    header_line = "".join(f"{headers[i]:<{col_widths[i]}}" for i in range(len(headers)))
    print(header_line)
    print("-" * sum(col_widths))
    
    # Print data rows
    for row in data:
        row_line = "".join(f"{row[i]:<{col_widths[i]}}" for i in range(len(row)))
        print(row_line)
    
    # Determine overall advantage
    reconfig_improvement = (static_metrics.reconfig_time - dynamic_metrics.reconfig_time) / static_metrics.reconfig_time
    
    print("\n" + "="*60)
    if reconfig_improvement > 0.5:  # 50% improvement threshold
        print("🎯 CONCLUSION: Dynamic Handoff provides SIGNIFICANT advantages!")
        print("   - Much faster reconfiguration (near zero overhead)")
        print("   - Ideal for dynamic environments requiring frequent adjustments")
    else:
        print("📊 CONCLUSION: Dynamic Handoff excels in reconfiguration speed")
        print("   - Static re-deploy may be better for memory-constrained environments")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['dynamic', 'static', 'compare'], default='compare',
                       help="Run mode: dynamic, static, or compare both")
    args = parser.parse_args()
    
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 2))
    
    try:
        if args.mode == 'dynamic':
            run_dynamic_pipeline(rank, world_size)
        elif args.mode == 'static':
            run_static_pipeline(rank, world_size)
        else:  # compare
            if rank == 0:
                print("Running comparative analysis...")
                print("First testing Dynamic Handoff pipeline...")
            
            # Run dynamic pipeline
            dynamic_metrics = run_dynamic_pipeline(rank, world_size)
            
            # Important: Clean up and reinitialize for static pipeline
            if dist.is_initialized():
                dist.destroy_process_group()
            torch.cuda.empty_cache()
            time.sleep(1)  # Brief pause to ensure cleanup
            
            if rank == 0:
                print("\n" + "="*60)
                print("Now testing Static Re-deployment pipeline...")
                print("="*60)
            
            # Run static pipeline
            static_metrics = run_static_pipeline(rank, world_size)
            
            # Only rank 0 does the comparison
            if rank == 0:
                compare_strategies(dynamic_metrics, static_metrics)
                
    except Exception as e:
        print(f"Error in rank {rank}: {e}")
        raise
    finally:
        # Ensure cleanup
        if dist.is_initialized():
            dist.destroy_process_group()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
