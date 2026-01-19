import torch
import torch.nn as nn
from torchvision.models import vgg16

def build_vgg16_features(pretrained=False):
    model = vgg16(weights=None if not pretrained else 'IMAGENET1K_V1')
    return model.features  # return features only

def partition_model(model, stage_partitions):
    """
    stage_partitions: list of tuples [(start_layer, end_layer), ...]
    returns: list of nn.Sequential for each stage
    """
    stages = []
    for start, end in stage_partitions:
        layers = []
        for i in range(start, end):
            layers.append(model[i])
        stages.append(nn.Sequential(*layers))
    return stages

