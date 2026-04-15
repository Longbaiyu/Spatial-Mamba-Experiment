import torch
import torch.nn as nn
from timm.models.registry import register_model
from functools import partial

# 导入Spatial-Mamba核心模块
import sys
sys.path.append('/root/autodl-tmp/Spatial-Mamba-main/classification/models')
from spatialmamba import SpatialMamba

# 定义Spatial-Mamba-Small模型配置，和官方完全一致
@register_model
def spatial_mamba_small(pretrained=False, pretrained_path='./pretrained_weights/spatial_mamba_small.pth', **kwargs):
    model = SpatialMamba(
        in_chans=3,
        num_classes=1000,
        depths=[2, 4, 12, 4],
        dims=[96, 192, 384, 768],
        d_state=1,
        **kwargs
    )
    # 加载预训练权重
    if pretrained:
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        # 处理权重key（适配官方权重格式）
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        # 去除module.前缀（如果有）
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        # 加载权重
        model.load_state_dict(state_dict, strict=True)
        print(f"✅ Spatial-Mamba-Small预训练权重加载成功")
    return model
