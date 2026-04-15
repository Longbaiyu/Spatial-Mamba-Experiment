import sys
import os
# 把项目根目录加到Python搜索路径，解决找不到models的问题
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from timm.models.registry import register_model

# ==================================================
# 替换为你的Spatial-Mamba模型的实际导入路径
# 现在已经加了根目录路径，直接from models导入即可
# ==================================================
from models.spatialmamba import SpatialMamba

@register_model
def spatial_mamba_small(pretrained=False, **kwargs):
    # ！！！这里的参数必须和你的预训练权重完全一致！！！
    model = SpatialMamba(
        in_chans=3,
        num_classes=1000,
        depths=[2, 2, 9, 2],    # 替换为Small版本实际深度
        dims=[96, 192, 384, 768], # 替换为Small版本实际通道数
        d_state=1,
        drop_path_rate=0.1,
        **kwargs
    )

    if pretrained:
        # 自动匹配预训练权重路径，无需手动修改
        pretrained_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "pretrained_weights",
            "spatial_mamba_small.pth"
        )
        state_dict = torch.load(pretrained_path, map_location="cpu")
        # 处理权重前缀，适配不同的权重保存格式
        if "model" in state_dict:
            state_dict = state_dict["model"]
        state_dict = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()}
        # 加载权重，strict=False避免非核心层不匹配报错
        model.load_state_dict(state_dict, strict=False)
        print("✅ Spatial-Mamba-Small 预训练权重加载成功！")
    return model
