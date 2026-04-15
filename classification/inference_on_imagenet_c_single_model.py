# ImageNet-C evaluation for a single model, with Spatial-Mamba-Small support
import os
import json
import time
import argparse
from collections import OrderedDict

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import timm
from timm.utils import accuracy, AverageMeter

from imagecorruptions import corrupt
from models.spatialmamba import SpatialMamba


CORRUPTIONS = [
    'gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur',
    'snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression',
    'speckle_noise','gaussian_blur','spatter','saturate'
]


class ImageNet5k(torchvision.datasets.ImageFolder):
    def __init__(self, image_list='./image_list.json', corruption=None, severity=None, *args, **kwargs):
        self.image_list = set(json.load(open(image_list, 'r'))['images'])
        self.corruption = corruption
        self.severity = severity
        super().__init__(is_valid_file=self.is_valid_file, *args, **kwargs)

    def is_valid_file(self, x: str) -> bool:
        image_name = os.path.basename(x)
        folder_name = os.path.basename(os.path.dirname(x))
        return f'{folder_name}/{image_name}' in self.image_list

    def __getitem__(self, index):
        path, target = self.samples[index]
        pil_image = self.loader(path)
        resize_pil_image = self.transform(pil_image)
        resize_array_image = np.array(resize_pil_image)
        sample = corrupt(resize_array_image, corruption_name=self.corruption, severity=self.severity)
        tensor_sample = transforms.ToTensor()(sample)
        return tensor_sample, target


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', torch.tensor(mean))
        self.register_buffer('std', torch.tensor(std))

    def forward(self, x):
        if torch.max(x) > 1:
            x = x / 255.0
        mean = self.mean.reshape(1, 3, 1, 1).to(x.device)
        std = self.std.reshape(1, 3, 1, 1).to(x.device)
        return (x - mean) / std


def build_spatial_mamba_small():
    return SpatialMamba(
        img_size=224,
        patch_size=4,
        in_chans=3,
        num_classes=1000,
        depths=[2, 4, 21, 5],
        dims=[64, 128, 256, 512],
        d_state=1,
        dt_init='random',
        mlp_ratio=4.0,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
        use_checkpoint=False,
    )


def _clean_state_dict(state_dict):
    cleaned = OrderedDict()
    prefixes = ('module.', 'model.', 'state_dict.')
    for k, v in state_dict.items():
        nk = k
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if nk.startswith(p):
                    nk = nk[len(p):]
                    changed = True
        cleaned[nk] = v
    return cleaned


def load_model(model_name, pretrained_weights, device):
    if model_name == 'spatial_mamba_small':
        model = build_spatial_mamba_small()
        ckpt = torch.load(pretrained_weights, map_location='cpu')
        state = ckpt.get('model', ckpt.get('state_dict', ckpt))
        state = _clean_state_dict(state)
        model_state = model.state_dict()
        matched = OrderedDict()
        skipped = []
        for k, v in state.items():
            if k in model_state and model_state[k].shape == v.shape:
                matched[k] = v
            else:
                skipped.append(k)
        msg = model.load_state_dict(matched, strict=False)
        print(f'Loaded checkpoint from {pretrained_weights}')
        print(f'Matched keys: {len(matched)} | Skipped keys: {len(skipped)}')
        print(msg)
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        model = nn.Sequential(Normalize(mean, std), model)
    else:
        model = timm.create_model(model_name, pretrained=True)
        mean, std = model.default_cfg['mean'], model.default_cfg['std']
        model = nn.Sequential(Normalize(mean, std), model)
    return model.eval().to(device)


@torch.no_grad()
def validate(val_loader, model):
    model.eval()
    batch_time = AverageMeter()
    acc1_meter = AverageMeter()
    acc5_meter = AverageMeter()
    end = time.time()
    for idx, (images, target) in enumerate(val_loader):
        images = images.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        outputs = model(images)
        acc1, acc5 = accuracy(outputs, target, topk=(1, 5))
        acc1_meter.update(acc1.item(), target.size(0))
        acc5_meter.update(acc5.item(), target.size(0))
        batch_time.update(time.time() - end)
        end = time.time()
        if idx % 10 == 0:
            mem = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            print(f'Test: [{idx}/{len(val_loader)}]	Time {batch_time.val:.3f} ({batch_time.avg:.3f})	'
                  f'Acc@1 {acc1_meter.val:.3f} ({acc1_meter.avg:.3f})	'
                  f'Acc@5 {acc5_meter.val:.3f} ({acc5_meter.avg:.3f})	Mem {mem:.0f}MB')
    print(f'* Acc@1 {acc1_meter.avg:.3f} Acc@5 {acc5_meter.avg:.3f}')
    return acc1_meter.avg, acc5_meter.avg


def get_args():
    parser = argparse.ArgumentParser(description='Single-model ImageNet-C evaluation')
    parser.add_argument('--data_dir', required=True, help='ImageNet val root in class-folder format')
    parser.add_argument('--model_name', required=True)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--corruption', default='gaussian_noise', choices=CORRUPTIONS)
    parser.add_argument('--pretrained_weights', default='../pretrained_weights/spatial_mamba_small.pth')
    parser.add_argument('--image_list', default='./image_list.json')
    parser.add_argument('--output_dir', default='./imagenet_c_logs')
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.model_name, args.pretrained_weights, device)
    ine_transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    results = {}
    for severity in range(1, 6):
        dataset = ImageNet5k(root=args.data_dir, image_list=args.image_list, corruption=args.corruption, severity=severity, transform=ine_transform)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        acc1, acc5 = validate(dataloader, model)
        results[str(severity)] = {'acc1': acc1, 'acc5': acc5}
        print(f'corruption={args.corruption} severity={severity} acc1={acc1:.3f} acc5={acc5:.3f}')
    out_path = os.path.join(args.output_dir, f'{args.model_name}_{args.corruption}.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Saved to {out_path}')
