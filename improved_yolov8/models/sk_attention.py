import torch
import torch.nn as nn
import torch.nn.functional as F

class SKAttention(nn.Module):
    """选择性核注意力（SKAttention）- 创新点2"""
    def __init__(self, c1, r=16):
        super().__init__()
        self.c = c1
        self.r = r
        self.fc1 = nn.Conv2d(c1, c1 // r, 1, bias=False)
        self.fc2 = nn.Conv2d(c1 // r, c1 * 2, 1, bias=False)
        self.softmax = nn.Softmax(dim=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='silu')

    def forward(self, x):
        b, c, h, w = x.size()
        g = F.adaptive_avg_pool2d(x, 1)
        f = self.fc2(self.fc1(g))
        f = f.view(b, 2, c, 1, 1)
        f = self.softmax(f)
        f1, f2 = f.chunk(2, dim=1)
        f1, f2 = f1.squeeze(1), f2.squeeze(1)
        
        # Win下CPU兼容
        eye1 = torch.eye(c).view(c, 1, 1, 1).to(x.device, non_blocking=True)
        eye3 = torch.eye(c).view(c, 1, 3, 3).to(x.device, non_blocking=True)
        x1 = F.conv2d(x, weight=eye1, groups=c)
        x2 = F.conv2d(x, weight=eye3, padding=1, groups=c)
        out = x1 * f1 + x2 * f2
        return out