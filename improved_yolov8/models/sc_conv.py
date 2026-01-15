import torch
import torch.nn as nn
import torch.nn.functional as F

class SCConv(nn.Module):
    """空间-通道重建卷积（SCConv）- 创新点1"""
    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        self.cv1 = nn.Conv2d(c1, c2, k, s, k//2, groups=g, bias=False)
        self.cv2 = nn.Conv2d(c2, c2, k, 1, k//2, groups=c2, bias=False)
        self.act = nn.SiLU() if act else nn.Identity()
        self._init_weights()

    def _init_weights(self):
        """权重初始化（跨平台数值稳定）"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='silu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.cv1(x)
        x = self.cv2(x)
        return self.act(x)

class C2f_SC(nn.Module):
    """改进的C2f模块（集成SCConv）"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)  # 隐藏通道数
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1, bias=False)
        self.cv2 = nn.Conv2d(2 * self.c, c2, 1, 1, bias=False)
        self.m = nn.ModuleList([SCConv(self.c, self.c) for _ in range(n)])
        self.shortcut = shortcut and c1 == c2

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y[1] = y[1] + sum(m(y[1]) for m in self.m)
        y = torch.cat(y, 1)
        return x + self.cv2(y) if self.shortcut else self.cv2(y)