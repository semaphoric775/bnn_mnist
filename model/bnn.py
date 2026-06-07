import torch
import torch.nn as nn
import torch.nn.functional as F


class BinarizeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.sign()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        # Straight-through estimator: pass gradient through, zero out where |x| > 1
        return grad_output * (x.abs() <= 1).float()


def binarize(x):
    return BinarizeFn.apply(x)


class BinarizeLinear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x):
        w_bin = binarize(self.weight)
        return F.linear(x, w_bin)


class BNN(nn.Module):
    def __init__(self, hidden_size=2048):
        super().__init__()
        self.fc1 = BinarizeLinear(784, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.fc2 = BinarizeLinear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.fc3 = BinarizeLinear(hidden_size, 10)
        self.bn3 = nn.BatchNorm1d(10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = binarize(self.bn1(self.fc1(x)))
        x = binarize(self.bn2(self.fc2(x)))
        x = self.bn3(self.fc3(x))
        return x
