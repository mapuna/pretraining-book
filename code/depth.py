"""Common initialization and two parameterizations of residual branches."""
import copy
import math
import torch
from seats import Block
from torch.nn import functional as F


def test(layers, scale_weights, base, ids, labels):
    blocks = copy.deepcopy(base[:layers])
    factor = 1/math.sqrt(2*layers)
    if scale_weights:
        with torch.no_grad():
            for block in blocks:
                block.out.weight.mul_(factor)
                block.down.weight.mul_(factor)
    else:
        def rescale(module, args, y):
            return y*factor
        for block in blocks:
            block.out.register_forward_hook(rescale)
            block.down.register_forward_hook(rescale)
    x = ids.clone().requires_grad_()
    opt = torch.optim.SGD(blocks.parameters(), lr=.01)
    before = blocks(x)
    loss = F.mse_loss(before, labels)
    dx, dy = torch.autograd.grad(loss, (x, before), retain_graph=True)
    loss.backward()
    grad = blocks[0].out.weight.grad.norm().item()
    opt.step()
    with torch.no_grad():
        change = (blocks(x)-before).square().mean().sqrt()
    return before.detach(), dx.norm().item()/dy.norm().item(), grad, change.item()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(48)
    base = torch.nn.Sequential(*[Block(32, 4, 2, 64) for _ in range(32)]).double()
    x, target = torch.randn(2, 3, 16, 32, dtype=torch.double)
    for n in (2, 8, 32):
        a = test(n, False, base, x, target)
        b = test(n, True, base, x, target)
        torch.testing.assert_close(a[0], b[0], atol=1e-12, rtol=0)
        assert abs(a[1]-b[1]) < 1e-12
        assert abs(b[2]/a[2]-math.sqrt(2*n)) < 1e-10
        print(n, a[1], b[2]/a[2], a[3], b[3])
