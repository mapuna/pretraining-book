"""Patch every subset of eight head outputs on the seat task."""
import math
import torch
from seats import SeatDecoder, data, loss, evaluate


def shapley_values(values, clean):
    assert torch.allclose(values[-1], clean[0], atol=2e-5)
    v = values.double().mean(1)
    phi = []
    for j in range(8):
        phi.append(sum((v[s | (1 << j)]-v[s])/(8*math.comb(7, s.bit_count()))
                       for s in range(256) if not s & (1 << j)))
    effects = torch.stack(phi)
    assert abs(effects.sum() - (v[-1]-v[0])) < 1e-10
    return v, effects


@torch.no_grad()
def patch(net, ids, images, replacement):
    n = len(ids)
    masks = (torch.arange(256)[:, None] >> torch.arange(8)) & 1
    # Run all cases as one batch. At row 1 no seat label is visible yet.
    def run(img, saved=None):
        states = []
        hooks = []
        def hook(layer):
            def replace(module, args):
                z = args[0]
                if saved is None:
                    states.append(z[:, 1].clone())
                    return
                keep = masks[:, 4*layer:4*layer+4].bool()[:, None, :, None]
                donor = saved[layer].reshape(1, n, 4, 12)
                own = z[:, 1].reshape(256, n, 4, 12)
                updated = z.clone()
                updated[:, 1] = torch.where(keep, donor, own).reshape(-1, 48)
                return (updated,)
            return replace
        for i, block in enumerate(net.blocks):
            hooks.append(block.out.register_forward_pre_hook(hook(i)))
        try:
            seq = ids[:, :2].repeat(len(img)//n, 1)
            logits = net(seq, img)[:, 1, 17:19]
            sign = (2*(ids[:, 2]-17)-1).float()
            return (logits[:, 1]-logits[:, 0]).reshape(-1, n) * sign, states
        finally:
            for handle in hooks:
                handle.remove()
    clean, saved = run(images)
    values, _ = run(replacement.repeat(256, 1), saved)
    return shapley_values(values, clean)


def run(seed):
    torch.manual_seed(seed)
    net = SeatDecoder()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.1)
    ids, img, test = data()
    for step in range(1, 101):
        opt.zero_grad(set_to_none=True)
        loss(net, ids[~test], img[~test]).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step in (1, 25, 100):
            i, x = ids[test], img[test]
            v, phi = patch(net, i, x, x[:, [1, 0, 2, 3]])
            right, _ = patch(net, i, x, x[:, [0, 1, 3, 2]])
            if step == 100:
                same, _ = patch(net, i, x, x)
                assert (same-same[0]).abs().max() < 2e-5
            a = evaluate(net, i, x)
            print(seed, step, a, *(round(y.item(), 4) for y in
                  (v[0], v[15], v[240], v[-1], right[-1]-right[0], *phi)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for trial in (314, 315, 316, 317):
        run(trial)
