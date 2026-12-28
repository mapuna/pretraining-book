"""Compare reading the seating plans with predicting the omitted drawing."""
import torch
from seats import SeatDecoder, data, loss


@torch.no_grad()
def audit(net, ids, image, withheld, visible):
    net.eval()
    x = ids[:, :2]  # marker and edition
    pixels = image if visible else torch.zeros_like(image)
    first = net(x, pixels)[:, -1].argmax(-1)
    prefix = torch.cat([x, first[:, None]], 1)
    second = net(prefix, pixels)[:, -1].argmax(-1)
    generated = torch.stack([first, second], 1)
    correct = (generated == ids[:, 2:4]).all(-1)
    return [int(correct[mask].sum()) for mask in (~withheld, withheld)]


def fit(seed, visible):
    ids, image, test = data()
    torch.manual_seed(seed)
    net = SeatDecoder()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.1)
    inputs = image if visible else torch.zeros_like(image)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loss(net, ids[~test], inputs[~test]).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    return audit(net, ids, image, test, visible)


def omission_rule():
    ids, _, test = data()
    correct = torch.zeros_like(test)
    for e in ids[:, 1].unique():
        rows = ids[:, 1] == e
        observed = ids[rows & ~test, 2:4]
        missing = torch.tensor([2*(17+18), 2*(19+20)]) - observed.sum(0)
        correct[rows] = (ids[rows, 2:4] == missing).all(-1)
    assert torch.equal(correct, test)
    return [int(correct[mask].sum()) for mask in (~test, test)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("rule or seed, input, observed (48), withheld (16)")
    print("omission, edition", *omission_rule())
    for seed in range(314, 318):
        for visible in (False, True):
            scores = fit(seed, visible)
            print(seed, "picture" if visible else "blind", *scores)
            if not visible:
                assert sum(scores) <= 16
