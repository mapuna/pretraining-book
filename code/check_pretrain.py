"""Numerical controls for pretrain.py, independent of a GPU installation."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import chdir
import re
import numpy as np
import torch
from pretrain import Decoder, arguments, run, batches, backward, window
from budget import count, designs
from placement import plans

def recipe_trial(root):
    source = Path("chapters/engineering.tex").read_text()
    code = re.findall(r"\\begin\{lstlisting\}\[language=Python[^\]]*\]"
                      r"(.*?)\\end\{lstlisting\}", source, re.S)
    assert len(code) == 1
    with chdir(root):
        exec(code[0], {})
        run(arguments(["--data", "train.npy", "--valid", "valid.npy",
                       "--revision", "guides-v1", "--length", "2",
                       "--micro", "2", "--accum", "2", "--steps", "3"]))
    profile = Path("code/replicas.csv")
    groups = sorted(plans(profile, 192, 2048, 46))
    assert [ms for ms, *_ in groups] == [370,374,538]
    assert groups[0][-1] == [3]*8+[1]*8
    assert min(plans(profile, 192, 2048, 21, ["F"]))[0] == 453
    assert min(plans(profile, 192, 2048, 21, ["S"]))[0] == 1005

def gradient_trial():
    torch.manual_seed(33)
    net = Decoder("tiny", False).double()
    cpu = torch.device("cpu")
    sizes, accum, length = [2, 1], 2, 17
    n = sum(sizes)*accum*length
    x, y = window(None, 0, 6, length, 512, cpu)
    backward(net, x, y, 1/n, False, True)
    expected = [p.grad.clone() for p in net.parameters()]
    seen, replicas = [], []
    for r in range(2):
        replica = deepcopy(net)
        replica.zero_grad(set_to_none=True)
        replica.recompute = True
        for lo, hi in batches(0, sizes, r, accum):
            seen.extend(range(lo, hi))
            x, y = window(None, lo, hi, length, 512, cpu)
            backward(replica, x, y, 2/n, False, True)
        replicas.append([p.grad for p in replica.parameters()])
    assert sorted(seen) == list(range(6))
    errors = []
    for a, b, ref in zip(*replicas, expected):
        actual = (a+b)/2
        torch.testing.assert_close(actual, ref, rtol=1e-10, atol=1e-12)
        errors.append((actual-ref).abs().max().item())
    print("maximum gradient difference", max(errors))

def restart_trial(root):
    data = root/"tokens.npy"
    np.save(data, np.arange(513, dtype=np.uint32) % 257)
    valid = root/"valid.npy"
    np.save(valid, np.arange(101, dtype=np.uint32) + 258)
    args = ["--data", str(data), "--revision", "fixture-v1", "--warmup", "3",
            "--valid", str(valid)]
    full, opt = run(arguments(args))
    run(arguments(args+["--checkpoint", str(root), "--stop-at", "2"]))
    again = args+["--resume", str(root/"step-00000002")]
    resumed, state = run(arguments(again))
    torch.testing.assert_close(full.state_dict(), resumed.state_dict(),
                               rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), state.state_dict(),
                               rtol=0, atol=0)
    try:
        run(arguments(again+["--revision", "different"]))
    except ValueError as e:
        assert "revision changed" in str(e)
    else:
        raise AssertionError("different input accepted")
    print("CPU restart and input checks passed")

if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.device("meta"):
        for i, name in enumerate("ABCDE"):
            model = Decoder(name, False)
            assert sum(p.numel() for p in model.parameters()) == count(designs[i])[0]
    gradient_trial()
    with TemporaryDirectory() as d:
        recipe_trial(Path(d))
        restart_trial(Path(d))
