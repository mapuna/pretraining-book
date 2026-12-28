"""Run inline Python examples and tests from the book directory."""
from pathlib import Path
import re
import numpy as np
from attention import fit
from budget import count, designs, days
from seats import run
import torch

torch.set_num_threads(1)
torch.manual_seed(7)
for name in ['data', 'systems', 'media']:
    src = Path('chapters', name + '.tex').read_text()
    blocks = re.findall(r'\\begin{lstlisting}\[language=Python[^\]]*\]'
                        r'(.*?)\\end{lstlisting}', src, re.S)
    env = {}
    for block in blocks:
        exec(block, env)
    print(name, len(blocks))

scores = torch.zeros(3, 3, requires_grad=True)
matches = torch.eye(3, dtype=torch.bool)
loss = env['paired_loss'](scores, matches)
np.testing.assert_allclose(loss.item(), np.log(3))
loss.backward()
assert torch.isfinite(scores.grad).all()
assert env['paired_loss'](scores, ~torch.zeros_like(matches)) == 0
try:
    env['paired_loss'](scores, torch.zeros_like(matches))
except ValueError:
    pass
else:
    raise AssertionError('missing positive')
z = torch.zeros(1, 4, 5, requires_grad=True)
ids = torch.tensor([[0, 1, 2, 3]])
doc = torch.tensor([[0, 0, 1, 1]])
valid = torch.tensor([[True, True, True, False]])
loss, n = env['conditional_sum'](z, ids, doc, valid)
assert n.item() == 1
np.testing.assert_allclose(loss.item(), np.log(5))
loss.backward()
assert z.grad[0, 1:].abs().sum().item() == 0
u = torch.zeros(4, 3, 5)
net = lambda x, t, c: torch.ones_like(x)
assert torch.equal(env['sample'](net, u, None, 8), u+1)
assert env['velocity_loss'](net, u, None).isfinite()
assert count(designs[0])[0] == 350274560
assert count(designs[-1])[:2] == (3107813072896, 63755001856)
assert round(days(designs[-1], 15e12, 8192), 2) == 34.07
assert fit('image')[1] > .99
assert abs(fit('blind')[1] - .5) < .001
assert run()[2:] == (1., 0.)
assert run(False)[2:] == (0., 0.)
print('All checks passed.')
