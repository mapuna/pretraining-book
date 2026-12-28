"""Read a page and a recording, then predict the aligned transcript."""
from pathlib import Path
from tempfile import TemporaryDirectory
import wave
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

def patches(path):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
        if im.size != (32, 32):
            raise ValueError("expected a 32 by 32 crop")
        a = np.array(im, dtype=np.float32)/255.
    pixels = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)
    return F.unfold(pixels, kernel_size=16, stride=16).transpose(1, 2)

def frames(path, start, end):
    with wave.open(str(path), "rb") as f:
        fmt = f.getnchannels(), f.getsampwidth(), f.getframerate()
        if fmt != (1, 2, 16000) or not 0 <= start < end <= f.getnframes():
            raise ValueError("expected mono PCM16 at 16 kHz and valid bounds")
        f.setpos(start)
        data = f.readframes(end-start)
    if len(data) != 2*(end-start) or end-start < 400:
        raise ValueError("incomplete recording")
    pcm = np.frombuffer(data, dtype="<i2").astype(np.float32)/32768.
    z = torch.stft(torch.from_numpy(pcm), n_fft=400, hop_length=160,
                   window=torch.hann_window(400), center=False,
                   return_complex=True)
    return torch.log1p(z.abs().square()).T.unsqueeze(0)

def step(page, speech, text):
    img, snd = nn.Linear(768, 32), nn.Linear(201, 32)
    emb, pos = nn.Embedding(258, 32), nn.Embedding(128, 32)
    block = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True,
                                       dropout=0., norm_first=True)
    out = nn.Linear(32, 258)
    modules = nn.ModuleList([img, snd, emb, pos, block, out])
    optimizer = torch.optim.AdamW(modules.parameters(), lr=.001)
    body = list(text.encode())
    x = torch.tensor([[256]+body])
    y = torch.tensor([body+[257]])
    prefix = torch.cat([img(page), snd(speech)], dim=1)
    h = torch.cat([prefix, emb(x)], dim=1)
    n = h.size(1)
    h = h + pos(torch.arange(n, device=h.device))
    mask = torch.ones(n, n, dtype=torch.bool, device=h.device).triu(1)
    h = block(h, src_mask=mask)
    logits = out(h[:, prefix.size(1):])
    loss = F.cross_entropy(logits.transpose(1, 2), y)
    loss.backward()
    assert img.weight.grad.norm() > 0 and snd.weight.grad.norm() > 0
    optimizer.step()
    return n, y.numel(), round(loss.item(), 6)

if __name__ == "__main__":
    torch.manual_seed(72)
    torch.set_num_threads(1)
    with TemporaryDirectory() as d:
        png, wav = Path(d)/"crop.png", Path(d)/"clip.wav"
        page = np.zeros((32, 32, 3), dtype=np.uint8)
        page[:16, 16:, 0] = 255
        Image.fromarray(page).save(png)
        pcm = (12000*np.sin(2*np.pi*400*np.arange(16000)/16000))
        with wave.open(str(wav), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "uncompressed"))
            f.writeframes(pcm.astype("<i2").tobytes())
        p, a = patches(png), frames(wav, 0, 16000)
        assert p.shape == (1, 4, 768) and a.shape == (1, 98, 201)
        assert p.sum() == 256 and p[0, 1, :256].sum() == 256
        assert (a.argmax(-1) == 10).all()
        print(step(p, a, "36"))
