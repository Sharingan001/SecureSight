"""Train the face-swap detector: Perception Encoder, only its LayerNorms and a new last layer change.

From backend/, with a GPU (about 2 s per step on an RTX 4050):
    python -m training.face_swap.train faces.bin base.safetensors out 2000 16 test1.pkl
base.safetensors: huggingface.co/timm/vit_pe_core_large_patch14_336.fb
test1.pkl: list of {"file": "real/<group>/x.jpg", "version": "original", "aligned": [upright crops]}.
Every 250 steps are saved and checked on it. weights/face_swap_v1.safetensors is step 250: later steps
got better at the blended fakes but not at real face swaps.
"""
import json, math, pickle, sys, time
from pathlib import Path
import cv2, numpy as np, timm, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from training.face_swap.blend import common, fake
SIZE = 336


def prep(x): return torch.from_numpy(cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_AREA if x.shape[0] > SIZE else cv2.INTER_CUBIC)[..., ::-1].copy()).permute(2, 0, 1)


class Faces:
    """All photos in one file on disk, shared by the loader processes instead of copied into each."""
    def __init__(self, path, a, b): self.path, self.at, self.a, self.b, self.d = path, np.load(path + ".npy"), a, b, None
    def __len__(self): return self.b - self.a

    def __getitem__(self, i):
        if self.d is None: self.d = np.memmap(self.path, np.uint8, "r")
        return np.array(self.d[self.at[self.a + i]:self.at[self.a + i + 1]])


class Pairs(Dataset):
    def __init__(self, faces, n, seed): self.f, self.n, self.seed = faces, n, seed
    def __len__(self): return self.n

    def __getitem__(self, i):
        r = np.random.default_rng([self.seed, i]); x = cv2.imdecode(self.f[int(r.integers(len(self.f)))], 1)
        return torch.stack([prep(y) for y in common([x, fake(x, r)], r)])


class Net(nn.Module):
    def __init__(self, base=None):
        super().__init__()
        self.body = timm.create_model("vit_pe_core_large_patch14_336", pretrained=False, num_classes=0)
        if base:
            miss = self.body.load_state_dict({k: v for k, v in load_file(base).items() if not k.startswith("head.")}, strict=False)
            assert not miss.missing_keys, miss.missing_keys
        self.head = nn.Linear(self.body.num_features, 2)

    def forward(self, x): return self.head(F.normalize(self.body((x.float() / 255 - .5) / .5), dim=1) * 16)


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    faces, base, out, steps, bs, set1 = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6:]
    assert torch.cuda.is_available(), "no GPU: refusing to train on the processor"; print("training on", torch.cuda.get_device_name(0), flush=True)
    out.mkdir(exist_ok=True); torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = True
    n = len(np.load(faces + ".npy")) - 1; held, faces = Faces(faces, 0, 300), Faces(faces, 300, n)
    m = Net(base); m.body.to(torch.bfloat16)  # the fixed part in half precision, the trained part stays exact
    for p in m.body.parameters(): p.requires_grad = False
    norms = [p for k in m.body.modules() if isinstance(k, nn.LayerNorm) for p in k.float().parameters(recurse=False)]; m.cuda()
    for p in norms: p.requires_grad = True
    print("trained numbers:", sum(p.numel() for p in norms) + sum(p.numel() for p in m.head.parameters()), "faces:", len(faces), flush=True)
    opt = torch.optim.AdamW([{"params": norms, "lr": 3e-4, "weight_decay": 0}, {"params": m.head.parameters(), "lr": 1e-3, "weight_decay": 0}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * (.05 + .95 * .5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    s1 = [r for f in set1 for r in pickle.load(open(f, "rb")) if r["version"] == "original" and r["aligned"]]
    held = [Pairs(held, 300, 99)[i] for i in range(300)]

    @torch.inference_mode()
    def score(batch): return torch.cat([m(b.cuda()).float().diff(dim=-1)[:, 0].cpu() for b in batch.split(32)]).numpy()

    def check(step):
        m.eval(); torch.cuda.empty_cache()
        with torch.autocast("cuda", torch.bfloat16):
            p = score(torch.cat(held)); s = score(torch.stack([prep(r["aligned"][0]) for r in s1]))
        real = np.array([r["file"].startswith("real") for r in s1]); res = {"step": step, "blended": round(roc_auc_score([0, 1] * 300, p), 4)}
        for g in ("face_swap", "edited_face", "stable_diffusion"):
            for part in ("celebrity", "everyday"):
                a = s[[part in r["file"] for r in s1]]; b = s[[g in r["file"] for r in s1]]; res[f"{g}/{part}"] = round(roc_auc_score([0] * len(a) + [1] * len(b), [*a, *b]), 3)
        cut = np.sort(s[real])[int(math.ceil(.98 * real.sum())) - 1]; res["swaps_at_2%"] = round(float((s[[("face_swap" in r["file"]) for r in s1]] > cut).mean()), 3)
        print(json.dumps(res), flush=True); m.train(); return res

    dl = DataLoader(Pairs(faces, steps * bs, 0), batch_size=bs, num_workers=4, pin_memory=True, persistent_workers=False)
    check(0); t = time.time(); run = []
    for step, b in enumerate(dl, 1):
        parts = b.split(4); total = 0  # 8 images at a time fit in 6 GB
        for q in parts:
            y = torch.tensor([0, 1] * len(q), device="cuda")
            with torch.autocast("cuda", torch.bfloat16): loss = F.cross_entropy(m(q.flatten(0, 1).cuda(non_blocking=True)).float(), y) / len(parts)
            loss.backward(); total += loss.item()
        assert math.isfinite(total); nn.utils.clip_grad_norm_(norms, 1.); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); run.append(total)
        if step in (5, 20, 50) or step % 100 == 0: print(f"step {step} loss {np.mean(run[-100:]):.3f} {(time.time()-t)/step:.2f}s/step mem {torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
        if step % 250 == 0 or step == steps:
            check(step)  # only what training changed is saved; the base model stays as published
            keep = {k: v for k, v in m.state_dict().items() if k.startswith("head.") or any(v.data_ptr() == p.data_ptr() for p in norms)}
            save_file({k: v.contiguous().cpu() for k, v in keep.items()}, str(out / f"step{step}.safetensors"))
    print("DONE", f"{(time.time()-t)/60:.1f} min")
