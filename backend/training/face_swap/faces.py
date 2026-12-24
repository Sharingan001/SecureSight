"""Cut upright adult faces out of FairFace (CC BY 4.0, https://huggingface.co/datasets/HuggingFaceM4/FairFace, folder 1.25).

From backend/, with a GPU:  python -m training.face_swap.faces faces.bin 40000 train-*.parquet
"""
import random, sys, time
from functools import partial
from unittest.mock import patch
import cv2, numpy as np, pyarrow.parquet as pq, torch
from facenet_pytorch import MTCNN
from app.pipeline.align import align_face
out, want, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
with patch.object(torch, "load", partial(torch.load, weights_only=False)):
    det = MTCNN(min_face_size=80, thresholds=[.6, .7, .7], keep_all=False, select_largest=True, device="cuda")
faces, t, seen = [], time.time(), 0
for f in files:
    pf = pq.ParquetFile(f); part = 0
    groups = list(range(pf.num_row_groups)); random.Random(0).shuffle(groups)
    for g in groups:
        rows = [r["image"]["bytes"] for r in pf.read_row_group(g, columns=["image", "age"]).to_pylist() if r["age"] >= 3]  # 3 = 20-29, so adults only
        for k in range(0, len(rows), 64):
            ims = [cv2.imdecode(np.frombuffer(b, np.uint8), 1) for b in rows[k:k + 64]]
            ims = [i for i in ims if i.shape[:2] == (448, 448)]; seen += len(ims)
            if not ims: continue
            _, p, l = det.detect(np.stack([i[..., ::-1] for i in ims]), landmarks=True)
            for im, pr, lm in zip(ims, p, l):
                if lm is None or pr[0] is None or pr[0] < .95: continue
                c = align_face(im, np.array(lm[0], np.float32))
                if c is not None and 150 <= c.shape[0] <= 600 and (c.max(-1) <= 6).mean() < .15: faces.append(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tobytes()); part += 1
        if part >= want / len(files): break
    print(f"{f[-40:]}: {part} faces, {time.time()-t:.0f}s", flush=True)
random.Random(1).shuffle(faces); open(out, "wb").write(b"".join(faces)); np.save(out + ".npy", np.cumsum([0] + [len(f) for f in faces])); print(len(faces), "faces from", seen, "photos")
