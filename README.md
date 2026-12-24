<div align="center">

<!-- Animated header banner -->
<img src="./frontend/assets/banner.svg" width="100%" alt="SecureSight Banner"/>

<p>
  <img src="https://img.shields.io/badge/Status-Beta-f59e0b?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76b900?style=for-the-badge&logo=nvidia&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pipelines-11%20Active-f59e0b?style=for-the-badge&logo=apachespark&logoColor=white"/>
</p>
<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-0.168-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-Compose-2496ed?style=for-the-badge&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>
</p>
<p>
  <img src="https://img.shields.io/badge/Chain%20of%20Custody-SHA--256%20%2B%20SHA--512-8b5cf6?style=for-the-badge"/>
</p>

<br/>

> **Deepfake detection** for cyber labs and digital investigators.
> 11 AI + forensic pipelines · GPU-accelerated · PDF reports · Chain of custody
>
> **Beta: do not rely on a result alone.** On 376 images it had never seen, it caught 75% of the fakes (77% of face swaps) and called 4% of real photos fake. It has never been measured on deepfake videos or audio. See the [roadmap](ROADMAP.md).

<br/>

[🚀 Quick Start](#-quick-start) · [✨ Key Features & Optimizations](#-key-features--optimizations) · [🔬 Pipelines](#-detection-pipelines) · [🤖 AI Models](#-ai-models) · [📡 API](#-api-reference) · [🐳 Docker](#-docker-deployment) 

</div>

---

## 🎯 What is SecureSight?

SecureSight is a **forensic analysis platform** that analyzes images and videos to detect deepfakes, AI-generated content, and digital manipulation. Every analysis records file hashes and a chain of custody log. It has not been certified against ISO 27037 or any other standard.

```
Upload Image/Video  →  11 Parallel Pipelines  →  Ensemble Verdict  →  PDF Report
       ↓                      ↓                         ↓                    ↓
  SHA-256/512 hash      GPU-accelerated            0-100 score            Custody log
  Chain of custody    Face swap + ELA +            + verdict             ReportLab PDF
  Evidence ID         Copy-Move + more             in < 20 seconds       + Overlays
```

---

## ✨ Key Features & Optimizations

We have meticulously engineered SecureSight for maximum performance, security, and reliability. Here is a breakdown of our latest architectural achievements:

<details>
<summary><b>🛡️ Security & Integrity (Click to expand)</b></summary>

- **Magic Byte Validation:** Files are verified by their binary signatures, preventing malicious uploads masking as images/videos.
- **EXIF Input Sanitization:** Robust protection against XSS and NoSQL injection by sanitizing all EXIF data extracted from attacker-controlled inputs.
- **JWT Entropy Validation:** Fails fast on weak production secrets, ensuring enterprise-grade cryptographic security.
- **Strict Rate Limiting:** Implemented `slowapi` to prevent GPU queue flooding, scraping, and brute-force attacks across all key endpoints (`/analyze`, `/history`, `/auth`).
</details>

<details>
<summary><b>⚡ Performance & Scalability (Click to expand)</b></summary>

- **SHA-256 Deduplication (Zero-Shot Cache):** Re-uploading a file you already analyzed instantly returns your cached GPU analysis results, bypassing redundant pipeline execution and saving massive compute.
- **Database Optimization:** 18+ targeted indexes drastically speed up queries on high-traffic tables.
- **Smart Celery Retries:** Differentiates between transient infrastructure errors and invalid files, preventing infinite retry loops on corrupt uploads.
- **Automated Disk Cleanup:** A background `Celery Beat` task scrubs stale local files hourly, preventing disk exhaustion in high-volume deployments.
</details>

<details>
<summary><b>🧠 Advanced AI Architecture (Click to expand)</b></summary>

- **Real-Time Progress WebSockets:** Users see granular live progress (preprocessing → pipelines → visuals → report) fetched directly from Redis and Celery states.
- **XceptionNet Architecture Fixes:** Restored the original 8-block middle flow and added critical `Dropout(0.2)` regularization to prevent overfitting on complex deepfakes.
- **Admin Stats Dashboard:** Provides real-time aggregations (total analyses, verdict distribution, average processing time, and 7-day trends) using highly optimized queries.
</details>

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         SecureSight Platform                              │
│                                                                           │
│  Frontend ──JWT/API Key──→  FastAPI (Uvicorn)  ──Celery.delay()──→ Worker│
│  HTML/CSS/JS             /analyze /results /auth /health                  │
│                                                                           │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │  Celery Worker (GPU)                                              │    │
│  │                                                                   │    │
│  │  PREPROCESSOR ── Face detection (MTCNN + Haar) + video sampling  │    │
│  │        ↓ face crops                    ↓ full image              │    │
│  │  ┌─────────────────┐         ┌─────────────────────────────┐    │    │
│  │  │  FACE MODELS     │         │  FULL-IMAGE MODELS           │    │    │
│  │  │  Face-swap model │         │  Main detector (HuggingFace) │    │    │
│  │  │  Raises the score│         │  ELA · Copy-Move · JPEG Ghost│    │    │
│  │  │  XceptionNet     │         │  EXIF · Noise · Shadow/Light │    │    │
│  │  │  Eye Reflection  │         └──────────────┬──────────────┘    │    │
│  │  │  Frequency/FFT   │                        │                   │    │
│  │  │  Biometric Mesh  │                        │                   │    │
│  │  └────────┬─────────┘                        │                   │    │
│  │           └─────────────────┬────────────────┘                   │    │
│  │                             ↓                                    │    │
│  │           ENSEMBLE SCORER  (60/40 worst-face/avg)                │    │
│  │           Weighted average led by the main AI model              │    │
│  │           5-tier verdict: AUTHENTIC → CONFIRMED_FAKE             │    │
│  │                             ↓                                    │    │
│  │           Flagged face + ELA overlay + PDF report                │    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                                                                           │
│  PostgreSQL (18+ indexes) · Redis (queue) · MinIO S3 · NVIDIA CUDA      │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Detection Pipelines

### Tier 1 — Deep Learning (Primary)

| # | Pipeline | Model | AUC | Weight |
|---|----------|-------|-----|--------|
| 1 | **Face-Swap Detector** | Perception Encoder ViT-L, retrained for SecureSight | 0.96 on face swaps it had never seen | raises the score, not averaged |
| 2 | **Main AI Detector** | haywoodsloan (HuggingFace), sets about 90% of a photo's average | — | 3.00 |
| 3 | **XceptionNet** | Depthwise Separable CNN (8-Block Middle Flow) | Random init | 0.12 |

### Tier 2 — Image Forensics — Combined weight: 0.14

| # | Pipeline | Technique | Weight |
|---|----------|-----------|--------|
| 4 | **ELA** | Re-compress Q95/Q75, compute pixel diff | 0.05 |
| 5 | **Copy-Move** | ORB 3000 kpts → FLANN → RANSAC geometric verify | 0.03 |
| 6 | **JPEG Ghost** | Compression sweep Q50-100, block-level splicing detect | 0.03 |
| 7 | **EXIF Metadata** | Software tags (Photoshop/FaceApp), thumbnail mismatch | 0.03 |

### Tier 3 — Physical Consistency — Combined weight: 0.03

| # | Pipeline | Technique | Weight |
|---|----------|-----------|--------|
| 8 | **Eye Reflection** | Corneal specular NCC comparison L/R eyes | 0.03 |
| 9 | **Shadow/Lighting** | Sobel gradient multi-quadrant light direction | 0.00 |
| 10 | **Noise Pattern** | Sensor noise residual via NlMeansDenoising | 0.00 |

### Tier 4 — Advanced Analysis — Combined weight: 0.15

| # | Pipeline | Technique | Weight |
|---|----------|-----------|--------|
| 11 | **Frequency Domain** | 2D FFT azimuthal avg + 8×8 DCT block energy | 0.04 |
| 12 | **Biometric Mesh** | MediaPipe 468-pt face mesh — EAR, symmetry, blink | 0.03 |
| 13 | **Audio Deepfake** | MFCC delta, spectral flatness, vocoder artifact | 0.04 |
| 14 | **Lip-Sync** | Audio-visual Pearson correlation via mouth mesh | 0.04 |

---

## 🤖 AI Models

### Face-Swap Detector (trained for SecureSight)

- **Base:** [Meta's Perception Encoder](https://huggingface.co/timm/vit_pe_core_large_patch14_336.fb) (Apache 2.0), 1.2 GB, downloaded on first use.
- **Retrained:** its LayerNorms and the last layer, 106,498 numbers in `backend/weights/face_swap_v1.safetensors`.
- **Training data:** 39,804 real adult faces from [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace) (Kärkkäinen and Joo, CC BY 4.0), and fakes made by blending each face with a changed copy of itself. No deepfake dataset was used.
- **Speed:** about 1.2 s per face on a processor, 0.04 s on an RTX 4050. It checks up to 10 faces in a photo and 5 frames in a video.
- **Train it again:** see `backend/training/face_swap/train.py`.

| Face-swap score | Final verdict is at least |
|-----------------|---------------------------|
| below 0.35 | no effect |
| 0.35 – 0.60 | SUSPICIOUS |
| above 0.60 | LIKELY_FAKE |

### XceptionNet (Optimized)

```python
Architecture: XceptionNet
  ├── 8-Block Middle Flow (Restored from 4-block for complex forgery detection)
  └── Custom classifier head:
      ├── Dropout(0.2)  # Critical regularization added to prevent overfitting
      └── Linear(2048 → 2)
```

### Scoring

The final score is a weighted average of the pipelines that ran, unless the face-swap detector
raises it (see above). The `haywoodsloan` model carries about 90% of that average for a photo; on videos it scores 5 frames and the median counts. If it cannot run, the
analysis fails instead of giving a verdict.

| Main model score | Result on its own |
|------------------|-------------------|
| below 0.04 | LIKELY_AUTHENTIC |
| 0.04 – 0.5 | SUSPICIOUS or higher |
| above 0.5 | LIKELY_FAKE |

One model alone never gives AUTHENTIC or CONFIRMED_FAKE.

**Known limits:** about 1 in 4 fakes is missed, so a low score does not prove a photo is real. All 60 face swaps in the test
came from one tool; others may be harder to catch. A face the app cannot find (about 1 in 10 of those swaps) is not checked for swapping.

---

## ⚖️ Verdict System

```
Score Range    Verdict              Meaning
───────────    ─────────────────    ─────────────────────────────
 0 – 15       🟢 AUTHENTIC           High confidence — genuinely real
15 – 35       🟡 LIKELY_AUTHENTIC    Probably real, minor anomalies
35 – 60       🟠 SUSPICIOUS          Significant anomalies detected
60 – 85       🔴 LIKELY_FAKE         Strong manipulation indicators
85 – 100      ⛔ CONFIRMED_FAKE      Near-certain deepfake / AI generated
```

**Ensemble Fusion Formula:**
```
final = 0.60 × max_face_score + 0.40 × avg_all_faces_score
```

---

## 📡 API Reference

**Base URL:** `http://localhost:8000/api/v1`

| Method | Endpoint | Description | Limit |
|--------|----------|-------------|-------|
| `POST` | `/auth/login` | Get JWT token | `10/min` |
| `POST` | `/auth/register` | Create account | `5/min` |
| `POST` | `/auth/login/2fa` | Get JWT token with a two-factor code | `5/min` |
| `POST` | `/auth/password` | Change your password, signs out other devices | `5/min` |
| `GET` `POST` | `/admin/users` | List or add users (admin) | |
| `PATCH` | `/admin/users/{id}` | Change role, disable or enable (admin) | |
| `POST` | `/admin/users/{id}/reset` | New temporary password, two-factor off (admin) | |
| `GET` | `/health` | Health + GPU status | |
| `GET` | `/ready` | 503 if the database or queue is down | |
| `POST` | `/analyze` | Upload + analyze media | `20/hour` |
| `GET` | `/results/{id}/progress` | Real-time analysis progress | |
| `GET` | `/results/{id}` | Get analysis result | |
| `GET` | `/results/{id}/report` | Download PDF report | |
| `GET` | `/admin/stats` | Admin dashboard data | `30/min` |
| `GET` | `/history` | Analysis history | `60/min` |

---

## 🐳 Docker Deployment

```bash
# 1. Clone and configure
git clone https://github.com/Sharingan001/SecureSight.git && cd SecureSight
cp .env.example .env   # Set JWT_SECRET, both passwords, and the same password in DATABASE_URL

# 2. Build and launch. The database is created or upgraded automatically.
docker compose up -d --build
#    No NVIDIA GPU? Use this instead:
#    docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build

# 3. Verify: database and queue should both say "ok"
curl http://localhost:8000/api/v1/ready
curl http://localhost:8000/api/v1/health   # shows the GPU
python scripts/smoke_test.py http://localhost:8000 image.jpg   # sends a real photo through

# 4. Make yourself the administrator. Prints a temporary password if the account is new
docker compose exec api python -m app.make_admin you@example.com
#    Locked out? Add --reset for a new password with two-factor sign-in turned off

# 5. Access
# Dashboard : http://localhost:8000
# API docs  : http://localhost:8000/docs
# MinIO UI  : http://localhost:9001
```

| Container | Port | Purpose |
|-----------|------|---------|
| `securesight-api` | `8000` | FastAPI + Frontend + Static files |
| `securesight-worker` | — | Celery GPU inference worker |
| `securesight-beat` | — | Starts the hourly cleanup of local copies |
| `securesight-migrate` | — | Upgrades the database, then exits |
| `securesight-db` | `5432` | PostgreSQL 16 |
| `securesight-redis` | `6379` | Redis 7 task broker |
| `securesight-minio` | `9000/9001` | MinIO S3 evidence storage ([pgsty fork](https://github.com/pgsty/minio); the original images were withdrawn) |

The first analysis downloads about 2 GB of AI models and is slow. They are kept in the `models` volume.

Each of the worker's two processes needs up to 4 GB of memory, plus about 2 GB on the GPU. With less, set `--concurrency=1` in `docker-compose.yml`.

GPU mode uses CUDA 13, which needs NVIDIA driver 580 or newer on the host.

Containers run as an unprivileged user. If you ran an older version, hand it the existing folders once:
`docker compose run --rm --user root --no-deps api chown -R app /tmp/securesight`

---

## ⚙️ Key Configuration

```bash
DEVICE=cuda                 # auto | cuda | cpu
USE_FP16=true               # FP16 inference (2× GPU speed)
USE_TTA=true                # Test-Time Augmentation
JWT_SECRET=<32-hex-bytes>   # Enforced Minimum Entropy
ALLOW_REGISTRATION=true     # false: only an admin can add users
MAX_UPLOAD_MB=500
THRESH_LIKELY_FAKE=85.0     # Above = CONFIRMED_FAKE
```

---

## 🔐 Security & Roles

| Role | Permissions |
|------|------------|
| `admin` | Full access — user management, all analyses, stats dashboard |
| `examiner` | Upload + analyze + manage own cases |
| `reviewer` | Read-only all analyses |
| `viewer` | Read-only own analyses |

By default anyone who can open the site can register, as an `examiner`. Before others can reach it, set `ALLOW_REGISTRATION=false` in `.env` and run `docker compose up -d`. Admins then add people under **Users**.

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

<div align="center">
<br/>
<img src="./frontend/assets/footer.svg" width="100%" alt="SecureSight Footer"/>

<p>Built for <strong>forensic integrity</strong> · Designed for <strong>cyber labs</strong> · Deployed with <strong>CUDA precision</strong></p>

<img src="https://img.shields.io/badge/Made%20with-Forensic%20Precision-00d4ff?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Powered%20by-NVIDIA%20GPU-76b900?style=for-the-badge&logo=nvidia"/>

</div>
