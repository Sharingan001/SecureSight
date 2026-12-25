<div align="center">

<!-- Animated header banner -->
<img src="./frontend/assets/banner.svg" width="100%" alt="SecureSight Banner"/>

<p>
  <img src="https://img.shields.io/badge/Status-Beta-f59e0b?style=for-the-badge" alt="Status: beta"/>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20optional-76b900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA GPU optional"/>
  <a href="https://github.com/Sharingan001/SecureSight/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Sharingan001/SecureSight/ci.yml?branch=main&style=for-the-badge&label=Checks" alt="Result of the automatic checks"/></a>
</p>
<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12"/>
  <img src="https://img.shields.io/badge/FastAPI-0.168-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI 0.168"/>
  <img src="https://img.shields.io/badge/PyTorch-2.16-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.16"/>
  <img src="https://img.shields.io/badge/Docker-Compose-2496ed?style=for-the-badge&logo=docker&logoColor=white" alt="Docker Compose"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="MIT license"/>
</p>

<br/>

**Finds AI-generated images and videos, face swaps and edited photos, and writes a PDF report with a chain of custody.**

> **Beta: do not rely on a result alone.** It misses about 1 in 4 fake photos and 4 in 10 AI-generated videos, more after WhatsApp, and has never been measured on audio. See [Accuracy](#-accuracy) and the [roadmap](ROADMAP.md).

[🚀 Quick start](#-quick-start) · [🎯 Accuracy](#-accuracy) · [🔬 How it works](#-how-it-works) · [⚙️ Settings](#️-settings) · [🔐 Roles](#-roles-and-security) · [📡 API](#-api) · [🛠️ Development](#️-development)

</div>

---

## ✨ What it does

- **Checks photos and videos** with 11 detectors for a photo and up to 15 for a video, and gives one score from 0 to 100.
- **Shows its evidence:** the score of every detector, which ones could not run, the face that looked swapped, and maps of possible edits.
- **Leaves the last word to a person:** an examiner signs their own conclusion with reasons, and it goes into the report next to the app's verdict.
- **Writes a PDF report** with SHA-256 and SHA-512 hashes and a log of who handled the file and when.
- **Organises the work:** cases with evidence, notes and a status, a searchable history, and several uploads at once.
- **Manages people:** four roles, two-factor sign-in, and an admin screen for users.

A photo takes about 3 seconds on a processor and about 1 second on an RTX 4050, once the models are loaded. A short video takes about 7 seconds on that card. Without one, the AI-video detector alone takes about 30 seconds.

SecureSight has not been certified against ISO 27037 or any other standard.

---

## 🚀 Quick start

You need [Docker](https://docs.docker.com/get-docker/), about 8 GB of memory for the app, and room for a 2 GB model download. An NVIDIA GPU is optional and needs driver 580 or newer.

```bash
# 1. Get the code and make your settings file
git clone https://github.com/Sharingan001/SecureSight.git && cd SecureSight
cp .env.example .env
```

Now open `.env` and set `JWT_SECRET`, `POSTGRES_PASSWORD` and `MINIO_SECRET_KEY`. Put the same database password in `DATABASE_URL`. The app refuses to start with the example `JWT_SECRET`.

```bash
# 2. Start it. The database is created or upgraded automatically
docker compose up -d --build
#    No NVIDIA GPU? Use this instead:
#    docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build

# 3. Check it: database and queue should both say "ok"
curl http://localhost:8000/api/v1/ready
curl http://localhost:8000/api/v1/health                       # shows the GPU
python scripts/smoke_test.py http://localhost:8000 image.jpg   # sends a real photo through

# 4. Make yourself the administrator. Prints a temporary password if the account is new
docker compose exec api python -m app.make_admin you@example.com
#    Locked out? Add --reset for a new password with two-factor sign-in turned off
```

Then open **http://localhost:8000**. The API documentation is at `/docs`, and the file storage at http://localhost:9001.

**Good to know**
- The first analysis is slow because it downloads the AI models. They are kept in the `models` volume.
- The worker runs two processes. Each needs up to 4 GB of memory, plus about 2 GB on the GPU. With less, set `--concurrency=1` in `docker-compose.yml`.
- **Before other people can reach it,** set `ALLOW_REGISTRATION=false` in `.env` and run `docker compose up -d`. Otherwise anyone who can open the site can register and upload. It also needs HTTPS in front, which is not included yet.
- Coming from an older version? The app no longer runs as root, so hand it the existing folders once:
  `docker compose run --rm --user root --no-deps api chown -R app /tmp/securesight`

<details>
<summary><b>What each container does</b></summary>

| Container | Port | Purpose |
|-----------|------|---------|
| `securesight-api` | `8000` | Website and API |
| `securesight-worker` | — | Runs the analyses |
| `securesight-beat` | — | Starts the hourly cleanup of local copies |
| `securesight-migrate` | — | Upgrades the database, then exits |
| `securesight-db` | `5432`, this machine only | PostgreSQL 16 |
| `securesight-redis` | `6379`, this machine only | Redis 7, the queue |
| `securesight-minio` | `9000/9001`, this machine only | Evidence storage: a [maintained fork](https://github.com/pgsty/minio) of MinIO, whose original images were withdrawn |

</details>

---

## 🎯 Accuracy

Measured with the whole app on 376 images that were not used for training (199 real, 177 fake). The table shows how many were called LIKELY_FAKE or worse.

| | Original file | At WhatsApp quality |
|---|---|---|
| Face swaps | 77% | 73% |
| Edited faces | 55% | 50% |
| Stable Diffusion images | 67% | 44% |
| Qwen images | 100% | 82% |
| **All fakes** | **75%** | **63%** |
| **Real photos, wrongly** | **4%** | **1%** |

Another 7% of the real photos were called SUSPICIOUS (4% at WhatsApp quality).

**AI-generated videos:** 101 videos from 12 current AI tools and 100 real ones, from the [WasItAI benchmark](https://huggingface.co/datasets/wasitaigeneratedcom/frontier-image-video-bench-2026-10). None was used for training.

| | Original file | At WhatsApp quality |
|---|---|---|
| AI-generated videos, LIKELY_FAKE | 58% | 40% |
| AI-generated videos, at least SUSPICIOUS | 69% | 51% |
| **Real videos, wrongly LIKELY_FAKE** | **2%** | **6%** |
| **Real videos, at least SUSPICIOUS** | **13%** | **17%** |

These are the results of the whole app. About half of the false alarms come from the face-swap detector. These real videos, and 200 real clips of people talking, were also used to set the limits, and the AI videos to choose between three versions of the detector. Expect somewhat lower figures on your own files. Videos from Vidu, Hunyuan, Wan and MiniMax were mostly caught; Kling (2 of 12) and Grok (3 of 12) mostly not.

**Face swaps in videos:** short clips of one person talking, from [RTFS-10k](https://huggingface.co/datasets/kontur-ai/rtfs-10k), without sound.

| | LIKELY_FAKE or worse | At least SUSPICIOUS |
|---|---|---|
| Face swaps made with InSwapper (22) | 73% | 82% |
| Face swaps made with UniFace (19) | 79% | 95% |
| **Real videos, wrongly (41)** | **5%** | **7%** |

These 82 videos played no part in setting the face-swap limits; the 41 real ones helped to set those of the AI-video detector. They are few, so the true figures can differ: 61–86% of swaps caught, and up to 16% of real videos called fake.

**What this does not tell you**
- Only a few swap tools were tested: InsightFace on photos, InSwapper and UniFace on videos. Others may be harder to catch.
- Face-swap videos at WhatsApp quality, voices and lip-sync have never been measured.
- The AI-video detector looks at 10 single frames, not at movement or sound. A short AI-made part in a real video can be missed.
- A swap that is visible for only a small part of a video can be missed, because the score is an average.
- If the app finds no face, it cannot check for a swap. That happened in 6 of the 60 swaps.
- A low score is no proof that a photo or video is real.

---

## 🔬 How it works

```
Upload  →  Hash and store  →  Find faces  →  Run the detectors  →  Score and verdict  →  PDF report
```

The website and API (FastAPI) put each upload in a queue (Redis). A Celery worker analyses it, PostgreSQL keeps the results, and MinIO keeps the files.

### Three AI models decide most of the result

**1. Main AI detector** looks at the whole image for signs of AI generation. It is the [haywoodsloan](https://huggingface.co/haywoodsloan/ai-image-detector-dev-deploy) model and carries about 90% of the average for a photo. For a video, 5 frames are scored and the middle score counts. It wrongly flagged about 1 in 5 real videos of people talking, so on videos the AI-video detector decides instead. If this model cannot run, the analysis fails instead of giving a verdict.

**2. Face-swap detector** looks at each face. It checks up to 10 faces in a photo. For a video it averages 10 frames, with up to 5 faces each.

**3. AI-video detector** looks at 10 whole frames of a video for signs that all of it was AI-generated.

The last two were trained for SecureSight. They are not averaged in: a suspicious face or video raises the final score on its own.

| Score of detector 2 or 3 | Final verdict is at least |
|--------------------------|---------------------------|
| below 0.35 | no effect |
| 0.35 – 0.60 | SUSPICIOUS |
| above 0.60 | LIKELY_FAKE |

One model alone never gives AUTHENTIC or CONFIRMED_FAKE.

### Twelve smaller checks add detail

Together they can move a photo's score by less than 10 points, because none of them told fakes from real photos reliably on its own.

| Group | Check | What it compares | Weight |
|-------|-------|------------------|--------|
| Image | Error level analysis | How areas react to being saved again | 0.05 |
| | Copy-move | Areas copied within the image | 0.03 |
| | JPEG ghost | Areas saved at a different quality | 0.03 |
| | EXIF metadata | Editing software, dates and thumbnail | 0.03 |
| Physical | Eye reflection | Highlights in the left and right eye | 0.03 |
| | Shadow and lighting | Direction of the light | 0.02 |
| | Noise pattern | Sensor noise across the image | 0.02 |
| Face | Frequency | Fine detail that AI images often lack | 0.04 |
| | Face mesh | Symmetry and geometry of the face | 0.03 |
| Video only | Temporal | Flicker between frames | 0.04 |
| | Audio | Signs of a synthetic voice | 0.04 |
| | Lip-sync | Mouth movement against the sound | 0.04 |

The main detector's weight is 3.00. Checks that cannot run are left out and listed with the result; they never count as "authentic".

### Verdicts

| Score | Verdict | Meaning |
|-------|---------|---------|
| 0 – 15 | 🟢 AUTHENTIC | No sign of manipulation was found |
| 15 – 35 | 🟡 LIKELY_AUTHENTIC | Probably real, minor anomalies |
| 35 – 60 | 🟠 SUSPICIOUS | Needs a closer look |
| 60 – 85 | 🔴 LIKELY_FAKE | Strong signs of manipulation |
| 85 – 100 | ⛔ CONFIRMED_FAKE | Several detectors agree strongly. Still not proof |

<details>
<summary><b>How the face-swap detector was trained</b></summary>

- **Base:** [Meta's Perception Encoder](https://huggingface.co/timm/vit_pe_core_large_patch14_336.fb) (Apache 2.0), 1.2 GB, downloaded on first use at a fixed version.
- **Retrained:** its LayerNorms and the last layer, 106,498 numbers in `backend/weights/face_swap_v1.safetensors`.
- **Training data:** 39,804 real adult faces from [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace) (Kärkkäinen and Joo, CC BY 4.0), and fakes made by blending each face with a changed copy of itself. No deepfake dataset was used.
- **Train it again:** see `backend/training/face_swap/train.py`.

</details>

<details>
<summary><b>How the AI-video detector was trained</b></summary>

- **Base:** the same Perception Encoder. Both detectors share it, so the second one needs no extra download and hardly any memory.
- **Retrained:** its LayerNorms and the last layer, in `backend/weights/ai_video_v1.safetensors`.
- **AI-made:** about 2,900 videos from some 30 tools, from [Rapidata](https://huggingface.co/Rapidata) (Apache 2.0).
- **Real:** about 1,600 clips from [SA-V](https://ai.meta.com/datasets/segment-anything-video/) by Meta (CC BY 4.0), real scenes and photos from Rapidata, and 1,050 FairFace photos. The real scenes come from only 15 places, which is probably what limits it most.
- Every picture was also used at messenger quality.

</details>

---

## ⚙️ Settings

Set these in `.env`. [`.env.example`](.env.example) explains all of them.

| Setting | Default | Meaning |
|---------|---------|---------|
| `JWT_SECRET` | none, required | Signs the sign-in tokens. Use a long random value |
| `ALLOW_REGISTRATION` | `true` | `false`: only an admin can add people |
| `JWT_EXPIRE_MINUTES` | `1440` | How long a sign-in lasts |
| `DEVICE` | `auto` | `cuda` or `cpu` to force one |
| `MAX_UPLOAD_MB` | `500` | Largest file |
| `VIDEO_SAMPLE_FPS` | `2.0` | Frames taken per second of video |
| `MAX_VIDEO_FRAMES` | `120` | Most frames taken from one video |
| `DEBUG` | `false` | Development only: turns off the `JWT_SECRET` strength check |

---

## 🔐 Roles and security

| Role | Can do |
|------|--------|
| `admin` | Everything: users, all analyses, statistics |
| `examiner` | Upload, analyse and manage their own cases |
| `reviewer` | Read everyone's analyses and cases, and change nothing |
| `viewer` | See their own analyses |

A closed case is locked: nothing can be added to it, and its evidence cannot be deleted, until it is reopened. The notes show who closed or reopened it.

An examiner can sign a conclusion (authentic, fake or inconclusive) for a finished analysis, and change it later. The chain of custody keeps every version. This records who decided what in SecureSight; it is not a certified electronic signature. Reasons must be in Latin letters, because the PDF cannot print other scripts yet.

People who register themselves become an `examiner`. Admins add people and change roles under **Users**.

- Two-factor sign-in with an authenticator app, under **Your account**.
- Changing your password signs out your other devices.
- Uploads are checked by their real file type, not only their name, and are processed without root rights.
- Uploads, sign-ins and searches are limited per IP address.
- Uploading the same file again returns your earlier result.

---

## 📡 API

Base address: `http://localhost:8000/api/v1`. The full list with examples is at `/docs`.

Sign in with `Authorization: Bearer <token>`, or make a key at `/auth/api-key` and send it as `X-API-Key`.

| Method | Address | Purpose | Limit |
|--------|---------|---------|-------|
| `POST` | `/auth/register` | Create an account | 5/min |
| `POST` | `/auth/login` | Sign in | 10/min |
| `POST` | `/auth/login/2fa` | Finish signing in with a two-factor code | 5/min |
| `POST` | `/auth/password` | Change your password | 5/min |
| `POST` | `/auth/api-key` | Make an API key | |
| `POST` | `/analyze` | Upload a photo or video | 20/hour |
| `GET` | `/results/{id}/progress` | How far the analysis is | |
| `GET` | `/results/{id}` | The result | |
| `GET` | `/results/{id}/report` | The PDF report | |
| `PUT` | `/results/{id}/conclusion` | Sign the examiner's conclusion | |
| `GET` | `/results/{id}/custody` | The chain of custody | |
| `DELETE` | `/results/{id}` | Delete an analysis | |
| `GET` | `/history` | Search your analyses | 60/min |
| `GET` `POST` | `/cases` | List or create cases | |
| `GET` `PUT` | `/cases/{id}` | Read or change a case | |
| `GET` `POST` | `/cases/{id}/evidence`, `/cases/{id}/notes` | Evidence and notes of a case | |
| `GET` `POST` | `/admin/users` | List or add users (admin) | |
| `PATCH` | `/admin/users/{id}` | Change a role, disable or enable (admin) | |
| `POST` | `/admin/users/{id}/reset` | New temporary password, two-factor off (admin) | |
| `GET` | `/admin/stats` | Statistics (admin) | 30/min |
| `GET` | `/health` | Status and GPU | |
| `GET` | `/ready` | 503 if the database or queue is down | |

---

## 🛠️ Development

```bash
pip install -r backend/requirements.txt -c backend/constraints.txt
pip install --no-deps facenet-pytorch==2.6.0
cd backend && python -m pytest tests -q
```

The tests need no database, queue or model download. On every push to `main`, GitHub runs them, checks the database upgrades, and sends a real photo through the whole Docker setup.

| Folder | Contents |
|--------|----------|
| `backend/app/api` | Web addresses: sign-in, analyses, cases, users |
| `backend/app/models` | One file per detector |
| `backend/app/pipeline` | Finding faces, scoring, pictures and the PDF report |
| `backend/app/tasks` | Background work: analyses and cleanup |
| `backend/training/face_swap` | Training of the face-swap detector |
| `frontend` | The website, plain HTML, CSS and JavaScript |

---

## 📜 License

MIT for the code. The models and training data keep their own terms:

- Face-swap detector: built on Perception Encoder by Meta (Apache 2.0) and trained on FairFace by Kärkkäinen and Joo (CC BY 4.0).
- AI-video detector: the same base, trained on videos from Rapidata (Apache 2.0), SA-V by Meta (CC BY 4.0) and FairFace (CC BY 4.0). The material was cut into frames, resized and compressed.
- Main AI detector: [haywoodsloan/ai-image-detector-dev-deploy](https://huggingface.co/haywoodsloan/ai-image-detector-dev-deploy) (Apache 2.0).

<div align="center">
<br/>
<img src="./frontend/assets/footer.svg" width="100%" alt="SecureSight Footer"/>
</div>
