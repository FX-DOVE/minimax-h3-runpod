# MiniMax H3 FL2VA on Runpod Serverless

A queue-based Runpod Serverless worker for **MiniMax H3 Base FL2VA**. The worker starts a local vLLM-Omni video server, validates Runpod jobs, downloads optional keyframes, generates synchronized video and native stereo audio, uploads the MP4 to Cloudflare R2 (or another S3-compatible store), and returns a time-limited URL.

> [!CAUTION]
> MiniMax H3 is governed by a custom, territorially restricted license. The community license excludes the United States, European Union, United Kingdom, and Republic of Korea. Do not download, run, deploy, or make the model available from an excluded territory without separate written authorization from MiniMax. See [License, territory, and safeguards](#license-territory-and-safeguards). This is not legal advice.

## Scope

This repository intentionally supports the official **FL2VA checkpoint only**:

- `t2va`: prompt to synchronized video and audio, with no input image.
- `fl2va`: first-frame, last-frame, or first-and-last-frame conditioning.
- H3-Base output: 768p, 24 FPS, native 32 kHz stereo audio, 4–15 seconds.

It does **not** download, load, or expose Ref2VA. It also does not provide H3-Context-IR or H3-Regenerate-2K; those stages are hosted MiniMax services and are not part of the open-weight release. Consequently, this worker is not the complete hosted 2K workflow.

The model path is fixed by default to:

```text
/runpod-volume/models/MiniMax-H3/FL2VA
```

## Architecture

```text
Runpod queue API
      |
      v
handler.py (Runpod handler)
  |-- Pydantic request validation and bounded generation controls
  |-- HTTPS keyframe fetch with SSRF, redirect, size, format, and pixel checks
  |-- per-job temporary directory
  |
  v
src/vllm_client.py
      |
      | multipart POST /v1/videos/sync
      v
vLLM-Omni (localhost:8091)
      |
      | FL2VA-only MiniMax H3 model on /runpod-volume
      v
MP4 with native audio
      |
      v
Cloudflare R2 / S3-compatible bucket
      |
      v
Runpod result containing object key and presigned GET URL
```

At container startup, `entrypoint.sh`:

1. Validates the persistent FL2VA model, downloading it only when permitted and necessary.
2. Starts vLLM-Omni with `--task-type fl2va`, one visible GPU, CPU offload, VAE tiling, and the configured diffusion attention backend.
3. Polls the local `/health` endpoint for up to `VLLM_STARTUP_TIMEOUT`.
4. Starts the Runpod handler only after vLLM reports ready.
5. Terminates the worker if either vLLM or the handler exits.

`/v1/videos/sync` is internal to the container. Clients call the Runpod queue endpoint, not port 8091.

## Repository layout

```text
Dockerfile                    Worker image based on vllm/vllm-omni:v0.26.0
entrypoint.sh                 Model validation, vLLM startup, readiness, lifecycle
handler.py                    Runpod job orchestration and sanitized errors
scripts/prepare_models.sh     Locked, staged, FL2VA-only Hugging Face download
src/config.py                 Environment configuration
src/schemas.py                Public request and result contracts
src/media.py                  Safe image download and validation
src/vllm_client.py            vLLM multipart request adapter
src/storage.py                R2/S3 upload and presigned URL generation
examples/                     Ready-to-edit Runpod request bodies
tests/                        Unit tests
```

## API contract

Use a **queue-based** Runpod endpoint. Every request has Runpod's outer `input` object.

### Input schema

| Field | Type | Required | Default / constraints |
|---|---|---:|---|
| `task` | string | yes | `t2va` or `fl2va` |
| `prompt` | string | yes | 1–20,000 characters after trimming |
| `duration_seconds` | number | no | `8.7`; 4.0–15.0 |
| `aspect_ratio` | string | no | `16:9`; one of `auto`, `21:9`, `16:9`, `4:3`, `1:1`, `3:4`, `9:16` |
| `seed` | integer | no | `0`; 0–2,147,483,647 |
| `first_frame_url` | string or null | no | Public HTTP(S) JPEG, PNG, or WebP URL; max URL length 2,048 |
| `last_frame_url` | string or null | no | Public HTTP(S) JPEG, PNG, or WebP URL; max URL length 2,048 |
| `num_inference_steps` | integer | no | `50`; 4–100 |
| `flow_shift` | number | no | `12.0`; 0.1–30.0 |
| `audio_flow_shift` | number | no | `3.0`; 0.1–30.0 |

Cross-field rules:

- `t2va` rejects both frame URLs and requires an explicit non-`auto` aspect ratio. The public ratios map to H3 dimensions as follows: `21:9` → `1792x768`, `16:9` → `1344x768`, `4:3` → `1024x768`, `1:1` → `768x768`, `3:4` → `768x1024`, and `9:16` → `768x1344`. The worker sends these explicit width and height values to vLLM.
- `fl2va` requires at least one frame URL and requires `aspect_ratio: "auto"`; geometry is derived from the frame, so width and height are omitted from the vLLM request.
- Unknown fields are rejected.
- Two FL2VA URLs are ordered as first frame, then last frame.

Input image safeguards reject credentials in URLs, non-HTTP(S) schemes, private/non-global DNS results or peers, unsafe redirect targets, more than three redirects, unsupported content types, invalid image bytes, images over `MAX_IMAGE_BYTES`, and images over `MAX_IMAGE_PIXELS`. Production fetches resolve each target, reject any non-public answer, connect to a validated IP while preserving the original HTTP Host and HTTPS TLS SNI, require the observed peer to match that IP, and repeat the process for every redirect.

### T2VA example

```json
{
  "input": {
    "task": "t2va",
    "prompt": "A cinematic aerial shot of ocean waves at golden hour, with natural ambient audio",
    "duration_seconds": 8.7,
    "aspect_ratio": "16:9",
    "seed": 42,
    "num_inference_steps": 50,
    "flow_shift": 12.0,
    "audio_flow_shift": 3.0
  }
}
```

### First-frame FL2VA example

```json
{
  "input": {
    "task": "fl2va",
    "prompt": "The camera slowly pushes forward as clouds drift across the mountain, with wind and birds in the native audio",
    "duration_seconds": 8.7,
    "aspect_ratio": "auto",
    "seed": 42,
    "first_frame_url": "https://your-public-host.example/first-frame.png"
  }
}
```

For last-frame-only conditioning, supply only `last_frame_url`. For first-and-last conditioning, supply both. Complete payloads are in `examples/`.

### Submit and poll

Long video generations should use Runpod's asynchronous API:

```bash
curl --request POST \
  --url "https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/run" \
  --header "Authorization: Bearer ${RUNPOD_API_KEY}" \
  --header "Content-Type: application/json" \
  --data @examples/t2va.json
```

The submission response contains a job ID. Poll it with:

```bash
curl --request GET \
  --url "https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/status/${JOB_ID}" \
  --header "Authorization: Bearer ${RUNPOD_API_KEY}"
```

`/runsync` is generally a poor fit because generation plus cold start can exceed a synchronous client's timeout.

### Successful worker output

Runpod places this object in its normal job `output` field:

```json
{
  "video_url": "https://ACCOUNT_ID.r2.cloudflarestorage.com/BUCKET/minimax-h3/JOB-UUID.mp4?...",
  "object_key": "minimax-h3/JOB-UUID.mp4",
  "task": "t2va",
  "model": "MiniMaxAI/MiniMax-H3",
  "duration_seconds": 8.7,
  "fps": 24,
  "native_audio": true,
  "aspect_ratio": "16:9",
  "seed": 42
}
```

`video_url` is a presigned URL, not a permanent public URL. Its lifetime is controlled by `PRESIGNED_URL_TTL_SECONDS`.

### Worker error output

Errors are intentionally sanitized. Possible `error` values are:

- `invalid_input` with structured Pydantic `details`
- `invalid_media`
- `generation_failed`
- `upstream_failed`
- `storage_failed`
- `internal_error`

Do not depend on internal exception text; it is deliberately not returned.

## Environment variables and secrets

Configure these in the Runpod endpoint's **Environment Variables** settings. Never commit values, bake them into the image, put them in a request body, or print them in logs.

### Required secrets

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Hugging Face token used only if the FL2VA model must be downloaded |
| `S3_ENDPOINT_URL` | R2 S3 endpoint, in the form `https://<ACCOUNT_ID>.r2.cloudflarestorage.com` |
| `S3_BUCKET` | R2 bucket name |
| `S3_ACCESS_KEY_ID` | R2 API-token Access Key ID |
| `S3_SECRET_ACCESS_KEY` | R2 API-token Secret Access Key |

Use a read-only or narrowly scoped Hugging Face token where possible. Give the R2 token access only to the output bucket and required object operations. `S3_ENDPOINT_URL` is operational configuration but should still not be hard-coded with account identifiers in public artifacts.

### Non-secret configuration

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_ID` | `MiniMaxAI/MiniMax-H3` | Hugging Face repository |
| `MODEL_ROOT` | `/runpod-volume/models/MiniMax-H3` | Persistent model root |
| `MODEL_DIR` | `/runpod-volume/models/MiniMax-H3/FL2VA` | FL2VA checkpoint directory |
| `PREPARE_MODEL` | `auto` | `auto`, `always`, or `never` |
| `MODEL_PREPARE_LOCK_TIMEOUT` | `14400` | Seconds to wait for another model preparer |
| `VLLM_HOST` | `127.0.0.1` | Internal vLLM bind host |
| `VLLM_PORT` | `8091` | Internal vLLM port |
| `VLLM_BASE_URL` | `http://127.0.0.1:8091` | Handler's vLLM URL |
| `VLLM_STARTUP_TIMEOUT` | `7200` | Model-server readiness timeout, seconds |
| `VLLM_TIMEOUT_SECONDS` | `1800` | Handler-to-vLLM generation timeout, seconds |
| `VLLM_OMNI_VIDEO_SYNC_TIMEOUT` | `1800` | vLLM synchronous video timeout, seconds |
| `VLLM_EXTRA_ARGS` | empty | Advanced vLLM flags; shell-split by the entrypoint |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU exposed to the single-GPU experiment |
| `DIFFUSION_ATTENTION_BACKEND` | `FLASH_ATTN` | vLLM diffusion attention backend |
| `S3_REGION` | `auto` | R2 S3 region |
| `S3_KEY_PREFIX` | `minimax-h3` | Output object prefix |
| `PRESIGNED_URL_TTL_SECONDS` | `86400` | Signed GET URL lifetime |
| `MAX_VIDEO_BYTES` | `1073741824` | Maximum accepted generated MP4 size |
| `MAX_IMAGE_BYTES` | `20971520` | Maximum input image download size |
| `MAX_IMAGE_PIXELS` | `50000000` | Maximum decoded input image pixels |
| `WORK_DIR` | `/tmp/minimax-h3-jobs` | Ephemeral per-job workspace parent |

The Docker image, entrypoint, and Python client all use port `8091` by default. If you override `VLLM_PORT`, set `VLLM_BASE_URL` to the matching local URL.

## Exact local test and build commands

Run these from the repository root. Tests do not download model weights or require a GPU.

### Linux, macOS, or Git Bash

```bash
cd /c/Users/FXDOVE/Desktop/minimax-h3-runpod
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
docker build --platform linux/amd64 -t minimax-h3-fl2va-runpod:local .
```

On native Linux or macOS, activate with `source .venv/bin/activate` instead.

### Windows PowerShell

```powershell
Set-Location C:\Users\FXDOVE\Desktop\minimax-h3-runpod
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
docker build --platform linux/amd64 -t minimax-h3-fl2va-runpod:local .
```

A complete local container run requires an NVIDIA GPU, NVIDIA Container Toolkit, a mounted model directory, and valid storage variables. It is experimental and mirrors the one-GPU configuration:

```bash
docker run --rm --gpus all \
  --env VLLM_BASE_URL=http://127.0.0.1:8091 \
  --env PREPARE_MODEL=never \
  --env S3_ENDPOINT_URL \
  --env S3_BUCKET \
  --env S3_ACCESS_KEY_ID \
  --env S3_SECRET_ACCESS_KEY \
  --volume /absolute/path/to/models:/runpod-volume/models \
  minimax-h3-fl2va-runpod:local
```

Do not pass `HF_TOKEN` when `PREPARE_MODEL=never` and a validated model is already mounted.

## Remote Runpod builder approach

The intended build path avoids requiring a local CUDA-capable build machine:

1. Push this repository to a private GitHub repository. Confirm no `.env`, token, model weight, output, or log is tracked.
2. In Runpod, open **Settings → Connections**, connect GitHub, and grant access only to the required repository.
3. Open **Serverless → New Endpoint → Import Git Repository**.
4. Select the repository and deployment branch. The Dockerfile path is `Dockerfile` at the repository root.
5. Choose a **queue-based** endpoint, configure the endpoint as described below, attach the AP-JP-1 network volume, and add secret environment variables.
6. Deploy. Runpod clones the repository, builds remotely, stores the image in its registry, tests it, and activates the endpoint.
7. Follow `Pending → Building → Uploading → Testing → Completed` in the endpoint's **Builds** tab. Inspect build logs on failure.
8. For updates, publish a new GitHub release; merely pushing a commit does not update deployed workers under this integration. Use the Builds menu to roll back if needed.

Builder limits matter: the overall operation is limited to 160 minutes, the Docker build to 30 minutes, and the image to 80 GB. GPU-dependent build steps and private base images are unsupported. This repository keeps weights out of the image and downloads them to a persistent volume at runtime/preparation time for that reason. Runpod-built images are for Runpod infrastructure.

If GitHub integration is unavailable, build a Linux AMD64 image in another remote builder, push a versioned immutable tag or digest to a registry, and configure Runpod from that image. Avoid `:latest`.

## AP-JP-1 volume and model preparation

A single attached network volume constrains Serverless workers to its data center. This plan intentionally uses **AP-JP-1** so model access remains in the intended deployment region, subject to the license and your legal authorization.

### Create and attach the volume

1. In Runpod, open **Storage → New Network Volume**.
2. Select data center `AP-JP-1`.
3. Choose a capacity large enough for the FL2VA checkpoint, download staging space, and future operational headroom. Verify the current repository size before choosing capacity; do not guess from parameter count alone.
4. Prefer High Performance storage if offered and justified by workload/cost; otherwise use the available tier.
5. Create the volume.
6. Open the endpoint and select **Manage → Edit Endpoint → Advanced → Network Volumes**.
7. Attach the AP-JP-1 volume and save. It appears inside workers at `/runpod-volume`.

Volumes can grow but cannot shrink and do not replicate automatically to another region. Multiple workers share the filesystem; concurrent writes require application coordination. The preparation script uses a lock directory, stages into a partial directory, validates required files and every indexed safetensors shard, then installs atomically. Generated videos are not written persistently to this volume.

### Prepare FL2VA once

The preferred production sequence is a temporary preparation run with one worker and `PREPARE_MODEL=always`, then normal operation with `PREPARE_MODEL=never`:

1. Attach the AP-JP-1 volume.
2. Add `HF_TOKEN` and the required R2 variables.
3. Set:

```text
MODEL_ROOT=/runpod-volume/models/MiniMax-H3
MODEL_DIR=/runpod-volume/models/MiniMax-H3/FL2VA
PREPARE_MODEL=always
VLLM_BASE_URL=http://127.0.0.1:8091
```

4. Start one worker and monitor logs. The script downloads only `FL2VA/**` from `MiniMaxAI/MiniMax-H3`.
5. Wait for `atomically installed validated FL2VA model` followed by `validated FL2VA model` on a subsequent start.
6. Change `PREPARE_MODEL=never` so production workers fail closed if the volume is missing or incomplete rather than attempting large concurrent downloads.
7. Remove `HF_TOKEN` from the endpoint after preparation if no automatic repair/download is desired.
8. Restart or roll the endpoint and submit a small authorized smoke test.

For recovery, set `PREPARE_MODEL=always` temporarily. An invalid prior directory is preserved with an `.invalid.<UTC timestamp>` suffix; inspect and delete it manually only after confirming the new checkpoint is valid and storage space is needed.

## H200 experimental caveat

The image is configured for **one GPU** with CPU offload and VAE tiling. A single H200 is an **experimental deployment target, not an upstream-supported capacity guarantee**.

The official MiniMax H3 SGLang example uses four GPUs with Ulysses degree 4, and H3 is a dense 33B-parameter model. The open release initially uses full attention. Although an H200 has substantial memory, this repository has not established that every 768p duration/aspect-ratio combination will fit, start, or complete reliably on one H200. CPU offload can also make startup and inference much slower. AP-JP-1 H200 capacity may be intermittent or absent.

Before production:

- Verify current H200 stock in AP-JP-1.
- Record cold-start time, peak GPU memory, host RAM, volume throughput, and generation latency for every allowed duration and aspect ratio.
- Test first-frame, last-frame, first-and-last-frame, and T2VA paths.
- Test repeated jobs and worker recycling, not only one successful render.
- Treat CUDA OOM, worker health failures, excessive startup, and unacceptable latency as failed qualification.
- Do not silently substitute a smaller GPU. Multi-GPU support would require deliberate changes to the hard-coded `--num-gpus 1`, tensor parallel, USP/ring, and VAE parallel settings; endpoint GPU count alone is insufficient.

## Recommended endpoint settings

Use these as a starting point, then tune from measured H200 results and cost limits:

| Setting | Recommendation |
|---|---|
| Endpoint type | **Queue** |
| Data center | Implicitly AP-JP-1 through the attached volume; avoid additional incompatible restrictions |
| GPU | H200, 1 GPU per worker, experimental and capacity-dependent |
| Active workers | `1` during validation or latency-sensitive production; `0` only if long cold starts are acceptable |
| Maximum workers | Start at `1`; raise only after confirming volume reads, R2 throughput, GPU supply, spend controls, and workload concurrency |
| Autoscaler | Queue delay; use a conservative target appropriate to measured generation time |
| Idle timeout | 300–900 seconds initially to avoid repeated model reloads during bursts |
| Execution timeout | At least 3600 seconds initially; must exceed measured worst-case render time |
| Job TTL | Longer than worst-case queue wait plus execution timeout; for example 7200 seconds during qualification |
| FlashBoot | Enable if available and validate that it materially improves this large-model workload |
| Network volume | Attach the AP-JP-1 model volume |
| CUDA compatibility | Allow the versions compatible with the pinned vLLM-Omni image; avoid needless narrowing that eliminates capacity |
| Environment | Set `VLLM_BASE_URL=http://127.0.0.1:8091` and all required storage variables |

An active worker avoids scale-to-zero cold start but bills while idle. Keep maximum workers and Runpod spend controls conservative until the model is qualified. Asynchronous result metadata is retained for a limited period, while the R2 object persists according to bucket lifecycle policy.

## Cold start behavior

Cold start includes worker allocation, image pull/unpack, volume attachment, model validation, loading the FL2VA transformer/text encoder/VAEs, CPU offload setup, CUDA initialization, and vLLM readiness. The handler does not start accepting jobs until `/health` succeeds. A missing model adds a very large Hugging Face download and should not be part of routine production cold start.

Mitigations:

- Pre-stage and validate the model on the AP-JP-1 volume.
- Use `PREPARE_MODEL=never` in steady state.
- Keep one active worker when latency matters.
- Enable FlashBoot and measure it.
- Use a longer idle timeout for bursty traffic.
- Keep the image versioned and avoid unnecessary dependency churn.
- Use async `/run` requests and set execution timeout and job TTL above observed worst cases.
- Monitor `/tmp/vllm.log` through Runpod worker logs during startup.

`VLLM_STARTUP_TIMEOUT=7200` allows slow initialization but does not imply a two-hour startup is acceptable. Establish an operational SLO and alert well below that limit.

## Troubleshooting

### Worker fails immediately with a missing environment variable

`S3_BUCKET`, `S3_ACCESS_KEY_ID`, and `S3_SECRET_ACCESS_KEY` are required at Python import time. Add them in endpoint environment settings. For R2, also set `S3_ENDPOINT_URL` and keep `S3_REGION=auto`.

### Handler reports `generation_failed` or cannot connect

Confirm this exact endpoint variable is present:

```text
VLLM_BASE_URL=http://127.0.0.1:8091
```

The entrypoint and Python client both default to port 8091. Inspect `/tmp/vllm.log` through worker logs and confirm `/health` became ready.

### Model is missing or incomplete

- Confirm the AP-JP-1 volume is attached and mounted at `/runpod-volume`.
- Confirm `MODEL_DIR=/runpod-volume/models/MiniMax-H3/FL2VA`.
- For authorized preparation, set `PREPARE_MODEL=always` and provide `HF_TOKEN`.
- For production, `PREPARE_MODEL=never` intentionally fails rather than downloading.
- Check volume capacity, staged `.FL2VA.partial.*` directories, `.prepare.lock`, and `.invalid.*` backups. Remove a stale lock only after proving no preparation process is active.

### Job remains `IN_QUEUE`

Check endpoint health and worker logs. Zero workers may indicate AP-JP-1/H200 capacity shortage. An unhealthy worker usually indicates image startup failure, missing configuration, model validation failure, CUDA incompatibility, OOM, or a crashing vLLM process. Do not assume every queued job is a GPU-capacity issue.

### CUDA out of memory or process termination

The single-H200 path is experimental. Reduce workload bounds only through a reviewed API/schema change; client-supplied values are already bounded. Check host RAM because CPU offload consumes it. If one H200 cannot qualify, redesign and test multi-GPU launch parameters rather than merely increasing Runpod's GPU count.

### `invalid_media`

Use a directly reachable public HTTP(S) URL returning exactly `image/jpeg`, `image/png`, or `image/webp`. Private addresses, credentials in URLs, unsafe redirects, mismatched content, oversized files, excessive pixels, and invalid image bytes are rejected. `example.com` URLs in examples are placeholders.

### `storage_failed`

Verify the R2 endpoint, bucket, Access Key ID, Secret Access Key, bucket permissions, and account egress/DNS. The worker uploads with content type `video/mp4` and signs a `get_object` URL using Signature V4. R2 presigned URLs use the S3 API domain, not a custom domain.

### Presigned URL expired

Fetch or copy the output before `PRESIGNED_URL_TTL_SECONDS` elapses, or generate a fresh signed URL from a trusted service using `object_key`. Do not make the whole bucket public merely to avoid expiration.

### Remote build fails

Inspect the Builds tab. Confirm the root `Dockerfile`, GitHub permissions, build duration, final image size, and public accessibility of the pinned base image. Model weights must not be downloaded during `docker build`, and the builder cannot use a GPU.

## License, territory, and safeguards

The controlling terms are the **MiniMax H3 Community License Agreement**, dated August 2, 2026, plus its Acceptable Use Policy. Review the current official text with counsel before deployment.

Key restrictions described by the official license include:

- The Applicable Territory is worldwide **excluding the United States, European Union, United Kingdom, and Republic of Korea**.
- The community license authorizes use, modification, distribution, display, outputs, and hosted services only in the Applicable Territory. Distribution is limited to recipients located there.
- Deployment in an excluded territory requires separate authorization from MiniMax. Use the official H3 license-request route; do not infer permission from model-file accessibility.
- Commercial products or services producing more than USD 20 million in annual revenue require prior written authorization. Commercial products/services must prominently display `MiniMax H3` in their UI.
- The Works, outputs, or results may not be used to improve another AI model except MiniMax H3 or its model derivatives.
- Publicly published generated content must clearly and prominently disclose AI generation.
- Distribution obligations include supplying the agreement, marking modified files, and, for non-hosted-service distribution, including the required `NOTICE` text from the license.

Before providing access, an operator must implement and continuously enforce safeguards at least as protective as the license and AUP. At minimum:

1. **Territorial gate:** verify deployment, storage, operators, users, downstream recipients, and output use are permitted; geofence excluded territories and block VPN/proxy circumvention where proportionate. Do not rely only on an AP-JP-1 server location.
2. **Separate authorization:** retain documented MiniMax authorization when any excluded-territory activity is contemplated, and encode its exact conditions into operations.
3. **Binding terms:** require users and recipients to accept enforceable terms covering prohibited uses, outputs, territorial rules, downstream sharing, and AI disclosure.
4. **Access controls:** authenticate users, apply least privilege, rate and spend limits, abuse detection, and prompt/input/output logging consistent with privacy law.
5. **Content and use controls:** prevent prohibited illegal, harmful, exploitative, deceptive, election-disinformation, malware, impersonation, high-risk decision, terrorism/extremism, discriminatory, military, and unlicensed professional uses identified by the AUP.
6. **No safety bypass:** do not disable or materially weaken safeguards, and test for circumvention periodically.
7. **Rights protection:** provide processes for intellectual-property, privacy, and other third-party-rights complaints.
8. **Reporting and response:** maintain an accessible reporting channel; promptly investigate good-faith reports; remove content, disable access, and suspend or terminate repeat violators where appropriate.
9. **Auditability:** retain authorization, acceptance, model/version, deployment region, safeguard tests, incidents, and remediation records under a defined retention policy.
10. **Output handling:** add clear AI-generated labeling to public content and preferably embed durable provenance metadata where practical.
11. **Distribution compliance:** preserve license/NOTICE requirements, mark modifications, and prevent unlicensed downstream redistribution of weights.
12. **Periodic review:** re-check the official license, AUP, sanctions/export rules, local law, model repository, and operational controls before upgrades and on a scheduled basis.

Technical controls in this repository—bounded inputs, SSRF defenses, sanitized errors, temporary-file cleanup, a private model volume, and scoped object storage—are only part of the required program. They do not establish territorial compliance or satisfy the full AUP by themselves.

## Official sources

- [MiniMax H3 official GitHub repository](https://github.com/MiniMax-AI/MiniMax-H3)
- [MiniMax H3 official Hugging Face model repository](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
- [MiniMax H3 license request for the USA, EU, UK, and South Korea](https://platform.minimax.io/h3-license)
- [vLLM-Omni supported models](https://docs.vllm.ai/projects/vllm-omni/en/latest/models/supported_models/)
- [vLLM-Omni Videos API](https://docs.vllm.ai/projects/vllm-omni/en/stable/serving/videos_api/)
- [Runpod: deploy workers directly from GitHub](https://docs.runpod.io/serverless/workers/github-integration)
- [Runpod: create a Serverless Dockerfile](https://docs.runpod.io/serverless/workers/create-dockerfile)
- [Runpod: deploy Serverless workers](https://docs.runpod.io/serverless/workers/deploy)
- [Runpod: endpoint configurations](https://docs.runpod.io/serverless/endpoints/endpoint-configurations)
- [Runpod: send endpoint requests](https://docs.runpod.io/serverless/endpoints/send-requests)
- [Runpod: network volumes](https://docs.runpod.io/storage/network-volumes)
- [Cloudflare R2: S3 API setup](https://developers.cloudflare.com/r2/get-started/s3/)
- [Cloudflare R2: presigned URLs](https://developers.cloudflare.com/r2/api/s3/presigned-urls/)
