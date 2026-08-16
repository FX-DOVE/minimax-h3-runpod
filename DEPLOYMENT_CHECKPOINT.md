# MiniMax H3 deployment checkpoint

Updated: 2026-08-14

- Local project: `C:\Users\FXDOVE\Desktop\minimax-h3-runpod`
- Corrected source is uncommitted.
- Validation: 53 pytest tests passed; Ruff passed; pip check passed; shell syntax and git diff checks passed.
- # Deployment Checkpoint: MiniMax-H3 FL2VA Runpod Deployment

- **Endpoint ID**: `bmbd68mzvu49er`
- **Endpoint Name**: `MiniMax-H3 FL2VA Video API`
- **GitHub Repository**: `https://github.com/FX-DOVE/minimax-h3-runpod.git`
- **Network Volume**: `gnsvh0dehi` (`minimax-h3-models`, 200 GB, `AP-JP-1`)
- **GPU Pools**: `HOPPER_141` (NVIDIA H200 SXM 141GB) & `ADA_80_PRO` (NVIDIA H100 SXM 80GB)
- **Data Center**: `AP-JP-1`
- **Autoscaling**: `min: 0`, `max: 2`, `idleTimeout: 5s`
- **Endpoint Request URLs**:
  - `run`: `https://api.runpod.ai/v2/bmbd68mzvu49er/run`
  - `runsync`: `https://api.runpod.ai/v2/bmbd68mzvu49er/runsync`
  - `status`: `https://api.runpod.ai/v2/bmbd68mzvu49er/status/{job_id}`
  - `health`: `https://api.runpod.ai/v2/bmbd68mzvu49er/health`
- **Environment Variables**:
  - `VLLM_BASE_URL`: `http://127.0.0.1:8091`
  - `R2_ENDPOINT_URL`: `https://5e3ffff9e6e200b628fd7e28fad77a07.r2.cloudflarestorage.com`
  - `R2_BUCKET`: `cineforge`
  - `R2_ACCESS_KEY_ID`: `{{ RUNPOD_SECRET_ltx25_r2_access_key_id }}`
  - `R2_SECRET_ACCESS_KEY`: `{{ RUNPOD_SECRET_ltx25_r2_secret_access_key }}`
  - `R2_PRESIGN_TTL_SECONDS`: `86400`
  - `S3_ENDPOINT_URL`: `https://5e3ffff9e6e200b628fd7e28fad77a07.r2.cloudflarestorage.com`
  - `S3_BUCKET`: `cineforge`
  - `S3_ACCESS_KEY_ID`: `{{ RUNPOD_SECRET_ltx25_r2_access_key_id }}`
  - `S3_SECRET_ACCESS_KEY`: `{{ RUNPOD_SECRET_ltx25_r2_secret_access_key }}`
  - `IMAGE_MAX_BYTES`: `20971520`
  - `IMAGE_MAX_PIXELS`: `40000000`
  - `IMAGE_MAX_REDIRECTS`: `3`
  - `IMAGE_TIMEOUT_SECONDS`: `20`
  - `OUTPUT_MAX_BYTES`: `524288000`
  - `PROMPT_MAX_CHARS`: `6000`
  - `MODEL_DIR`: `/runpod-volume/models/MiniMax-H3/FL2VA`
  - `MODEL_ROOT`: `/runpod-volume/models/MiniMax-H3`
  - `PREPARE_MODEL`: `auto`
- Next step: obtain a builder, build/test and push a versioned linux/amd64 image, verify its digest, then validate/populate the model volume and deploy one H200 worker.
- Safety: at battery <=9%, stop running pods and scale any MiniMax endpoint to zero workers; do not delete resources.
