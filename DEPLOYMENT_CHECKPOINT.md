# MiniMax H3 deployment checkpoint

Updated: 2026-08-14

- Local project: `C:\Users\FXDOVE\Desktop\minimax-h3-runpod`
- Corrected source is uncommitted.
- Validation: 53 pytest tests passed; Ruff passed; pip check passed; shell syntax and git diff checks passed.
- Existing builder pod: `v3n3se1f5oymuj` (`minimax-h3-image-builder`), currently stopped/unavailable at last check.
- Model network volume: `gnsvh0dehi` (`minimax-h3-models`, AP-JP-1, 200 GB); contents not yet verified.
- No verified MiniMax image digest yet.
- No MiniMax Serverless endpoint yet.
- Next step: obtain a builder, build/test and push a versioned linux/amd64 image, verify its digest, then validate/populate the model volume and deploy one H200 worker.
- Safety: at battery <=9%, stop running pods and scale any MiniMax endpoint to zero workers; do not delete resources.
