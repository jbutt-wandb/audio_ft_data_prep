# TTS Finetuning with Qwen3 - Dataset Preparation

Tooling for turning a single long-form audio recording into a Qwen3-TTS fine-tuning dataset and publishing it as a versioned [W&B Artifact](https://docs.wandb.ai/guides/artifacts/).

Companion repo to [jbutt_wandb/audio_ft](https://github.com/jbutt_wandb/audio_ft), which consumes the artifact produced here and runs the fine-tune.

## Pipeline

```
input wav  ──►  split_audio.ipynb  ──►  prepare_data.py  ──►  wandb_publish_dataset.ipynb
                  (clips + JSONL)        (+ audio_codes)        (W&B Artifact)
```

### 1. Slice the source audio — `split_audio.ipynb`

Takes a long recording (e.g. a ~60 min lecture at `audio/input/*.wav`) and turns it into a JSONL of short, transcribed clips:

1. **Mix to mono** and read the source file with `soundfile`.
2. **Detect silence-based cut points** by computing smoothed RMS over short frames and keeping silent runs above a minimum duration as candidate cuts.
3. **Plan jittered clip windows** between `min_duration` and `max_duration` (default 3–10s) and subsample down to `target_clips` (default 128).
4. **Cut and save** each clip to `audio/clips/clip_XXXX.wav`.
5. **Transcribe in batches** with `openai/whisper-small`, caching results to `audio/transcripts.json` so notebook re-runs skip the forward pass. Drops clips with fewer than 3 transcribed words.
6. **Assemble `audio/train_raw.jsonl`** with `{audio, text, ref_audio}` rows matching the [Qwen3-TTS fine-tuning schema](https://github.com/QwenLM/Qwen3-TTS). The first clip is held out as the shared `ref_audio` for speaker conditioning and is *not* itself a training row.

### 2. Encode audio codes — `prepare_data.py`

Reads `train_raw.jsonl`, batches the audio paths through `Qwen3TTSTokenizer` (12 Hz), and writes a new JSONL with an extra `audio_codes` field per row — the discrete tokens the model is trained to predict. Supports CUDA (cuda:0) or MPS (mps).

```bash
uv run prepare_data.py \
    --device "mps" \
    --input_jsonl "audio/train_raw.jsonl" \
    --output_jsonl "audio/train_with_codes.jsonl"
```

Use `--device "cuda:0"` on a GPU box. The default tokenizer is `Qwen/Qwen3-TTS-Tokenizer-12Hz` and can be overridden with `--tokenizer_model_path`.

### 3. Publish to W&B — `wandb_publish_dataset.ipynb`

Logs `train_raw.jsonl`, `train_with_codes.jsonl`, and the full `audio/clips/` directory as a single `type="dataset"` Artifact at `$WANDB_ENTITY/$WANDB_PROJECT/rupert_sheldrake_tts_dataset`. Paths inside the artifact are stored relative to the project root so the JSONL references resolve on re-download. The notebook then re-downloads the artifact into a temp dir and runs round-trip checks (row count, file presence, sha256 spot-checks).

Downstream (in `audio_ft`):

```python
import wandb
art = wandb.use_artifact("wandb-smle/jb_qwen_tts/rupert_sheldrake_tts_dataset:latest")
root = art.download()
```

## Setup

```bash
uv sync
cp .env_example .env  # then fill in WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT, HUGGINGFACEHUB_API_TOKEN
```

Drop a source recording at `audio/input/<name>.wav`, then run the notebooks/script in the order shown above.
