# Pull Request: Chatterbox Audiobook – Full Feature Set & Enhancements

**Fork:** [AmiXDme/chatterbox-Audiobook](https://github.com/AmiXDme/chatterbox-Audiobook)  
**Target (upstream):** psdwizzard/chatterbox-Audiobook (or Resemble AI chatterbox base)  
**Purpose:** Submit all added features, fixes, and documentation for audiobook generation.

---

## Summary

This PR brings a complete audiobook-oriented fork with: **CPU-only execution**, **local model storage**, **watermark/tracking removal**, **volume normalization**, **return-pause system**, **multilingual TTS support**, **voice library enhancements**, **batch/text-queue processing**, **stability fixes**, and full documentation.

---

## 1. Repository & File Overview

### 1.1 Root Structure

| File / Folder | Purpose |
|---------------|--------|
| `gradio_tts_app_audiobook.py` | Main Gradio UI: TTS, VC, Voice Library, audiobook creation, cleanup |
| `gradio_tts_app_audiobook_with_batch.py` | Variant with batch/text-queue processing |
| `simple_batch_demo.py` | Minimal batch demo script |
| `launch_audiobook.bat` | Primary launcher (venv, CPU-only, local app) |
| `launch_local.bat` | Local-only launch |
| `launch_network.bat` | Network-accessible launch |
| `launch_huggingface.bat` | Hugging Face Spaces style launch |
| `install-audiobook.bat` | One-click install (venv + deps) |
| `update.bat` | Update helper |
| `launchers/` | Python launchers (local + network) |
| `src/audiobook/` | Audiobook-specific modules (voice, processing, audio, config) |
| `src/chatterbox/` | Core TTS/VC (tts, vc, mtl_tts) + models |
| `voice_library/` | Per-voice folders: `config.json` + reference audio |
| `requirements.txt` | CPU-only deps (torch/torchaudio without CUDA) |
| `pyproject.toml` | Package definition |
| `README.md` | User-facing quick start, features, workflows |
| `EDITED.md` | Changelog: watermark removal, local models, CPU-only |
| `AUDIOBOOK_FEATURES.md` | Voice library & character management |
| `PAUSE_FEATURE_DOCUMENTATION.md` | Return-pause system (0.1 s per `\n`) |
| `LANGUAGE_FEATURE_STATUS.md` | Multilingual TTS (23 langs) setup/status |
| `VOICE_LIBRARY_ENHANCEMENT_COMPLETE.md` | Min-P, Top-P, Repetition Penalty in Voice Library |
| `STABILITY_FIX.md` | Gradio launch, Llama attn, venv, warning filters |
| `MANUAL_INSTALL.md` | Manual install and CPU-only notes |
| `Multi-sample - System_prompt.md` | Multi-sample / system prompt notes |
| `use this for vc to vc/` | VC-to-VC example/gradio scripts |
| `models/` | Local model cache (ve, t3, s3gen, tokenizer, etc.) – not in git |

### 1.2 Source Layout

```
src/
├── audiobook/
│   ├── __init__.py
│   ├── audio_processing.py   # Volume norm, cleanup, silence
│   ├── config.py             # App/config loading
│   ├── language_config.py    # 23-language support (MTL)
│   ├── models.py             # Data/models for UI
│   ├── processing.py         # Chunking, multi-voice parse, pause processing
│   ├── project_management.py # Audiobook project save/load
│   └── voice_management.py   # Voice CRUD, library, get_voice_choices
├── chatterbox/
│   ├── __init__.py
│   ├── tts.py                # ChatterboxTTS (English), CPU, local models, no watermark
│   ├── vc.py                 # ChatterboxVC, CPU, local models, no watermark
│   ├── mtl_tts.py            # ChatterboxMultilingualTTS (23 languages)
│   └── models/               # s3gen, t3, tokenizers, voice_encoder
└── chatterbox_tts.egg-info/
```

---

## 2. Feature & Code Summary

### 2.1 Security & Privacy (EDITED.md)

- **Watermarking removed:** All `perth` / `PerthImplicitWatermarker` and `apply_watermark()` usage removed from `src/chatterbox/tts.py` and `src/chatterbox/vc.py`. Dependency `resemble-perth` removed from `requirements.txt` and `pyproject.toml`.
- **Local model storage:** All `hf_hub_download` (and similar) use `cache_dir="models"` so everything lives under project `models/`. No `.cache` or user dirs.
- **CPU-only:** `CUDA_VISIBLE_DEVICES=""` and `DEVICE = "cpu"` everywhere; no `.cuda()` / GPU logic; `launch_audiobook.bat` sets `set CUDA_VISIBLE_DEVICES=`. Requirements use `torch==2.4.1` and `torchaudio==2.4.1` (no +cu121).

### 2.2 Volume Normalization (README, AUDIOBOOK_FEATURES, Voice Library)

- Presets: Audiobook (-18 dB), Podcast (-16 dB), Broadcast (-23 dB), etc.
- Per-voice target level; retroactive normalization; multi-voice batch.
- Uses librosa/scipy/soundfile when available; optional deps handled gracefully in `gradio_tts_app_audiobook.py`.

### 2.3 Return Pause System (PAUSE_FEATURE_DOCUMENTATION.md)

- Each line break (`\n`) adds 0.1 s silence.
- Applied in single-voice, multi-voice, and batch flows.
- Implemented in `src/audiobook/processing.py` (e.g. `process_text_for_pauses`, silence creation) and wired in the main app.

### 2.4 Voice Library & Advanced TTS Params (VOICE_LIBRARY_ENHANCEMENT_COMPLETE.md)

- Voice profiles store: exaggeration, CFG/pace, temperature, **Min-P**, **Top-P**, **Repetition Penalty** (v2.1).
- `voice_management.py`: save/load profile with new fields; backward compatible.
- Main app: Voice Library tab exposes sliders and passes these into `generate()` / `generate_with_retry()`.

### 2.5 Multilingual TTS (LANGUAGE_FEATURE_STATUS.md)

- `src/chatterbox/mtl_tts.py`: `ChatterboxMultilingualTTS` (23 languages).
- `src/audiobook/language_config.py`: language list, names, default text, helpers.
- Main app: optional language dropdown; falls back to English-only if MTL not available. Model loading prefers MTL when present.

### 2.6 Batch / Text Queuing

- `gradio_tts_app_audiobook_with_batch.py`: batch upload and sequential processing of multiple text files.
- Chunk-based TTS in main app for long text; progress and queue behavior documented in README.

### 2.7 Stability & Launch (STABILITY_FIX.md)

- **Gradio:** `launchers/launch_local_app.py` uses `server_name="127.0.0.1"`, `server_port=7860` so localhost works reliably.
- **Venv:** `launch_audiobook.bat` uses `venv\Scripts\activate` and runs `python launchers\launch_local_app.py` so the correct env is used.
- **Llama/transformers:** `attn_implementation="eager"` wrapped in try/except for older transformers; `past_key_values` and `output_attentions` adjusted to reduce deprecation/future warnings in `src/chatterbox/tts.py`.

### 2.8 VC-to-VC

- Voice conversion in main app; `use this for vc to vc/` contains example scripts and Gradio VC app for reference.

### 2.9 Audio Quality

- README documents improved P-top and minimum P usage for more natural speech; existing projects and voices remain compatible.

---

## 3. Dependencies (requirements.txt / pyproject.toml)

- **torch==2.4.1**, **torchaudio==2.4.1** (CPU-only; no CUDA index).
- Core: numpy, resampy, librosa, s3tokenizer, tokenizers, transformers, diffusers, omegaconf, conformer, spacy, pydantic.
- **gradio** for UI.
- No `resemble-perth`; no CUDA-only packages.

---

## 4. Documentation Files Included

- **README.md** – Quick start, features, volume guide, workflows, technical requirements (CPU-only, offline), known issues.
- **EDITED.md** – What was changed (watermark, models, CPU, requirements, stability).
- **AUDIOBOOK_FEATURES.md** – Voice library and character workflow.
- **PAUSE_FEATURE_DOCUMENTATION.md** – Return-pause behavior and examples.
- **LANGUAGE_FEATURE_STATUS.md** – Multilingual setup and remaining manual steps (if any).
- **VOICE_LIBRARY_ENHANCEMENT_COMPLETE.md** – Advanced params in Voice Library.
- **STABILITY_FIX.md** – Launch and inference fixes.
- **MANUAL_INSTALL.md** – Manual install and CPU-only instructions.

---

## 5. What to Include in the PR (Checklist)

- [ ] All changes under `src/audiobook/` (new module).
- [ ] All changes under `src/chatterbox/` (tts.py, vc.py, mtl_tts.py, and any model/config tweaks).
- [ ] `gradio_tts_app_audiobook.py` and `gradio_tts_app_audiobook_with_batch.py`.
- [ ] `launchers/launch_local_app.py` and `launchers/launch_network_app.py`.
- [ ] Batch files: `launch_audiobook.bat`, `launch_local.bat`, `launch_network.bat`, `launch_huggingface.bat`, `install-audiobook.bat`, `update.bat`.
- [ ] `requirements.txt` and `pyproject.toml` (no perth; CPU-only torch).
- [ ] `README.md` and all `*.md` docs listed above.
- [ ] `simple_batch_demo.py` if desired for batch demo.
- [ ] `use this for vc to vc/` if you want to ship example VC scripts.
- [ ] Do **not** include: `venv/`, `models/`, `__pycache__/`, `.gradio/`, `voice_library/` (user data), `a.exe`, or other binaries. Use `.gitignore` to exclude them.

---

## 6. How to Open the Pull Request

1. **Ensure origin points to your fork (Audiobook repo):**
   ```bash
   git remote -v
   # If origin is chatterbox (not Audiobook), add or fix:
   git remote set-url origin https://github.com/AmiXDme/chatterbox-Audiobook.git
   ```

2. **Create a branch and commit everything you want in the PR:**
   ```bash
   git checkout -b pr-audiobook-full-features
   git add .
   # Unstage things that must not be in the repo (venv, models, etc.)
   git reset HEAD venv/ models/ __pycache__/ .gradio/ voice_library/ a.exe 2>nul
   git status
   git add -A
   git commit -m "Audiobook: full feature set - CPU-only, local models, no watermark, volume norm, pause system, multilingual, voice library, batch, stability fixes"
   ```

3. **Push and open PR:**
   ```bash
   git push -u origin pr-audiobook-full-features
   ```
   Then on GitHub: **AmiXDme/chatterbox-Audiobook** → **Pull requests** → **New pull request**.  
   Choose **base:** upstream repo (e.g. `psdwizzard/chatterbox-Audiobook` or the one you forked from) and **compare:** `pr-audiobook-full-features`.  
   Use the summary and checklist above as the PR description.

---

## 7. One-Paragraph PR Description (Copy-Paste)

**Title:** `Audiobook: full feature set – CPU-only, local models, no watermark, volume norm, pause system, multilingual, voice library, batch, stability`

This PR adds a complete audiobook-oriented workflow: CPU-only execution and local `models/` storage; removal of watermarking/tracking and CUDA dependency; professional volume normalization and presets; return-pause system (0.1 s per line break); Voice Library with Min-P/Top-P/Repetition Penalty; optional multilingual TTS (23 languages); batch/text-queue processing; and stability fixes for Gradio launch and Llama/transformers. New module `src/audiobook/` handles voice management, processing, audio, and config. All changes are documented in README, EDITED.md, and feature-specific docs. Ready for review and merge into upstream Audiobook repo.

---

*End of PULL_REQUEST.md*
