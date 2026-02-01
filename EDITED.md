# Chatterbox-Audiobook: Detailed Edit Log

This document summarizes all major code and documentation changes made to achieve the following goals:
- Remove watermarking, tracking, and audio fingerprinting logic
- Ensure all models are stored locally in `models/`
- Force CPU-only execution (no CUDA/GPU)
- Make the project virtual environment ready and fully offline-capable

---

## 1. Watermarking & Tracking Removal

- **Removed all PerTh watermarking logic:**
  - Deleted all usage of `perth.PerthImplicitWatermarker()` and `.apply_watermark()` in:
    - [`src/chatterbox/tts.py`](src/chatterbox/tts.py)
    - [`src/chatterbox/vc.py`](src/chatterbox/vc.py)
  - Removed `import perth` from both files.
- **Removed watermarking dependency:**
  - Deleted `resemble-perth==1.0.1` from `requirements.txt` and `pyproject.toml`.
  - Removed `Requires-Dist: resemble-perth==1.0.1` and the watermarking section from `src/chatterbox_tts.egg-info/PKG-INFO`.
- **Removed all documentation references to watermarking:**
  - Deleted any mention of watermarking from `README.md` and `PKG-INFO`.

---

## 2. Local Model Storage

- **Patched all model download logic to use a local `models/` directory:**
  - All `hf_hub_download` calls in `src/chatterbox/tts.py` and `src/chatterbox/vc.py` now use `cache_dir="models"`.
  - No models are stored in `.cache`, user, or system folders.
- **Documented the model storage location:**
  - Added a section to `README.md` showing the `models/` directory structure and explaining offline/local behavior.

---

## 3. CPU-Only Execution

- **Disabled all CUDA/GPU logic:**
  - Set `os.environ["CUDA_VISIBLE_DEVICES"] = ""` at the top of `gradio_tts_app_audiobook.py`.
  - Added `set CUDA_VISIBLE_DEVICES=` to `launch_local.bat`.
  - Set `DEVICE = "cpu"` everywhere in the codebase.
  - Removed all `.cuda()`, `.to("cuda")`, and GPU fallback logic.
  - Replaced all GPU memory management functions (e.g., `clear_gpu_memory`, `torch.cuda.*`) with no-ops.
- **Updated requirements for CPU-only:**
  - Changed `torch==2.4.1+cu121` and `torchaudio==2.4.1+cu121` to `torch==2.4.1` and `torchaudio==2.4.1` in `requirements.txt` and `pyproject.toml`.
  - Removed `torchvision` and any CUDA-specific index URLs.

---

## 4. Virtual Environment & Offline Usage

- **Added a clear install and run guide to `README.md`:**
  - Step-by-step instructions for creating a virtual environment, installing dependencies, and running the app.
  - Explained that after initial model download, the app works fully offline.
- **Ensured all dependencies are compatible with CPU-only and offline use.**

---

## 5. Other Cleanups

- **Clarified the difference between application entry points and backend modules:**
  - `gradio_tts_app_audiobook.py`: Main web UI for TTS/VC/audiobook creation.
  - `src/chatterbox/tts.py`: Backend TTS engine (Python API).
  - `src/chatterbox/vc.py`: Backend VC engine (Python API).

---

## 6. Stability & Launch Fixes (Latest)

- **Fixed Gradio Launch Error**:
  - Found and fixed "localhost not accessible" error by binding to `0.0.0.0`.
  - Updated `launchers/launch_local_app.py` for reliable Windows launch.
- **Model Inference Optimization**:
  - Resolved `LlamaModel` attention warnings by forcing `attn_implementation="eager"`.
  - Fixed `past_key_values` deprecation warnings for cleaner console output.
  - Disabled extraneous `output_attentions` overhead while preserving alignment analysis.

---

## Summary Table

| Area                | What Was Changed                                                                 |
|---------------------|----------------------------------------------------------------------------------|
| Watermarking        | All code, dependencies, and docs removed                                         |
| Model Storage       | All models now in `models/` (local, portable, offline)                           |
| CPU-Only            | No CUDA/GPU logic, all device selection forced to CPU                            |
| Requirements        | CPU-only torch/torchaudio, no CUDA, no GPU-only packages                         |
| Stability Fixes     | Fixed Gradio launch, fixed Llama warnings, cleaned sampling logs                 |
| Documentation       | Updated install/run guide, model storage, and feature explanations               |

---

**All changes are now complete. The project is watermark-free, CPU-only, stable, and ready for offline use.**