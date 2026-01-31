from pathlib import Path

import librosa
import torch
from datetime import datetime, timedelta
import time
from threading import Thread
from tqdm import tqdm
from safetensors.torch import load_file
# removed hf_hub_download import; loading local checkpoints only

from .models.s3tokenizer import S3_SR
from .models.s3gen import S3GEN_SR, S3Gen


REPO_ID = "ResembleAI/chatterbox"


class ChatterboxVC:
    ENC_COND_LEN = 6 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR

    def __init__(
        self,
        s3gen: S3Gen,
        device: str,
        ref_dict: dict=None,
    ):
        self.sr = S3GEN_SR
        self.s3gen = s3gen
        self.device = device
        # Estimated real-time factor (processing seconds per 1s of audio)
        # Initialized conservatively for CPU and refined after each run
        self.estimated_rtf = 3.0
        if ref_dict is None:
            self.ref_dict = None
        else:
            self.ref_dict = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in ref_dict.items()
            }

    @classmethod
    def from_local(cls, ckpt_dir, device) -> 'ChatterboxVC':
        ckpt_dir = Path(ckpt_dir)
        # Map model checkpoint loading to specified device
        map_location = torch.device(device)
        ref_dict = None
        if (builtin_voice := ckpt_dir / "conds.pt").exists():
            states = torch.load(builtin_voice, map_location=map_location)
            ref_dict = states['gen']

        s3gen = S3Gen()
        # Load s3gen checkpoint: prefer .safetensors, then .pt
        safe_file = ckpt_dir / "s3gen.safetensors"
        pt_file = ckpt_dir / "s3gen.pt"
        if safe_file.is_file():
            state_dict = load_file(safe_file)
        elif pt_file.is_file():
            state_dict = torch.load(pt_file, map_location=map_location)
        else:
            raise FileNotFoundError(f"No s3gen checkpoint found in {ckpt_dir}")
        try:
            s3gen.load_state_dict(state_dict)
        except RuntimeError:
            s3gen.load_state_dict(state_dict, strict=False)
        s3gen.to(device).eval()

        return cls(s3gen, device, ref_dict=ref_dict)

    @classmethod
    def from_pretrained(cls, device) -> 'ChatterboxVC':
        # Load local model checkpoints only (no downloads)
        models_root = Path.cwd() / "models"
        if not models_root.exists():
            raise FileNotFoundError(f"Models directory not found at {models_root}")
        # Recursively search for checkpoint dirs
        for ckpt_dir in models_root.rglob("*"):
            if ckpt_dir.is_dir():
                cond_file = ckpt_dir / "conds.pt"
                s3gen_file_pt = ckpt_dir / "s3gen.pt"
                s3gen_file_safe = ckpt_dir / "s3gen.safetensors"
                if cond_file.is_file() and (s3gen_file_pt.is_file() or s3gen_file_safe.is_file()):
                    return cls.from_local(ckpt_dir, device)
        # Also check root folder
        cond_root = models_root / "conds.pt"
        s3gen_root_pt = models_root / "s3gen.pt"
        s3gen_root_safe = models_root / "s3gen.safetensors"
        if cond_root.is_file() and (s3gen_root_pt.is_file() or s3gen_root_safe.is_file()):
            return cls.from_local(models_root, device)
        # No local checkpoints found
        raise FileNotFoundError(f"Checkpoint files 's3gen.(pt|safetensors)' and 'conds.pt' not found in {models_root}")

    def set_target_voice(self, wav_fpath):
        ## Load reference wav
        s3gen_ref_wav, _sr = librosa.load(wav_fpath, sr=S3GEN_SR)

        s3gen_ref_wav = s3gen_ref_wav[:self.DEC_COND_LEN]
        self.ref_dict = self.s3gen.embed_ref(s3gen_ref_wav, S3GEN_SR, device=self.device)

    def generate(
        self,
        audio,
        target_voice_path=None,
    ):
        print(f"[VC] generate() called with audio={audio}, target_voice_path={target_voice_path}")
        # Estimate input audio duration and predicted completion time
        try:
            duration = librosa.get_duration(filename=audio, sr=S3_SR)
            estimated_seconds = max(duration * self.estimated_rtf, 1.0)
            estimated_end = datetime.now() + timedelta(seconds=estimated_seconds)
            print(
                f"[VC] Input duration: {duration:.2f}s; est. processing: {estimated_seconds:.2f}s (RTF≈{self.estimated_rtf:.2f}x); ETA {estimated_end.strftime('%I:%M:%S %p')}"
            )
        except Exception as e:
            print(f"[VC] Could not estimate completion time: {e}")
        if target_voice_path:
            self.set_target_voice(target_voice_path)
        else:
            assert self.ref_dict is not None, "Please `prepare_conditionals` first or specify `target_voice_path`"

        # Prepare tokens for inference
        audio_16, _ = librosa.load(audio, sr=S3_SR)
        audio_16 = torch.from_numpy(audio_16).float().to(self.device)[None, ]
        s3_tokens, _ = self.s3gen.tokenizer(audio_16)

        # Progress bar for inference based on estimated processing seconds
        steps = max(int(estimated_seconds), 1)
        print(f"[VC] Converting voice (estimated processing: {steps}s)")
        result = {}
        def _inference():
            with torch.inference_mode():
                result['wav'], _ = self.s3gen.inference(
                    speech_tokens=s3_tokens,
                    ref_dict=self.ref_dict,
                )
        inference_thread = Thread(target=_inference)
        inference_thread.start()
        start_time = time.time()
        # Switch to percent-based progress to avoid confusing total extensions
        pbar = tqdm(total=100, desc="[VC] Progress", unit="%", dynamic_ncols=True)
        # Update progress bar with a dynamic tail so it keeps moving even if
        # the run exceeds the initial estimate. Percent is monotonic and capped at 99%.
        dynamic_tail = max(5.0, estimated_seconds * 0.2)
        while inference_thread.is_alive():
            time.sleep(0.5)
            elapsed = time.time() - start_time
            dynamic_total = max(estimated_seconds, elapsed + dynamic_tail)
            pct = 0 if dynamic_total <= 0 else min(int((elapsed / dynamic_total) * 100), 99)
            if pct < pbar.n:
                pct = pbar.n
            if pct > pbar.n:
                pbar.update(pct - pbar.n)
        inference_thread.join()
        # Ensure progress bar reaches 100%
        if pbar.n < pbar.total:
            pbar.update(pbar.total - pbar.n)
        pbar.close()
        wav = result['wav'].squeeze(0).detach().cpu().numpy()
        total_time = max(time.time() - start_time, 1e-6)
        # Update estimated RTF with exponential moving average for future runs
        # Clamp to a reasonable range to avoid wild swings on very short clips
        actual_rtf = total_time / max(duration, 1e-6)
        actual_rtf = max(0.5, min(actual_rtf, 20.0))
        self.estimated_rtf = 0.7 * self.estimated_rtf + 0.3 * actual_rtf
        print(
            f"[VC] generate() completed in {total_time:.2f}s (RTF={actual_rtf:.2f}x → EMA {self.estimated_rtf:.2f}x), output waveform shape={wav.shape}, sample rate={self.sr}"
        )
        return torch.from_numpy(wav).unsqueeze(0)
