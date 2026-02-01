from pathlib import Path

import librosa
import torch
from gradio import Button, File, Interface, Audio

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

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
        
        # Always load to CPU first for non-CUDA devices to handle CUDA-saved models
        if device in ["cpu", "mps"]:
            map_location = torch.device('cpu')
        else:
            map_location = None
            
        ref_dict = None
        if (builtin_voice := ckpt_dir / "conds.pt").exists():
            states = torch.load(builtin_voice, map_location=map_location)
            ref_dict = states['gen']

        s3gen = S3Gen()
        s3gen.load_state_dict(
            load_file(ckpt_dir / "s3gen.safetensors"), strict=False
        )
        s3gen.to(device).eval()

        return cls(s3gen, device, ref_dict=ref_dict)

    @classmethod
    def from_pretrained(cls, device="cpu") -> 'ChatterboxVC':
        # Ensure device is always CPU
        device = "cpu"

        # Define a local directory for models
        local_model_dir = Path("./chatterbox_models")
        local_model_dir.mkdir(parents=True, exist_ok=True)

        for fpath in ["s3gen.safetensors", "conds.pt"]:
            hf_hub_download(repo_id=REPO_ID, filename=fpath, cache_dir=local_model_dir)

        return cls.from_local(local_model_dir, device)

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
        if target_voice_path:
            self.set_target_voice(target_voice_path)
        else:
            assert self.ref_dict is not None, "Please `prepare_conditionals` first or specify `target_voice_path`"

        with torch.inference_mode():
            audio_16, _ = librosa.load(audio, sr=S3_SR)
            audio_16 = torch.from_numpy(audio_16).float().to(self.device)[None, ]

            s3_tokens, _ = self.s3gen.tokenizer(audio_16)
            wav, _ = self.s3gen.inference(
                speech_tokens=s3_tokens,
                ref_dict=self.ref_dict,
            )
            wav = wav.squeeze(0).detach().cpu().numpy()

        return torch.from_numpy(wav).unsqueeze(0)

    def add_download_button(self):
        """Add a download button for converted audio."""
        self.download_button = Button("📥 Download Converted Audio", variant="primary", size="lg", interactive=True)
        self.download_button.click(self.download_converted_audio)

    def download_converted_audio(self):
        """Logic to download the converted audio file."""
        # Assuming the converted audio is saved as 'converted_audio.wav'
        converted_audio_path = Path("converted_audio.wav")
        if converted_audio_path.exists():
            return str(converted_audio_path)
        else:
            return None

# Adding the download button to the Gradio interface
vc_instance = ChatterboxVC.from_pretrained()
vc_instance.add_download_button()

# Ensure the download button is properly integrated into the Gradio interface
interface = Interface(
    fn=vc_instance.generate,
    inputs=[Audio(label="Input Audio"), File(label="Target Voice")],
    outputs=[Audio(label="Converted Audio"), vc_instance.download_button],
    live=True
)

# Launch the interface
interface.launch()