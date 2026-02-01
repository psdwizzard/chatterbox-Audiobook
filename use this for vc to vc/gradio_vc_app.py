import torch
import gradio as gr
from chatterbox.vc import ChatterboxVC
from pathlib import Path

# Load saved voice profiles
voice_library_dir = Path.cwd() / "voice_library"
voice_dirs = [p.name for p in voice_library_dir.iterdir() if p.is_dir()]
voice_choices = ["Manual Input"] + voice_dirs
from pathlib import Path

# Load saved voice profiles
voice_library_dir = Path.cwd() / "voice_library"
voice_dirs = [p.name for p in voice_library_dir.iterdir() if p.is_dir()]
voice_choices = ["Manual Input"] + voice_dirs


DEVICE = "cpu"  # Force CPU-only


model = ChatterboxVC.from_pretrained(DEVICE)
def generate(audio, saved_voice, target_voice_path):
    # Determine reference voice path
    if saved_voice != "Manual Input":
        ref_path = voice_library_dir / saved_voice / "reference.MP3"
        target = str(ref_path)
    else:
        target = target_voice_path
    # Perform conversion
    wav = model.generate(audio, target_voice_path=target)
    return model.sr, wav.squeeze(0).numpy()

demo = gr.Interface(
    generate,
    [
        gr.Audio(sources=["upload", "microphone"], type="filepath", label="Input audio file"),
        gr.Dropdown(choices=voice_choices, label="Select saved voice or Manual Input", value="Manual Input"),
        gr.Audio(sources=["upload", "microphone"], type="filepath", label="Target voice audio file (if Manual Input)", value=None),
    ],
    "audio",
)
    generate,
    [
        gr.Audio(sources=["upload", "microphone"], type="filepath", label="Input audio file"),
        gr.Audio(sources=["upload", "microphone"], type="filepath", label="Target voice audio file (if none, the default voice is used)", value=None),
    ],
    "audio",
)

if __name__ == "__main__":
    demo.launch()
