import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import random
import numpy as np
import torch
import gradio as gr
import json
import os
import shutil
import re
import wave
from pathlib import Path
import torchaudio
import tempfile
import time
from typing import List
import warnings
from src.audiobook.voice_management import get_voice_choices, get_voice_info_html
warnings.filterwarnings("ignore")

# Configure tqdm for better progress bar behavior
import sys
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import os

# Set environment variable to force tqdm to use single line updates
os.environ['TQDM_DISABLE'] = '0'
os.environ['TQDM_NCOLS'] = '80'

# Monkey patch tqdm to ensure single line updates
try:
    import tqdm
    original_tqdm = tqdm.tqdm
    
    class SingleLineTqdm(original_tqdm):
        def __init__(self, *args, **kwargs):
            # Force single line behavior
            kwargs['dynamic_ncols'] = True
            kwargs['ncols'] = 80
            kwargs['leave'] = True
            kwargs['position'] = 0
            super().__init__(*args, **kwargs)
    
    # Replace tqdm with our single-line version
    tqdm.tqdm = SingleLineTqdm
    
except ImportError:
    pass

# Import librosa for volume normalization
try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    print("Warning: librosa not available - volume normalization will be disabled")
    LIBROSA_AVAILABLE = False

# Import scipy for signal processing
try:
    from scipy import signal
    SCIPY_AVAILABLE = True
except ImportError:
    print("Warning: scipy not available - advanced audio processing will be limited")
    SCIPY_AVAILABLE = False

# Import soundfile for audio I/O
try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    print("Warning: soundfile not available - some audio operations will be limited")
    SOUNDFILE_AVAILABLE = False

# Try importing the TTS modules
MULTILINGUAL_SUPPORTED = False
try:
    from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from src.audiobook.language_config import (
        SUPPORTED_LANGUAGES,
        get_language_name,
        get_default_text,
        is_language_supported,
        get_language_choices,
        get_supported_languages_count
    )
    MULTILINGUAL_SUPPORTED = True
    print(f"✅ Multilingual TTS module loaded - {len(SUPPORTED_LANGUAGES)} languages available")
except ImportError as e:
    print(f"ℹ️ Multilingual TTS not available, using English-only mode: {e}")
    MULTILINGUAL_SUPPORTED = False

try:
    from src.chatterbox.tts import ChatterboxTTS
    CHATTERBOX_AVAILABLE = True
except ImportError as e:
    print(f"Warning: ChatterboxTTS not available - {e}")
    CHATTERBOX_AVAILABLE = False

DEVICE = "cpu"
# Force CPU mode for multi-voice to avoid CUDA indexing errors
MULTI_VOICE_DEVICE = "cpu"  # Force CPU for multi-voice processing

# Default voice library path
DEFAULT_VOICE_LIBRARY = "voice_library"
CONFIG_FILE = "audiobook_config.json"
MAX_CHUNKS_FOR_INTERFACE = 100 # Increased from 50 to 100, will add pagination later
# VC-to-VC Model Initialization
from src.chatterbox.vc import ChatterboxVC

VC_DEVICE = "cpu"  # Force CPU-only for voice conversion
vc_model = ChatterboxVC.from_pretrained(VC_DEVICE)

def generate_vc(audio, saved_voice, target_voice_path):
    # Handle numpy input from Gradio to avoid file locking issues
    from pathlib import Path
    import tempfile, uuid, soundfile as sf
    if not isinstance(audio, str):
        # audio is (sample_rate, data) tuple
        sr, audio_data = audio
        tmp_audio = Path(tempfile.gettempdir()) / (uuid.uuid4().hex + ".wav")
        sf.write(str(tmp_audio), audio_data, sr)
        audio = str(tmp_audio)

    # Determine target voice path based on saved selection or manual input
    voice_library_path = load_config()
    if saved_voice and saved_voice != "Manual Input":
        ref_path = Path(voice_library_path) / saved_voice / "reference.MP3"
        target = str(ref_path)
    else:
        target = target_voice_path

    # Copy input audio to avoid Windows file locking issues
    import shutil, tempfile, uuid
    tmp_file = Path(tempfile.gettempdir()) / (uuid.uuid4().hex + Path(audio).suffix)
    shutil.copy(audio, tmp_file)
    audio = str(tmp_file)


    # Log VC-to-VC invocation details
    print(f"[VC Wrapper] generate_vc called with audio={audio}, saved_voice={saved_voice}, target={target}")

    # Generate the audio with chunking and save chunks to project directory
    import numpy as np, torch, soundfile as sf, librosa
    from src.chatterbox.vc import S3_SR
    # Load audio at model's input sample rate
    y, _ = librosa.load(audio, sr=S3_SR)
    max_sec = 30  # seconds per chunk
    chunk_samples = int(max_sec * S3_SR)
    project_dir = Path("audiobook_projects")
    chunk_dir = project_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks_list = []
    if len(y) > chunk_samples:
        # Split into segments and process each
        for idx, start in enumerate(range(0, len(y), chunk_samples), start=1):
            segment = y[start:start + chunk_samples]
            # Write segment to temp for model
            tmp_in = Path(tempfile.gettempdir()) / (uuid.uuid4().hex + ".wav")
            sf.write(str(tmp_in), segment, S3_SR)
            # Generate conversion
            out = vc_model.generate(str(tmp_in), target_voice_path=target)
            out_np = out.squeeze(0).cpu().numpy()
            # Save each chunk file
            sf.write(str(chunk_dir / f"chunk_{idx}.wav"), out_np, vc_model.sr)
            chunks_list.append(out_np)
            print(f"[VC Wrapper] chunk {idx}: {len(out_np)} samples at {vc_model.sr} Hz")
        # Concatenate all chunks
        full_np = np.concatenate(chunks_list, axis=0)
        print(f"[VC Wrapper] full concatenated output: {full_np.shape[0]} samples at {vc_model.sr} Hz")
        wav = torch.from_numpy(full_np).unsqueeze(0)
    else:
        # Single chunk case
        out = vc_model.generate(audio, target_voice_path=target)
        out_np = out.squeeze(0).cpu().numpy()
        # Save single chunk as chunk_1.wav
        sf.write(str(chunk_dir / "chunk_1.wav"), out_np, vc_model.sr)
        wav = out

    # Save the generated audio in the `audiobook_projects` folder
    output_dir = Path("audiobook_projects")
    output_dir.mkdir(parents=True, exist_ok=True)  # Ensure the folder exists
    output_path = output_dir / "converted_audio.wav"

    import torchaudio as ta
    ta.save(str(output_path), wav, vc_model.sr)
    print(f"[VC Wrapper] generate_vc completed, output saved to {output_path}")

    # Return for both audio playback and download
    return str(output_path), str(output_path)

def download_converted_audio():
    """Logic to download the converted audio file."""
    converted_audio_path = Path("audiobook_projects/converted_audio.wav")
    if converted_audio_path.exists():
        return str(converted_audio_path)
    else:
        return None

def _get_converted_audio_for_ui():
    """Return the converted audio path for both a DownloadButton and a File component."""
    p = download_converted_audio()
    return p, p
MAX_CHUNKS_FOR_AUTO_SAVE = 100 # Match the interface limit for now

def load_config():
    """Load configuration including voice library path"""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                config = json.load(f)
            return config.get('voice_library_path', DEFAULT_VOICE_LIBRARY)
        except:
            return DEFAULT_VOICE_LIBRARY
    return DEFAULT_VOICE_LIBRARY

def save_config(voice_library_path):
    """Save configuration including voice library path"""
    config = {
        'voice_library_path': voice_library_path,
        'last_updated': str(Path().resolve())  # timestamp
    }
    try:
        with open(CONFIG_FILE, 'w') as f:
            json.dump(config, f, indent=2)
        return f"✅ Configuration saved - Voice library path: {voice_library_path}"
    except Exception as e:
        return f"❌ Error saving configuration: {str(e)}"

def set_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def load_model():
    """Load TTS model - prefers multilingual if available, falls back to English-only"""
    if MULTILINGUAL_SUPPORTED:
        try:
            print("🌍 Loading multilingual TTS model...")
            model = ChatterboxMultilingualTTS.from_pretrained(DEVICE)
            print(f"✅ Multilingual model loaded ({len(SUPPORTED_LANGUAGES)} languages)")
            return model
        except Exception as e:
            print(f"⚠️ Multilingual model load failed: {e}")
            print("📌 Falling back to English-only model...")
    
    # Fallback to English-only model
    model = ChatterboxTTS.from_pretrained(DEVICE)
    print("✅ English-only model loaded")
    return model

def load_model_cpu():
    """Load model specifically for CPU processing"""
    if MULTILINGUAL_SUPPORTED:
        try:
            model = ChatterboxMultilingualTTS.from_pretrained("cpu")
            return model
        except:
            pass
    model = ChatterboxTTS.from_pretrained("cpu")
    return model

def generate(model, text, audio_prompt_path, exaggeration, temperature, seed_num, cfgw, language_id="en", min_p=0.05, top_p=1.0, repetition_penalty=1.2):
    # Copy reference audio to avoid Windows file locking issues with long input audio
    import shutil, tempfile, uuid, soundfile as sf
    from pathlib import Path
    # Handle numpy tuple input for reference audio
    if not isinstance(audio_prompt_path, str):
        sr0, audio_data = audio_prompt_path
        tmp_input_np = Path(tempfile.gettempdir()) / (uuid.uuid4().hex + '.wav')
        sf.write(str(tmp_input_np), audio_data, sr0)
        audio_prompt_path = str(tmp_input_np)
    # Copy reference audio to avoid Windows file locking issues
    tmp_prompt = Path(tempfile.gettempdir()) / (uuid.uuid4().hex + Path(audio_prompt_path).suffix)
    shutil.copy(audio_prompt_path, tmp_prompt)
    audio_prompt_path = str(tmp_prompt)
    if model is None:
        model = load_model()

    if seed_num != 0:
        set_seed(int(seed_num))

    # Import pause processing functions
    from src.audiobook.processing import create_silence_audio
    import re

    # Check if model is multilingual
    is_mtl = hasattr(model, '__class__') and model.__class__.__name__ == 'ChatterboxMultilingualTTS'

    # Split text on line breaks to insert pauses between segments
    segments = re.split(r'(\n+)', text)
    audio_segments = []
    sample_rate = getattr(model, "sr", 24000) if model else 24000
    total_pauses_added = 0
    
    # Prepare conditionals from audio prompt (only for standard model)
    if not is_mtl:
        conds = model.prepare_conditionals(audio_prompt_path, exaggeration)
    
    for segment in segments:
        if not segment:
            continue
            
        if '\n' in segment:
            # This is a line break segment - convert to pause
            num_breaks = segment.count('\n')
            pause_duration = num_breaks * 0.1  # 0.1 seconds per line break
            if pause_duration > 0:
                pause_audio = create_silence_audio(pause_duration, sample_rate)
                audio_segments.append(pause_audio)
                total_pauses_added += pause_duration
                print(f"🔇 Adding {pause_duration:.1f}s pause ({num_breaks} returns)")
        else:
            # This is actual text - generate audio
            text_segment = segment.strip()
            if text_segment:
                if is_mtl:
                    # Multilingual model generation
                    wav = model.generate(
                        text_segment,
                        language_id=language_id,
                        audio_prompt_path=audio_prompt_path,
                        exaggeration=exaggeration,
                        temperature=temperature,
                        cfg_weight=cfgw,
                        min_p=min_p,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                    )
                else:
                    # Standard model generation
                    wav = model.generate(
                        text_segment,
                        conds,
                        exaggeration=exaggeration,
                        temperature=temperature,
                        cfg_weight=cfgw,
                        min_p=min_p,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                    )
                
                audio_np = wav.squeeze(0).numpy()
                audio_segments.append(audio_np)
    
    # Combine all audio segments
    if audio_segments:
        final_audio = np.concatenate(audio_segments)
        if total_pauses_added > 0:
            print(f"🔇 Total pause time distributed: {total_pauses_added:.1f}s")
        return (sample_rate, final_audio)
    else:
        # Fallback to original behavior if no segments
        if is_mtl:
            wav = model.generate(
                text,
                language_id=language_id,
                audio_prompt_path=audio_prompt_path,
                exaggeration=exaggeration,
                temperature=temperature,
                cfg_weight=cfgw,
                min_p=min_p,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
        else:
            wav = model.generate(
                text,
                conds,
                exaggeration=exaggeration,
                temperature=temperature,
                cfg_weight=cfgw,
                min_p=min_p,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
        return (sample_rate, wav.squeeze(0).numpy())

def generate_with_retry(model, text, audio_prompt_path, exaggeration, temperature, cfg_weight, max_retries=3, min_p=0.05, top_p=1.0, repetition_penalty=1.2):
    """Generate audio with retry logic for CUDA errors and text validation"""
    import signal
    import numpy as np
    
    # Check if model is None and load it if needed
    if model is None:
        print("⚠️ Model is None, loading model...")
        model = load_model()
        if model is None:
            raise RuntimeError("❌ Failed to load TTS model")
    
    # Check if model is multilingual to handle generation differently
    is_mtl = hasattr(model, '__class__') and model.__class__.__name__ == 'ChatterboxMultilingualTTS'
    # Default to English for audiobook chunks if using MTL model (can be expanded later)
    language_id = "en" 

    # Validate text before generation
    is_valid, cleaned_text, reason = validate_text_for_generation(text)
    if not is_valid:
        print(f"⚠️ Skipping TTS generation - {reason}")
        # Return a very short silence instead of generating static
        silence_duration = 0.1  # 100ms of silence
        sample_rate = getattr(model, 'sr', 24000) if model else 24000
        silence_samples = int(silence_duration * sample_rate)
        silence_audio = np.zeros(silence_samples, dtype=np.float32)
        return torch.tensor(silence_audio).unsqueeze(0)
    
    # Use cleaned text for generation
    text = cleaned_text
    
    # Timeout handler for hanging generation
    def timeout_handler(signum, frame):
        raise TimeoutError("TTS generation timed out")
    
    # Set timeout for generation (30 seconds per chunk)
    timeout_seconds = 30
    
    for retry in range(max_retries):
        try:
            # Clear memory before generation
            if retry > 0:
                clear_gpu_memory()
            
            # Set timeout signal (only on Unix-like systems)
            if hasattr(signal, 'SIGALRM'):
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(timeout_seconds)
            
            try:
                if is_mtl:
                    # Multilingual generation
                    wav = model.generate(
                        text,
                        language_id=language_id,
                        audio_prompt_path=audio_prompt_path,
                        exaggeration=exaggeration,
                        temperature=temperature,
                        cfg_weight=cfg_weight,
                        min_p=min_p,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                    )
                else:
                    # Standard generation
                    # Prepare conditionals from audio prompt
                    conds = model.prepare_conditionals(audio_prompt_path, exaggeration)
                    
                    wav = model.generate(
                        text,
                        conds,
                        exaggeration=exaggeration,
                        temperature=temperature,
                        cfg_weight=cfg_weight,
                        min_p=min_p,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                    )
                
                # Cancel timeout if successful
                if hasattr(signal, 'SIGALRM'):
                    signal.alarm(0)
                
                return wav
            
            except TimeoutError:
                print(f"⚠️ Generation timed out after {timeout_seconds}s, retry {retry + 1}/{max_retries}")
                if hasattr(signal, 'SIGALRM'):
                    signal.alarm(0)
                if retry < max_retries - 1:
                    continue
                else:
                    # Return silence if all retries timeout
                    silence_duration = 0.5
                    sample_rate = getattr(model, 'sr', 24000) if model else 24000
                    silence_samples = int(silence_duration * sample_rate)
                    silence_audio = np.zeros(silence_samples, dtype=np.float32)
                    return torch.tensor(silence_audio).unsqueeze(0)
            
        except RuntimeError as e:
            if ("srcIndex < srcSelectDimSize" in str(e) or 
                "CUDA" in str(e) or 
                "out of memory" in str(e).lower()):
                
                if retry < max_retries - 1:
                    print(f"⚠️ GPU error, retry {retry + 1}/{max_retries}: {str(e)[:100]}...")
                    clear_gpu_memory()
                    continue
                else:
                    raise RuntimeError(f"Failed after {max_retries} retries: {str(e)}")
            else:
                raise e
    
    raise RuntimeError("Generation failed after all retries")

def force_cpu_processing():
    """Check if we should force CPU processing for stability"""
    # For multi-voice, always use CPU to avoid CUDA indexing errors
    return True

def chunk_text_by_sentences(text, max_words=50):
    """
    Split text into chunks, breaking at sentence boundaries after reaching max_words
    """
    # Split text into sentences using regex to handle multiple punctuation marks
    sentences = re.split(r'([.!?]+\s*)', text)
    
    chunks = []
    current_chunk = ""
    current_word_count = 0
    
    i = 0
    while i < len(sentences):
        sentence = sentences[i].strip()
        if not sentence:
            i += 1
            continue
            
        # Add punctuation if it exists
        if i + 1 < len(sentences) and re.match(r'[.!?]+\s*', sentences[i + 1]):
            sentence += sentences[i + 1]
            i += 2
        else:
            i += 1
        
        sentence_words = len(sentence.split())
        
        # If adding this sentence would exceed max_words, start new chunk
        if current_word_count > 0 and current_word_count + sentence_words > max_words:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = sentence
            current_word_count = sentence_words
        else:
            current_chunk += " " + sentence if current_chunk else sentence
            current_word_count += sentence_words
    
    # Add the last chunk if it exists
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    return chunks

def save_audio_chunks(audio_chunks, sample_rate, project_name, output_dir="audiobook_projects"):
    """
    Save audio chunks as numbered WAV files
    """
    if not project_name.strip():
        project_name = "untitled_audiobook"
    
    # Sanitize project name
    safe_project_name = "".join(c for c in project_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
    safe_project_name = safe_project_name.replace(' ', '_')
    
    # Create output directory
    project_dir = os.path.join(output_dir, safe_project_name)
    os.makedirs(project_dir, exist_ok=True)
    
    saved_files = []
    
    for i, audio_chunk in enumerate(audio_chunks, 1):
        filename = f"{safe_project_name}_{i:03d}.wav"
        filepath = os.path.join(project_dir, filename)
        
        # Save audio to file using soundfile to ensure consistency
        sf.write(filepath, audio_chunk, sample_rate)
        
        saved_files.append(filepath)
    
    return saved_files, project_dir

def ensure_voice_library_exists(voice_library_path):
    """Ensure the voice library directory exists"""
    Path(voice_library_path).mkdir(parents=True, exist_ok=True)
    return voice_library_path

def get_voice_profiles(voice_library_path):
    """Get list of saved voice profiles"""
    if not os.path.exists(voice_library_path):
        return []
    
    profiles = []
    for item in os.listdir(voice_library_path):
        profile_path = os.path.join(voice_library_path, item)
        if os.path.isdir(profile_path):
            config_file = os.path.join(profile_path, "config.json")
            if os.path.exists(config_file):
                try:
                    with open(config_file, 'r') as f:
                        config = json.load(f)
                    profiles.append({
                        'name': item,
                        'display_name': config.get('display_name', item),
                        'description': config.get('description', ''),
                        'config': config
                    })
                except:
                    continue
    return profiles

def get_voice_choices(voice_library_path):
    """Get voice choices for dropdown with display names"""
    profiles = get_voice_profiles(voice_library_path)
    choices = [("Manual Input (Upload Audio)", None)]  # Default option
    for profile in profiles:
        display_text = f"🎭 {profile['display_name']} ({profile['name']})"
        choices.append((display_text, profile['name']))
    return choices

def get_audiobook_voice_choices(voice_library_path):
    """Get voice choices for audiobook creation (no manual input option)"""
    profiles = get_voice_profiles(voice_library_path)
    choices = []
    if not profiles:
        choices.append(("No voices available - Create voices first", None))
    else:
        for profile in profiles:
            display_text = f"🎭 {profile['display_name']} ({profile['name']})"
            choices.append((display_text, profile['name']))
    return choices

def load_text_file(file_path):
    """Load text from uploaded file"""
    if file_path is None:
        return "No file uploaded", "❌ Please upload a text file"
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Basic validation
        if not content.strip():
            return "", "❌ File is empty"
        
        word_count = len(content.split())
        char_count = len(content)
        
        status = f"✅ File loaded successfully!\n📄 {word_count:,} words | {char_count:,} characters"
        
        return content, status
        
    except UnicodeDecodeError:
        try:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                content = f.read()
            word_count = len(content.split())
            char_count = len(content)
            status = f"✅ File loaded (latin-1 encoding)!\n📄 {word_count:,} words | {char_count:,} characters"
            return content, status
        except Exception as e:
            return "", f"❌ Error reading file: {str(e)}"
    except Exception as e:
        return "", f"❌ Error loading file: {str(e)}"

def validate_audiobook_input(text_content, selected_voice, project_name):
    """Validate inputs for audiobook creation"""
    issues = []
    
    if not text_content or not text_content.strip():
        issues.append("📝 Text content is required")
    
    if not selected_voice:
        issues.append("🎭 Voice selection is required")
    
    if not project_name or not project_name.strip():
        issues.append("📁 Project name is required")
    
    if text_content and len(text_content.strip()) < 10:
        issues.append("📏 Text is too short (minimum 10 characters)")
    
    if issues:
        return (
            gr.Button("🎵 Create Audiobook", variant="primary", size="lg", interactive=False),
            "❌ Please fix these issues:\n" + "\n".join(f"• {issue}" for issue in issues), 
            gr.Audio(visible=False)
        )
    
    word_count = len(text_content.split())
    chunks = chunk_text_by_sentences(text_content)
    chunk_count = len(chunks)
    
    return (
        gr.Button("🎵 Create Audiobook", variant="primary", size="lg", interactive=True),
        f"✅ Ready for audiobook creation!\n📊 {word_count:,} words → {chunk_count} chunks\n📁 Project: {project_name.strip()}", 
        gr.Audio(visible=True)
    )

def get_voice_config(voice_library_path, voice_name):
    """Get voice configuration for audiobook generation with enhanced fallback logic"""
    if not voice_name:
        return None
    
    # Clean up voice name - remove multiple _temp_volume suffixes (handles nested cases)
    original_voice_name = voice_name
    cleaned_voice_name = voice_name
    
    # Remove all _temp_volume suffixes iteratively
    while '_temp_volume' in cleaned_voice_name:
        cleaned_voice_name = cleaned_voice_name.replace('_temp_volume', '')
    
    # Sanitize voice name - remove special characters that might cause issues
    safe_voice_name = cleaned_voice_name.replace("_-_", "_").replace("__", "_")
    safe_voice_name = "".join(c for c in safe_voice_name if c.isalnum() or c in ('_', '-')).strip('_-')
    
    # Try voice names in order of preference
    names_to_try = [
        voice_name,           # Original name first
        cleaned_voice_name,   # Cleaned name (without _temp_volume)
        safe_voice_name,      # Sanitized name
    ]
    
    # Remove duplicates while preserving order
    names_to_try = list(dict.fromkeys([name for name in names_to_try if name]))
    
    # Log fallback attempt if needed
    if original_voice_name != cleaned_voice_name:
        print(f"⚠️ Voice '{original_voice_name}' not found, will also try original voice '{cleaned_voice_name}'")
    
    for name_to_try in names_to_try:
        profile_dir = os.path.join(voice_library_path, name_to_try)
        config_file = os.path.join(profile_dir, "config.json")
        
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r') as f:
                    config = json.load(f)
                
                audio_file = None
                if config.get('audio_file'):
                    audio_path = os.path.join(profile_dir, config['audio_file'])
                    if os.path.exists(audio_path):
                        audio_file = audio_path
                
                # If we found the voice using fallback, log success
                if name_to_try != original_voice_name:
                    print(f"✅ Successfully found original voice '{name_to_try}' for '{original_voice_name}'")
                
                return {
                    'audio_file': audio_file,
                    'audio_file_path': audio_file,  # Add this for compatibility
                    'exaggeration': config.get('exaggeration', 0.5),
                    'cfg_weight': config.get('cfg_weight', 0.5),
                    'temperature': config.get('temperature', 0.8),
                    'min_p': config.get('min_p', 0.05),
                    'top_p': config.get('top_p', 1.0),
                    'repetition_penalty': config.get('repetition_penalty', 1.2),
                    'display_name': config.get('display_name', name_to_try),
                    'normalization_enabled': config.get('normalization_enabled', False),
                    'target_level_db': config.get('target_level_db', -18.0)
                }
            except Exception as e:
                print(f"⚠️ Error reading config for voice '{name_to_try}': {str(e)}")
                continue
    
    print(f"❌ Voice '{original_voice_name}' not found in any fallback attempts")
    return None

def clear_gpu_memory():
    """No-op: GPU memory management disabled for CPU-only mode."""
    pass

def check_gpu_memory():
    """No-op: GPU memory management disabled for CPU-only mode."""
    return "CUDA not available"

def adaptive_chunk_text(text, max_words=50, reduce_on_error=True):
    """
    Adaptive text chunking that reduces chunk size if CUDA errors occur
    """
    if reduce_on_error:
        # Start with smaller chunks for multi-voice to reduce memory pressure
        max_words = min(max_words, 35)
    
    return chunk_text_by_sentences(text, max_words)

def validate_text_for_generation(text, voice_name=""):
    """
    Validate text before TTS generation to prevent static/noise generation
    Returns: (is_valid, cleaned_text, reason)
    """
    if not text or not text.strip():
        return False, "", "Empty text"
    
    cleaned_text = text.strip()
    
    # Check minimum length (at least 3 characters of actual content)
    if len(cleaned_text) < 3:
        return False, "", f"Text too short: '{cleaned_text}'"
    
    # Check if text is just punctuation or whitespace
    content_chars = re.sub(r'[\s\.\,\!\?\:\;\-\(\)\[\]\"\']+', '', cleaned_text)
    if len(content_chars) < 2:
        return False, "", f"No meaningful content: '{cleaned_text}'"
    
    # Check for common problematic patterns that generate static
    problematic_patterns = [
        r'^\s*[\.]{3,}\s*$',           # Just dots "..."
        r'^\s*[\-]{3,}\s*$',           # Just dashes "---"
        r'^\s*[_]{3,}\s*$',            # Just underscores "___"
        r'^\s*\*+\s*$',                # Just asterisks "***"
        r'^\s*#+\s*$',                 # Just hashes "###"
        r'^\s*[0-9\s\.\-]+\s*$',       # Just numbers and punctuation
    ]
    
    for pattern in problematic_patterns:
        if re.match(pattern, cleaned_text):
            return False, "", f"Problematic pattern detected: '{cleaned_text}'"
    
    return True, cleaned_text, "Valid"

# (generate_with_retry function is defined above along with generate)

def create_audiobook(
    model,
    text_content: str,
    voice_library_path: str,
    selected_voice: str,
    project_name: str,
    resume: bool = False,
    autosave_interval: int = 10
) -> tuple:
    """
    Create audiobook from text using selected voice with smart chunking, autosave every N chunks, and resume support.
    Args:
        model: TTS model
        text_content: Full text
        voice_library_path: Path to voice library
        selected_voice: Voice name
        project_name: Project name
        resume: If True, resume from last saved chunk
        autosave_interval: Chunks per autosave (default 10)
    Returns:
        (sample_rate, combined_audio), status_message
    """
    import numpy as np
    import os
    import json
    import wave
    from typing import List

    if not text_content or not selected_voice or not project_name:
        return None, "❌ Missing required fields"

    # Get voice configuration
    voice_config = get_voice_config(voice_library_path, selected_voice)
    if not voice_config:
        return None, f"❌ Could not load voice configuration for '{selected_voice}'"
    if not voice_config['audio_file']:
        return None, f"❌ No audio file found for voice '{voice_config['display_name']}'"

    # Import pause processing functions
    from src.audiobook.processing import chunk_text_with_line_break_priority, create_silence_audio

    # Chunk text with line breaks taking priority over sentence breaks
    chunks_with_pauses, total_pause_duration = chunk_text_with_line_break_priority(text_content, max_words=50, pause_duration=0.1)
    
    # Extract just the text parts for processing
    chunks = [chunk_data['text'] for chunk_data in chunks_with_pauses]
    total_chunks = len(chunks)
    if total_chunks == 0:
        return None, "❌ No text chunks to process"

    # Project directory
    safe_project_name = "".join(c for c in project_name if c.isalnum() or c in (' ', '-', '_')).rstrip().replace(' ', '_')
    project_dir = os.path.join("audiobook_projects", safe_project_name)
    os.makedirs(project_dir, exist_ok=True)

    # Resume logic: find already completed chunk files
    completed_chunks = set()
    chunk_filenames = [f"{safe_project_name}_{i+1:03d}.wav" for i in range(total_chunks)]
    for idx, fname in enumerate(chunk_filenames):
        if os.path.exists(os.path.join(project_dir, fname)):
            completed_chunks.add(idx)

    # If resuming, only process missing chunks
    start_idx = 0
    if resume and completed_chunks:
        # Find first missing chunk
        for i in range(total_chunks):
            if i not in completed_chunks:
                start_idx = i
                break
        else:
            return None, "✅ All chunks already completed. Nothing to resume."
    else:
        start_idx = 0

    # Initialize model if needed
    if model is None:
        model = load_model()

    audio_chunks: List[np.ndarray] = []
    status_updates = []
    clear_gpu_memory()

    # For resume, load already completed audio
    for i in range(start_idx):
        fname = os.path.join(project_dir, chunk_filenames[i])
        with wave.open(fname, 'rb') as wav_file:
            frames = wav_file.readframes(wav_file.getnframes())
            audio_data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0
            audio_chunks.append(audio_data)

    # Process missing chunks
    for i in range(start_idx, total_chunks):
        if i in completed_chunks:
            continue  # Already done
        chunk = chunks[i]
        try:
            chunk_words = len(chunk.split())
            status_msg = f"🎵 Processing chunk {i+1}/{total_chunks}\n🎭 Voice: {voice_config['display_name']}\n📝 Chunk {i+1}: {chunk_words} words\n📊 Progress: {i+1}/{total_chunks} chunks"
            status_updates.append(status_msg)
            wav = generate_with_retry(
                model,
                chunk,
                voice_config['audio_file'],
                voice_config['exaggeration'],
                voice_config['temperature'],
                voice_config['cfg_weight'],
                max_retries=3,
                min_p=voice_config['min_p'],
                top_p=voice_config['top_p'],
                repetition_penalty=voice_config['repetition_penalty']
            )
            audio_np = wav.squeeze(0).cpu().numpy()
            
            # Apply volume normalization if enabled in voice profile
            if voice_config.get('normalization_enabled', False):
                target_level = voice_config.get('target_level_db', -18.0)
                try:
                    # Analyze current audio level
                    level_info = analyze_audio_level(audio_np, getattr(model, "sr", 24000) if model else 24000)
                    current_level = level_info['rms_db']
                    
                    # Normalize audio
                    audio_np = normalize_audio_to_target(audio_np, current_level, target_level)
                    print(f"🎚️ Chunk {i+1}: Volume normalized from {current_level:.1f}dB to {target_level:.1f}dB")
                except Exception as e:
                    print(f"⚠️ Volume normalization failed for chunk {i+1}: {str(e)}")
            
            # Add pause if this chunk had line breaks
            chunk_pause_duration = chunks_with_pauses[i]['pause_duration']
            if chunk_pause_duration > 0:
                sample_rate = getattr(model, "sr", 24000) if model else 24000
                pause_audio = create_silence_audio(chunk_pause_duration, sample_rate)
                audio_with_pause = np.concatenate([audio_np, pause_audio])
                audio_chunks.append(audio_with_pause)
                print(f"🔇 Chunk {i+1}: Added {chunk_pause_duration:.1f}s pause after speech")
            else:
                audio_chunks.append(audio_np)
            # Save this chunk immediately
            fname = os.path.join(project_dir, chunk_filenames[i])
            with wave.open(fname, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(getattr(model, "sr", 24000) if model else 24000)
                audio_int16 = (audio_np * 32767).astype(np.int16)
                wav_file.writeframes(audio_int16.tobytes())
            del wav
            clear_gpu_memory()
        except Exception as chunk_error:
            import traceback
            traceback.print_exc()
            error_message = f"❌ Error generating chunk {i+1}: {chunk_error}"
            return None, error_message, None, None
        # Autosave every N chunks
        if (i + 1) % autosave_interval == 0 or (i + 1) == total_chunks:
            # Save project metadata
            voice_info = {
                'voice_name': selected_voice,
                'display_name': voice_config['display_name'],
                'audio_file': voice_config['audio_file'],
                'exaggeration': voice_config['exaggeration'],
                'cfg_weight': voice_config['cfg_weight'],
                'temperature': voice_config['temperature']
            }
            save_project_metadata(
                project_dir=project_dir,
                project_name=project_name,
                text_content=text_content,
                voice_info=voice_info,
                chunks=chunks,
                project_type="single_voice"
            )
    # Combine all audio for preview (pauses already included in chunks)
    sample_rate = getattr(model, "sr", 24000) if model else 24000
    combined_audio = np.concatenate(audio_chunks)
    
    total_words = len(text_content.split())
    duration_minutes = len(combined_audio) // sample_rate // 60
    
    pause_info = f" (including {total_pause_duration:.1f}s of pauses)" if total_pause_duration > 0 else ""
    success_msg = f"✅ Audiobook created successfully!\n🎭 Voice: {voice_config['display_name']}\n📊 {total_words:,} words in {total_chunks} chunks\n⏱️ Duration: ~{duration_minutes} minutes{pause_info}\n📁 Saved to: {project_dir}\n🎵 Files: {len(audio_chunks)} audio chunks\n💾 Metadata saved for regeneration"
    return (sample_rate, combined_audio), success_msg

def load_voice_for_tts(voice_library_path, voice_name):
    """Load a voice profile for TTS tab - returns settings for sliders"""
    if not voice_name:
        # Return to manual input mode
        return None, 0.5, 0.5, 0.8, gr.Audio(visible=True), "📝 Manual input mode - upload your own audio file below"
    
    profile_dir = os.path.join(voice_library_path, voice_name)
    config_file = os.path.join(profile_dir, "config.json")
    
    if not os.path.exists(config_file):
        return None, 0.5, 0.5, 0.8, gr.Audio(visible=True), f"❌ Voice profile '{voice_name}' not found"
    
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        audio_file = None
        if config.get('audio_file'):
            audio_path = os.path.join(profile_dir, config['audio_file'])
            if os.path.exists(audio_path):
                audio_file = audio_path
        
        # Hide manual audio upload when using saved voice
        audio_component = gr.Audio(visible=False) if audio_file else gr.Audio(visible=True)
        
        status_msg = f"✅ Using voice: {config.get('display_name', voice_name)}"
        if config.get('description'):
            status_msg += f" - {config['description']}"
        
        return (
            audio_file,
            config.get('exaggeration', 0.5),
            config.get('cfg_weight', 0.5),
            config.get('temperature', 0.8),
            audio_component,
            status_msg
        )
    except Exception as e:
        return None, 0.5, 0.5, 0.8, gr.Audio(visible=True), f"❌ Error loading voice profile: {str(e)}"

def save_voice_profile(voice_library_path, voice_name, display_name, description, audio_file, exaggeration, cfg_weight, temperature, enable_normalization=False, target_level_db=-18.0, min_p=0.05, top_p=1.0, repetition_penalty=1.2):
    """Save a voice profile with its settings and optional volume normalization"""
    if not voice_name:
        return "❌ Error: Voice name cannot be empty"
    
    # Sanitize voice name for folder
    safe_name = "".join(c for c in voice_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
    safe_name = safe_name.replace(' ', '_')
    
    if not safe_name:
        return "❌ Error: Invalid voice name"
    
    ensure_voice_library_exists(voice_library_path)
    
    profile_dir = os.path.join(voice_library_path, safe_name)
    os.makedirs(profile_dir, exist_ok=True)
    
    # Handle audio file and volume normalization
    audio_path = None
    normalization_applied = False
    original_level_info = None
    
    if audio_file:
        audio_ext = os.path.splitext(audio_file)[1]
        audio_path = os.path.join(profile_dir, f"reference{audio_ext}")
        
        # Apply volume normalization if enabled
        if enable_normalization:
            try:
                # Load and analyze original audio
                audio_data, sample_rate = librosa.load(audio_file, sr=24000)
                original_level_info = analyze_audio_level(audio_data, sample_rate)
                
                # Normalize audio
                normalized_audio = normalize_audio_to_target(
                    audio_data, 
                    original_level_info['rms_db'], 
                    target_level_db, 
                    method='rms'
                )
                
                # Save normalized audio
                sf.write(audio_path, normalized_audio, sample_rate)
                normalization_applied = True
                print(f"🎚️ Applied volume normalization: {original_level_info['rms_db']:.1f} dB → {target_level_db:.1f} dB")
                
            except Exception as e:
                print(f"⚠️ Volume normalization failed, using original audio: {str(e)}")
                # Fall back to copying original file
                shutil.copy2(audio_file, audio_path)
                normalization_applied = False
        else:
            # Copy original file without normalization
            shutil.copy2(audio_file, audio_path)
            
        # Store relative path
        audio_path = f"reference{audio_ext}"
    
    # Save configuration with normalization info and advanced parameters
    config = {
        "display_name": display_name or voice_name,
        "description": description or "",
        "audio_file": audio_path,
        "exaggeration": exaggeration,
        "cfg_weight": cfg_weight,
        "temperature": temperature,
        "created_date": str(time.time()),
        # Volume normalization settings
        "normalization_enabled": enable_normalization,
        "target_level_db": target_level_db,
        "normalization_applied": normalization_applied,
        "original_level_info": original_level_info,
        # Advanced TTS parameters
        "min_p": min_p,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "version": "2.1"  # Updated version to include advanced parameters
    }
    
    config_file = os.path.join(profile_dir, "config.json")
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Prepare result message
    result_msg = f"✅ Voice profile '{display_name or voice_name}' saved successfully!"
    if original_level_info and normalization_applied:
        result_msg += f"\n📊 Audio normalized from {original_level_info['rms_db']:.1f} dB to {target_level_db:.1f} dB"
    elif original_level_info:
        result_msg += f"\n📊 Original audio level: {original_level_info['rms_db']:.1f} dB RMS"
    
    result_msg += f"\n🎛️ Advanced settings: Min-P={min_p}, Top-P={top_p}, Rep. Penalty={repetition_penalty}"
    
    return result_msg

def load_voice_profile(voice_library_path, voice_name):
    """Load a voice profile and return its settings"""
    if not voice_name:
        return None, 0.5, 0.5, 0.8, 0.05, 1.0, 1.2, "No voice selected"
    
    profile_dir = os.path.join(voice_library_path, voice_name)
    config_file = os.path.join(profile_dir, "config.json")
    
    if not os.path.exists(config_file):
        return None, 0.5, 0.5, 0.8, 0.05, 1.0, 1.2, f"❌ Voice profile '{voice_name}' not found"
    
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        audio_file = None
        if config.get('audio_file'):
            audio_path = os.path.join(profile_dir, config['audio_file'])
            if os.path.exists(audio_path):
                audio_file = audio_path
        
        return (
            audio_file,
            config.get('exaggeration', 0.5),
            config.get('cfg_weight', 0.5),
            config.get('temperature', 0.8),
            config.get('min_p', 0.05),
            config.get('top_p', 1.0),
            config.get('repetition_penalty', 1.2),
            f"✅ Loaded voice profile: {config.get('display_name', voice_name)} (v{config.get('version', '1.0')})"
        )
    except Exception as e:
        return None, 0.5, 0.5, 0.8, 0.05, 1.0, 1.2, f"❌ Error loading voice profile: {str(e)}"

def delete_voice_profile(voice_library_path, voice_name):
    """Delete a voice profile"""
    if not voice_name:
        return "❌ No voice selected", []
    
    profile_dir = os.path.join(voice_library_path, voice_name)
    if os.path.exists(profile_dir):
        try:
            shutil.rmtree(profile_dir)
            return f"✅ Voice profile '{voice_name}' deleted successfully!", get_voice_profiles(voice_library_path)
        except Exception as e:
            return f"❌ Error deleting voice profile: {str(e)}", get_voice_profiles(voice_library_path)
    else:
        return f"❌ Voice profile '{voice_name}' not found", get_voice_profiles(voice_library_path)

def refresh_voice_list(voice_library_path):
    """Refresh the voice profile list"""
    profiles = get_voice_profiles(voice_library_path)
    choices = [p['name'] for p in profiles]
    return gr.Dropdown(choices=choices, value=choices[0] if choices else None)

def refresh_voice_choices(voice_library_path):
    """Refresh voice choices for TTS dropdown"""
    choices = get_voice_choices(voice_library_path)
    return gr.Dropdown(choices=choices, value=None)

def refresh_audiobook_voice_choices(voice_library_path):
    """Refresh voice choices for audiobook creation"""
    choices = get_audiobook_voice_choices(voice_library_path)
    return gr.Dropdown(choices=choices, value=choices[0][1] if choices and choices[0][1] else None)

def update_voice_library_path(new_path):
    """Update the voice library path and save to config"""
    if not new_path.strip():
        return DEFAULT_VOICE_LIBRARY, "❌ Path cannot be empty, using default", refresh_voice_list(DEFAULT_VOICE_LIBRARY), refresh_voice_choices(DEFAULT_VOICE_LIBRARY), refresh_audiobook_voice_choices(DEFAULT_VOICE_LIBRARY)
    
    # Ensure the directory exists
    ensure_voice_library_exists(new_path)
    
    # Save to config
    save_msg = save_config(new_path)
    
    # Return updated components
    return (
        new_path,  # Update the state
        save_msg,  # Status message
        refresh_voice_list(new_path),  # Updated voice dropdown
        refresh_voice_choices(new_path),  # Updated TTS choices
        refresh_audiobook_voice_choices(new_path)  # Updated audiobook choices
    )

def on_language_change(selected_lang):
    """Update sample text when language changes"""
    if MULTILINGUAL_SUPPORTED and selected_lang:
        return get_default_text(selected_lang)
    return ""


# --- Resume standard functions ---
# These functions were omitted for brevity but are required for full functionality.

def parse_multi_voice_text(text):
    """
    Parse text with voice tags like [voice_name] and return segments with associated voices
    """
    import re
    pattern = r'(\[([^\]]+)\])'
    parts = re.split(pattern, text)
    segments = []
    current_voice = None
    i = 0
    while i < len(parts):
        part = parts[i].strip()
        if not part:
            i += 1
            continue
        if part.startswith('[') and part.endswith(']'):
            current_voice = part[1:-1]
            i += 1
        else:
            if part and current_voice:
                cleaned_text = clean_character_name_from_text(part, current_voice)
                if cleaned_text.strip():
                    segments.append((current_voice, cleaned_text))
            elif part:
                segments.append((None, part))
            i += 1
    return segments

def clean_character_name_from_text(text, voice_name):
    """Clean character name markers from text if they are still present."""
    import re
    text = text.strip()
    if not text: return ""
    
    # Common patterns for character tags
    voice_only_patterns = [
        r'^PERSON\s+\d+\s*[:\-\.]?\s*$', 
        r'^CHARACTER\s+\d+\s*[:\-\.]?\s*$', 
        r'^SPEAKER\s+\d+\s*[:\-\.]?\s*$', 
        r'^VOICE\s+\d+\s*[:\-\.]?\s*$', 
        r'^[A-Z]+\s+\d+\s*[:\-\.]?\s*$', 
        r'^\[[^\]]+\]\s*$'
    ]
    for pattern in voice_only_patterns:
        if re.match(pattern, text, re.IGNORECASE): return ""
    
    # Strict matching of voice name
    cleaned_text_for_comparison = re.sub(r'[:\-\.\s\|]+', '', text.lower())
    cleaned_voice_for_comparison = re.sub(r'[:\-\.\s\|_]+', '', voice_name.lower())
    if cleaned_text_for_comparison == cleaned_voice_for_comparison: return ""
    
    # Try variations
    voice_variations = [voice_name, voice_name.upper(), voice_name.lower(), voice_name.capitalize()]
    for voice_var in voice_variations[:]:
        if '_' in voice_var:
            voice_variations.append(voice_var.replace('_', ' '))
            voice_variations.append(voice_var.replace('_', ''))
            
    for voice_var in voice_variations:
        patterns = [
            rf'^{re.escape(voice_var)}\s+', 
            rf'^{re.escape(voice_var)}:\s*', 
            rf'^{re.escape(voice_var)}\.\s*', 
            rf'^{re.escape(voice_var)}\s*-\s*', 
            rf'^{re.escape(voice_var)}\s*\|\s*', 
            rf'^{re.escape(voice_var)}\s*\.\.\.'
        ]
        for pattern in patterns:
            if re.match(pattern, text, re.IGNORECASE):
                return re.sub(pattern, '', text, flags=re.IGNORECASE).strip()
    return text

def validate_multi_voice_text(text_content):
    """Validate multi-voice text format and return character statistics"""
    segments = parse_multi_voice_text(text_content)
    if not segments:
        return False, "❌ No voice segments found. Use format: [Voice_Name] Dialogue", {}
    
    stats = {}
    for voice, text in segments:
        if voice not in stats:
            stats[voice] = 0
        stats[voice] += len(text.split())
    
    return True, "✅ Text analyzed", stats


# --- Audiobook Project Functions ---

def analyze_audio_level(audio_data, sample_rate):
    """Analyze audio level and return RMS in dB"""
    if not LIBROSA_AVAILABLE:
        return {'rms_db': -20.0, 'peak_db': -3.0}
    
    # Calculate RMS
    rms = np.sqrt(np.mean(audio_data**2))
    rms_db = 20 * np.log10(max(rms, 1e-10))
    
    # Calculate peak
    peak = np.max(np.abs(audio_data))
    peak_db = 20 * np.log10(max(peak, 1e-10))
    
    return {'rms_db': rms_db, 'peak_db': peak_db}

def normalize_audio_to_target(audio_data, current_rms_db, target_rms_db, method='rms'):
    """Normalize audio to target RMS level"""
    diff_db = target_rms_db - current_rms_db
    gain = 10**(diff_db / 20)
    return audio_data * gain

def apply_volume_preset(preset, current_level):
    """Update target level based on preset selection"""
    presets = {
        "audiobook": -18.0,
        "podcast": -16.0,
        "broadcast": -23.0,
        "custom": current_level
    }
    target = presets.get(preset, current_level)
    status = f"<div class='voice-status'>🎚️ Preset '{preset}' selected: {target} dB RMS</div>"
    if preset == "custom":
        status = "<div class='voice-status'>🎛️ Custom level active - adjust slider below</div>"
    return target, status

def get_volume_normalization_status(enabled, target, audio):
    """Return HTML status for volume normalization"""
    if not enabled:
        return "<div class='voice-status'>🔧 Volume normalization disabled</div>"
    return f"<div class='voice-status'>✅ Volume normalization enabled: {target} dB RMS</div>"

def save_project_metadata(project_dir, project_name, text_content, voice_info, chunks, project_type="single_voice"):
    """Save project metadata to JSON file"""
    metadata = {
        "project_name": project_name,
        "project_type": project_type,
        "created_date": str(time.time()),
        "text_content": text_content,
        "voice_info": voice_info,
        "chunks": chunks,
        "total_chunks": len(chunks),
        "status": "in_progress"
    }
    with open(os.path.join(project_dir, "metadata.json"), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

def load_project_metadata(project_dir):
    """Load project metadata from JSON file"""
    metadata_path = os.path.join(project_dir, "metadata.json")
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return None

def get_project_choices():
    """Get list of projects for dropdown"""
    projects_dir = "audiobook_projects"
    if not os.path.exists(projects_dir):
        return []
    
    projects = []
    for item in os.listdir(projects_dir):
        project_path = os.path.join(projects_dir, item)
        if os.path.isdir(project_path):
            if os.path.exists(os.path.join(project_path, "metadata.json")):
                projects.append(item)
    
    return sorted(projects)

def refresh_project_dropdown():
    """Refresh the project dropdown choices"""
    choices = get_project_choices()
    return gr.Dropdown(choices=choices if choices else ["No projects found"], value=choices[0] if choices else "No projects found")

def get_project_chunks(project_name):
    """Get all audio chunks for a project sorted by chunk index"""
    if not project_name or project_name == "No projects found":
        return []
        
    project_dir = os.path.join("audiobook_projects", project_name)
    if not os.path.exists(project_dir):
        return []
    
    chunks = []
    # Filenames are expected to be {project_name}_{index:03d}.wav
    for filename in os.listdir(project_dir):
        if filename.endswith(".wav") and not filename.startswith("temp_") and not filename.endswith(".bak") and not filename.endswith(".trim_bak") and "_full" not in filename:
            # Extract index using regex - looking for the last group of digits before .wav
            match = re.search(r'_(\d+)\.wav$', filename)
            if match:
                idx = int(match.group(1))
                chunks.append({
                    'index': idx,
                    'filename': filename,
                    'path': os.path.join(project_dir, filename)
                })
    
    return sorted(chunks, key=lambda x: x['index'])

def combine_project_audio_chunks(project_name):
    """Combine all chunks into a single audio file for download"""
    chunks = get_project_chunks(project_name)
    if not chunks:
        return None, "❌ No chunks found"
    
    try:
        audio_data_list = []
        sample_rate = 24000
        for chunk in chunks:
            data, sr = sf.read(chunk['path'])
            audio_data_list.append(data)
            sample_rate = sr
        
        combined = np.concatenate(audio_data_list)
        output_path = os.path.join("audiobook_projects", f"{project_name}_full.wav")
        sf.write(output_path, combined, sample_rate)
        return output_path, f"✅ Combined {len(chunks)} chunks into {output_path}"
    except Exception as e:
        return None, f"❌ Error combining chunks: {str(e)}"

def regenerate_chunk(model, project_name, chunk_index, voice_library_path):
    """Regenerate a specific chunk of an audiobook project"""
    if not project_name or project_name == "No projects found":
        return None, "❌ No project selected"
        
    project_dir = os.path.join("audiobook_projects", project_name)
    metadata = load_project_metadata(project_dir)
    if not metadata:
        return None, "❌ Project metadata not found"
    
    # chunk_index is 1-indexed from UI
    list_index = chunk_index - 1
    if list_index < 0 or list_index >= len(metadata['chunks']):
        return None, f"❌ Invalid chunk index: {chunk_index}"
    
    chunk_text = metadata['chunks'][list_index]
    voice_info = metadata['voice_info']
    
    try:
        # Load model if needed
        if model is None:
            model = load_model()
            
        print(f"🔄 Regenerating chunk {chunk_index}: {chunk_text[:50]}...")
        
        wav = generate_with_retry(
            model,
            chunk_text,
            voice_info['audio_file'],
            voice_info['exaggeration'],
            voice_info['temperature'],
            voice_info['cfg_weight'],
            min_p=voice_info.get('min_p', 0.05),
            top_p=voice_info.get('top_p', 1.0),
            repetition_penalty=voice_info.get('repetition_penalty', 1.2)
        )
        
        audio_np = wav.squeeze(0).cpu().numpy()
        
        # Save the new chunk (overwrite existing)
        filename = f"{project_name}_{chunk_index:03d}.wav"
        filepath = os.path.join(project_dir, filename)
        
        # Backup old first if it exists
        if os.path.exists(filepath):
            shutil.copy2(filepath, filepath + ".bak")
            
        sf.write(filepath, audio_np, getattr(model, "sr", 24000) if model else 24000)
        
        return filepath, f"✅ Chunk {chunk_index} regenerated successfully"
    except Exception as e:
        return None, f"❌ Regeneration failed: {str(e)}"

# --- Cleanup & Production Studio Helper Functions ---

def auto_remove_dead_space(project_name, silence_threshold=-50.0, min_silence_duration=0.5):
    """Automatically remove leading/trailing silence from all chunks in a project"""
    if not LIBROSA_AVAILABLE:
        return "❌ Error: librosa needed for this feature", 0, []
    
    if not project_name or project_name == "No projects found":
        return "❌ No project selected", 0, []
        
    project_dir = os.path.join("audiobook_projects", project_name)
    chunks = get_project_chunks(project_name)
    
    processed_count = 0
    errors = []
    
    for chunk in chunks:
        try:
            audio, sr = librosa.load(chunk['path'], sr=None)
            # Use librosa.effects.trim
            trimmed_audio, index = librosa.effects.trim(audio, top_db=-silence_threshold)
            
            original_duration = len(audio) / sr
            trimmed_duration = len(trimmed_audio) / sr
            
            if original_duration - trimmed_duration >= min_silence_duration:
                # Save trimmed version
                sf.write(chunk['path'], trimmed_audio, sr)
                processed_count += 1
        except Exception as e:
            errors.append(f"{chunk['filename']}: {str(e)}")
            
    return f"✅ Processed {len(chunks)} chunks, trimmed {processed_count}", processed_count, errors

def analyze_project_audio_quality(project_name):
    """Analyze all chunks in a project for potential issues"""
    if not LIBROSA_AVAILABLE:
        return "❌ Error: librosa needed for analysis", {}
    
    if not project_name or project_name == "No projects found":
        return "❌ No project selected", {}
        
    chunks = get_project_chunks(project_name)
    if not chunks:
        return "❌ No chunks found in project", {}
        
    metrics = {
        'total_chunks': len(chunks),
        'silent_chunks': 0,
        'clipping_chunks': 0,
        'average_rms_db': 0,
    }
    
    report = f"📊 Analysis for project '{project_name}':\n"
    all_rms = []
    
    for chunk in chunks:
        try:
            audio, sr = librosa.load(chunk['path'], sr=None)
            level = analyze_audio_level(audio, sr)
            all_rms.append(level['rms_db'])
            
            if level['rms_db'] < -60:
                metrics['silent_chunks'] += 1
            if level['peak_db'] > -0.1:
                metrics['clipping_chunks'] += 1
        except:
            continue
            
    if all_rms:
        metrics['average_rms_db'] = np.mean(all_rms)
        
    report += f"• Total Chunks: {metrics['total_chunks']}\n"
    report += f"• Silent Chunks: {metrics['silent_chunks']}\n"
    report += f"• Clipping Chunks: {metrics['clipping_chunks']}\n"
    report += f"• Avg Volume: {metrics['average_rms_db']:.1f} dB RMS\n"
    
    return report, metrics

def create_continuous_playback_audio(project_name):
    """Create a temporary continuous audio file for the Listen & Edit tab"""
    if not project_name or project_name == "No projects found":
        return (None, []), "No project selected"
        
    chunks = get_project_chunks(project_name)
    if not chunks:
        return (None, []), "No chunks found"
        
    try:
        audio_list = []
        timings = []
        current_time = 0.0
        sample_rate = 24000
        
        project_dir = os.path.join("audiobook_projects", project_name)
        metadata = load_project_metadata(project_dir)
        
        for i, chunk in enumerate(chunks):
            data, sr = sf.read(chunk['path'])
            audio_list.append(data)
            sample_rate = sr
            
            duration = len(data) / sr
            chunk_text = metadata['chunks'][i] if metadata and i < len(metadata['chunks']) else f"Chunk {i+1} audio"
            
            timings.append({
                'chunk_num': i + 1,
                'start_time': current_time,
                'end_time': current_time + duration,
                'text': chunk_text
            })
            current_time += duration
            
        full_audio = np.concatenate(audio_list)
        temp_file = os.path.join("audiobook_projects", project_name, f"temp_continuous_{int(time.time())}.wav")
        # Ensure dir exists
        os.makedirs(os.path.dirname(temp_file), exist_ok=True)
        sf.write(temp_file, full_audio, sample_rate)
        
        return (temp_file, timings), f"Created continuous playback ({current_time:.1f}s)"
    except Exception as e:
        return (None, []), f"Error: {str(e)}"

def get_chunk_info_for_pagination(project_name, page=1, page_size=10):
    """Get chunks for a specific page in Production Studio"""
    chunks = get_project_chunks(project_name)
    if not chunks:
        return [], 0
    
    total_chunks = len(chunks)
    total_pages = (total_chunks + page_size - 1) // page_size
    
    start_idx = (page - 1) * page_size
    end_idx = min(start_idx + page_size, total_chunks)
    
    page_chunks = chunks[start_idx:end_idx]
    return page_chunks, total_pages

def save_visual_trim_to_file(project_name, chunk_idx, start_time, end_time):
    """Save a trimmed version of a chunk based on selection"""
    if not project_name or project_name == "No projects found":
        return "❌ No project selected"
        
    project_dir = os.path.join("audiobook_projects", project_name)
    filename = f"{project_name}_{chunk_idx:03d}.wav"
    filepath = os.path.join(project_dir, filename)
    
    if not os.path.exists(filepath):
        return f"❌ File not found: {filename}"
        
    try:
        audio, sr = librosa.load(filepath, sr=None)
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        trimmed = audio[start_sample:end_sample]
        
        # Backup old first
        shutil.copy2(filepath, filepath + ".trim_bak")
        sf.write(filepath, trimmed, sr)
        
        return f"✅ Chunk {chunk_idx} trimmed successfully ({end_time - start_time:.2f}s)"
    except Exception as e:
        return f"❌ Trim failed: {str(e)}"


# --- Creation Wrappers for Gradio ---

def create_audiobook_wrapper(model, text, voice_path, voice, project, resume):
    """Wrapper for gr.Button.click"""
    if not text or not project:
        return None, "❌ Text and Project Name are required"
        
    result = create_audiobook(
        model=model,
        text_content=text,
        voice_library_path=voice_path,
        selected_voice=voice,
        project_name=project,
        resume=resume
    )
    
    if result[0] is None:
        return None, result[1]
    
    return result[0], result[1]

def create_multi_voice_audiobook_with_assignments_wrapper(model, text, voice_path, project):
    """Wrapper for multi-voice creation using automatic assignment based on tags"""
    if not text or not project:
        return None, "❌ Text and Project Name are required"
        
    # In this implementation, assignments are handled by matching tag names to library voices
    profiles = get_voice_profiles(voice_path)
    voice_map = {p['name']: p['name'] for p in profiles}
    
    # Check if all tags have corresponding voices
    segments = parse_multi_voice_text(text)
    missing_voices = []
    for voice, _ in segments:
        if voice and voice not in voice_map:
            missing_voices.append(voice)
            
    if missing_voices:
        missing_str = ", ".join(list(set(missing_voices)))
        return None, f"❌ Missing voices in library for tags: {missing_str}"
    
    # Call the actual creation logic
    # Note: We use the same create_audiobook logic but it needs to handle voice switches
    
    project_dir = os.path.join("audiobook_projects", project)
    os.makedirs(project_dir, exist_ok=True)
    
    audio_segments = []
    sample_rate = 24000
    
    for i, (voice_tag, seg_text) in enumerate(segments):
        print(f"🎤 Processing segment {i+1}/{len(segments)} with voice: {voice_tag}")
        voice_cfg = get_voice_config(voice_path, voice_tag)
        
        wav = generate_with_retry(
            model,
            seg_text,
            voice_cfg['audio_file'],
            voice_cfg['exaggeration'],
            voice_cfg['temperature'],
            voice_cfg['cfg_weight']
        )
        audio_np = wav.squeeze(0).cpu().numpy()
        audio_segments.append(audio_np)
        sample_rate = getattr(model, "sr", 24000) if model else 24000
        
    combined = np.concatenate(audio_segments)
    output_path = os.path.join(project_dir, f"{project}_preview.wav")
    sf.write(output_path, combined, sample_rate)
    
    return (sample_rate, combined), f"✅ Multi-voice audiobook created with {len(segments)} segments"

def analyze_multi_voice_wrapper(text):
    """Wrapper for text analysis"""
    success, msg, stats = validate_multi_voice_text(text)
    if not success:
        return f"<div class='audiobook-status'>{msg}</div>"
    
    html = "<div class='voice-status'>📚 Characters detected:<ul>"
    for voice, words in stats.items():
        html += f"<li><strong>{voice}:</strong> {words:,} words</li>"
    html += "</ul></div>"
    return html

def load_continuous_audio_wrapper(project_name):
    """Wrapper to load project and return continuous audio + initial timing info"""
    result, msg = create_continuous_playback_audio(project_name)
    if not result or result[0] is None:
        return None, f"<div class='audiobook-status'>{msg}</div>", "No text loaded"
    
    file_path, timings = result
    first_chunk_text = timings[0]['text'] if timings else "No text"
    
    return file_path, f"<div class='config-status'>{msg}</div>", first_chunk_text

def update_chunk_display(project_name, chunk_idx):
    """Update text display when chunk index changes"""
    if not project_name or project_name == "No projects found":
        return "No project selected"
        
    project_dir = os.path.join("audiobook_projects", project_name)
    metadata = load_project_metadata(project_dir)
    if metadata and 0 < chunk_idx <= len(metadata['chunks']):
        return metadata['chunks'][int(chunk_idx)-1]
    return "Chunk not found"

def list_chunks_html(project_name):
    """Generate HTML table of chunks"""
    chunks = get_project_chunks(project_name)
    if not chunks:
        return "<div class='voice-status'>No chunks found</div>"
        
    html = "<table style='width:100%; border-collapse: collapse;'>"
    html += "<tr style='background: #333; color: white;'><th>#</th><th>Filename</th><th>Size</th><th>Action</th></tr>"
    for c in chunks:
        size = os.path.getsize(c['path']) / 1024
        html += f"<tr><td>{c['index']}</td><td>{c['filename']}</td><td>{size:.1f} KB</td><td>Play</td></tr>"
    html += "</table>"
    return html

# Custom CSS
css = """
.voice-card {
    border: 1px solid #ddd;
    border-radius: 8px;
    padding: 16px;
    margin: 8px 0;
    background: #f9f9f9;
}
.tab-nav {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 10px;
    border-radius: 8px 8px 0 0;
}
.voice-library-header {
    background: linear-gradient(90deg, #f093fb 0%, #f5576c 100%);
    color: white;
    padding: 15px;
    border-radius: 8px;
    margin-bottom: 15px;
    text-align: center;
}
.voice-status {
    background: linear-gradient(135deg, #1e3a8a 0%, #312e81 100%);
    color: white;
    border-radius: 6px;
    padding: 12px;
    margin: 5px 0;
    box-shadow: 0 2px 4px rgba(0,0,0,0.2);
    font-weight: 500;
}
.config-status {
    background: linear-gradient(135deg, #059669 0%, #047857 100%);
    color: white;
    border-radius: 6px;
    padding: 10px;
    margin: 5px 0;
    font-size: 0.9em;
    box-shadow: 0 2px 4px rgba(0,0,0,0.2);
    font-weight: 500;
}
.audiobook-header {
    background: linear-gradient(90deg, #8b5cf6 0%, #06b6d4 100%);
    color: white;
    padding: 12px;
    border-radius: 8px;
    margin-bottom: 15px;
    text-align: center;
}
.file-status {
    background: linear-gradient(135deg, #b45309 0%, #92400e 100%);
    color: white;
    border-radius: 6px;
    padding: 12px;
    margin: 5px 0;
    box-shadow: 0 2px 4px rgba(0,0,0,0.2);
    font-weight: 500;
}
.audiobook-status {
    background: linear-gradient(135deg, #6d28d9 0%, #5b21b6 100%);
    color: white;
    border-radius: 6px;
    padding: 15px;
    margin: 10px 0;
    text-align: center;
    box-shadow: 0 2px 4px rgba(0,0,0,0.2);
    font-weight: 500;
}
.instruction-box {
    background: linear-gradient(135deg, #1f2937 0%, #111827 100%) !important;
    color: #e5e7eb !important;
    border-left: 5px solid #3b82f6 !important;
    padding: 20px;
    border-radius: 12px;
    margin-top: 25px;
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
}
.audiobook-header h3 {
    font-size: 1.8em;
    font-weight: 700;
    margin-bottom: 5px;
}
.audiobook-header p {
    font-size: 1.1em;
    opacity: 0.9;
}
gradio-app {
    background-color: #0f172a !important;
}
.gr-button-primary {
    background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
    border: none !important;
}
.gr-button-primary:hover {
    background: linear-gradient(135deg, #60a5fa 0%, #3b82f6 100%) !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
}
.gr-tab-item {
    border-radius: 12px !important;
    padding: 20px !important;
}
"""

# Load the saved voice library path
SAVED_VOICE_LIBRARY_PATH = load_config()

# [Original metadata functions here - omitted for brevity, logic unchanged]
# ...

with gr.Blocks(css=css, title="Chatterbox TTS - Audiobook Edition") as demo:
    model_state = gr.State(None)
    voice_library_path_state = gr.State(SAVED_VOICE_LIBRARY_PATH)
    
    gr.HTML("""
    <div class="voice-library-header">
        <h1>🎧 Chatterbox TTS - Audiobook Edition</h1>
        <p>Professional voice cloning for audiobook creation</p>
    </div>
    """)
    
    with gr.Tabs():
        
        # Enhanced TTS Tab with Voice Selection
        with gr.TabItem("🎤 Text-to-Speech", id="tts"):
            with gr.Row():
                with gr.Column():
                    text = gr.Textbox(
                        value="Welcome to Chatterbox TTS Audiobook Edition. This tool will help you create amazing audiobooks with consistent character voices.",
                        label="Text to synthesize",
                        lines=3
                    )
                    
                    # Language selection dropdown (only shown if multilingual supported)
                    if MULTILINGUAL_SUPPORTED:
                        language_selector = gr.Dropdown(
                            choices=get_language_choices(),
                            value="en",
                            label=f"🎭 Language Selection ({get_supported_languages_count()} supported)",
                            info="Select the target language for speech synthesis"
                        )
                    else:
                        language_selector = gr.Dropdown(
                            choices=[("English (en)", "en")],
                            value="en",
                            label="🎭 Language",
                            interactive=False,
                            info="English-only mode (install multilingual model for more languages)"
                        )

                    # Connect the language change handler
                    language_selector.change(
                        fn=on_language_change,
                        inputs=[language_selector],
                        outputs=[text],
                        show_progress=False
                    )

                    # Voice Selection Section
                    with gr.Group():
                        gr.HTML("<h4>🎭 Voice Selection</h4>")
                        tts_voice_selector = gr.Dropdown(
                            choices=get_voice_choices(SAVED_VOICE_LIBRARY_PATH),
                            label="Choose Voice",
                            value=None,
                            info="Select a saved voice profile or use manual input"
                        )
                        
                        # Voice status display
                        tts_voice_status = gr.HTML(
                            "<div class='voice-status'>📝 Manual input mode - upload your own audio file below</div>"
                        )
                    
                    # Audio input (conditionally visible)
                    ref_wav = gr.Audio(
                        sources=["upload", "microphone"], 
                        type="numpy", 
                        label="Reference Audio File (Manual Input)", 
                        value=None,
                        visible=True
                    )
                    
                    with gr.Row():
                        exaggeration = gr.Slider(
                            0.25, 2, step=.05, 
                            label="Exaggeration (Neutral = 0.5)", 
                            value=.5
                        )
                        cfg_weight = gr.Slider(
                            0.2, 1, step=.05, 
                            label="CFG/Pace", 
                            value=0.5
                        )

                    with gr.Accordion("⚙️ Advanced Options", open=False):
                        seed_num = gr.Number(value=0, label="Random seed (0 for random)")
                        temp = gr.Slider(0.05, 5, step=.05, label="Temperature", value=.8)
                        min_p_slider = gr.Slider(0.01, 0.5, step=0.01, label="Min-P", value=0.05)
                        top_p_slider = gr.Slider(0.1, 1.0, step=0.05, label="Top-P", value=1.0)
                        repetition_penalty_slider = gr.Slider(1.0, 2.0, step=0.1, label="Repetition Penalty", value=1.2)

                    with gr.Row():
                        run_btn = gr.Button("🎵 Generate Speech", variant="primary", size="lg")
                        refresh_voices_btn = gr.Button("🔄 Refresh Voices", size="sm")

                with gr.Column():
                    audio_output = gr.Audio(label="Generated Audio")
                    
                    gr.HTML("""
                    <div class="instruction-box">
                        <h4>💡 TTS Tips:</h4>
                        <ul>
                            <li><strong>Voice Selection:</strong> Choose a saved voice for consistent character voices</li>
                            <li><strong>Reference Audio:</strong> 10-30 seconds of clear speech works best</li>
                            <li><strong>Exaggeration:</strong> 0.3-0.7 for most voices, higher for dramatic effect</li>
                            <li><strong>CFG/Pace:</strong> Lower values = slower, more deliberate speech</li>
                            <li><strong>Temperature:</strong> Higher values = more variation, lower = more consistent</li>
                        </ul>
                    </div>
                    """)

        # [Original Voice Library Tab - Code Unchanged]
        with gr.TabItem("📚 Voice Library", id="voices"):
            # ... [Same code as original] ...
            with gr.Row():
                with gr.Column(scale=1):
                    gr.HTML("<h3>🎭 Voice Management</h3>")
                    with gr.Group():
                        gr.HTML("<h4>📁 Library Settings</h4>")
                        voice_library_path = gr.Textbox(value=SAVED_VOICE_LIBRARY_PATH, label="Voice Library Folder")
                        update_path_btn = gr.Button("💾 Save & Update Library Path", size="sm")
                        config_status = gr.HTML(f"<div class='config-status'>📂 Current library: {SAVED_VOICE_LIBRARY_PATH}</div>")
                    with gr.Group():
                        gr.HTML("<h4>🎯 Select Voice</h4>")
                        voice_dropdown = gr.Dropdown(choices=[], label="Saved Voice Profiles", value=None)
                        with gr.Row():
                            load_voice_btn = gr.Button("📥 Load Voice", size="sm")
                            refresh_btn = gr.Button("🔄 Refresh", size="sm")
                            delete_voice_btn = gr.Button("🗑️ Delete", size="sm", variant="stop")
                with gr.Column(scale=2):
                    gr.HTML("<h3>🎙️ Voice Testing & Configuration</h3>")
                    with gr.Group():
                        voice_name = gr.Textbox(label="Voice Name")
                        voice_display_name = gr.Textbox(label="Display Name")
                        voice_description = gr.Textbox(label="Description", lines=2)
                    with gr.Group():
                        voice_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Reference Audio")
                        with gr.Row():
                            voice_exaggeration = gr.Slider(0.25, 2, step=.05, label="Exaggeration", value=0.5)
                            voice_cfg = gr.Slider(0.2, 1, step=.05, label="CFG/Pace", value=0.5)
                            voice_temp = gr.Slider(0.05, 5, step=.05, label="Temperature", value=0.8)
                    with gr.Group():
                        gr.HTML("<h4>🎛️ Advanced Voice Parameters</h4>")
                        with gr.Row():
                            voice_min_p = gr.Slider(0.01, 0.5, step=0.01, label="Min-P", value=0.05)
                            voice_top_p = gr.Slider(0.1, 1.0, step=0.05, label="Top-P (Nucleus)", value=1.0)
                            voice_repetition_penalty = gr.Slider(1.0, 2.0, step=0.1, label="Repetition Penalty", value=1.2)
                    with gr.Group():
                        gr.HTML("<h4>🎚️ Volume Normalization</h4>")
                        enable_voice_normalization = gr.Checkbox(label="Enable Volume Normalization", value=False)
                        with gr.Row():
                            volume_preset_dropdown = gr.Dropdown(choices=[("📚 Audiobook Standard (-18 dB)", "audiobook"), ("🎙️ Podcast Standard (-16 dB)", "podcast"), ("📺 Broadcast Standard (-23 dB)", "broadcast"), ("🎛️ Custom Level", "custom")], label="Volume Preset", value="audiobook")
                            target_volume_level = gr.Slider(-30.0, -6.0, step=0.5, label="Target Level (dB RMS)", value=-18.0)
                        volume_status = gr.HTML("<div class='voice-status'>🔧 Volume normalization disabled</div>")
                    with gr.Group():
                        test_text = gr.Textbox(value="Hello, this is a test.", label="Test Text")
                        with gr.Row():
                            test_voice_btn = gr.Button("🎵 Test Voice", variant="secondary")
                            save_voice_btn = gr.Button("💾 Save Voice Profile", variant="primary")
                        test_audio_output = gr.Audio(label="Test Audio Output")
                        voice_status = gr.HTML("<div class='voice-status'>Ready to test and save voices...</div>")

        # [Original VC Tab - Code Unchanged]
        with gr.TabItem("🔄 VC to VC", id="vc2vc"):
            with gr.Row():
                with gr.Column():
                    vc_src_audio = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Input audio file")
                    with gr.Group():
                        vc_voice_selector = gr.Dropdown(choices=get_audiobook_voice_choices(SAVED_VOICE_LIBRARY_PATH), label="Select Voice", value=None)
                        vc_refresh_voices_btn = gr.Button("🔄 Refresh Voices", size="sm")
                        vc_voice_info = gr.HTML("<div class='voice-status'>🎭 Select a voice to see details</div>")
                    vc_target_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Target voice audio file", value=None)
                    vc_run_btn = gr.Button("🔄 Convert Voice", variant="primary")
                with gr.Column():
                    vc_audio_output = gr.Audio(label="Converted Audio")
                    vc_download_file = gr.File(label="📥 Download Converted Audio", visible=False)

        # [Original Audiobook Single Tab - Code Unchanged]

        with gr.TabItem("📖 Audiobook Creation - Single Sample", id="audiobook_single"):
            gr.HTML("<div class='audiobook-header'><h3>📖 Create Single-Voice Audiobook</h3><p>Convert large text files into professional audiobooks</p></div>")
            
            with gr.Row():
                with gr.Column(scale=2):
                    audiobook_text = gr.Textbox(label="Full Text Content", lines=15, placeholder="Paste your book text here...")
                    audiobook_file_upload = gr.File(label="📄 Or Upload Text File (.txt)")
                
                with gr.Column(scale=1):
                    with gr.Group():
                        gr.HTML("<h4>🎯 Voice Selection</h4>")
                        audiobook_voice_selector = gr.Dropdown(
                            choices=get_audiobook_voice_choices(SAVED_VOICE_LIBRARY_PATH), 
                            label="Narrator Voice"
                        )
                        audiobook_voice_refresh = gr.Button("🔄 Refresh Voices", size="sm")
                    
                    with gr.Group():
                        gr.HTML("<h4>📁 Project Settings</h4>")
                        project_name = gr.Textbox(label="Project Name", value="my_audiobook")
                        resume_checkbox = gr.Checkbox(label="Resume Project", info="Continue from last saved chunk", value=False)
                    
                    with gr.Group():
                        gr.HTML("<h4>🎛️ Creation Controls</h4>")
                        create_audiobook_btn = gr.Button("🎵 Create Audiobook", variant="primary", size="lg")
                        single_project_progress = gr.HTML("<div class='audiobook-status'>Ready to start...</div>")
            
            with gr.Row():
                audiobook_output = gr.Audio(label="Preview Sample (First 3 Chunks)")
                with gr.Column():
                    download_project_btn = gr.Button("📥 Combine & Download Full Project")
                    download_status = gr.HTML("")
        
        # [Original Multi-Voice Tab - Code Unchanged]

        with gr.TabItem("🎭 Audiobook Creation - Multi-Sample", id="audiobook_multi"):
            gr.HTML("<div class='audiobook-header'><h3>🎭 Create Multi-Voice Audiobook</h3><p>Assign different voices to different characters using tags</p></div>")
            
            with gr.Row():
                with gr.Column(scale=2):
                    multi_text = gr.Textbox(
                        label="Text with Voice Tags", 
                        placeholder="[Narrator] Once upon a time...\n[Alice] Hello! she said.",
                        lines=15
                    )
                    multi_file_upload = gr.File(label="📄 Upload Tagged Text (.txt)")
                
                with gr.Column(scale=1):
                    gr.HTML("<h4>👥 Character Setup</h4>")
                    analyze_multi_btn = gr.Button("🔍 Analyze Characters")
                    character_stats = gr.HTML("<div class='voice-status'>Analysis not run yet</div>")
                    
                    with gr.Group():
                        gr.HTML("<h4>📁 Project Settings</h4>")
                        multi_project_name = gr.Textbox(label="Project Name", value="multi_voice_book")
                        
                    with gr.Group():
                        gr.HTML("<h4>🎛️ Creation Controls</h4>")
                        create_multi_audiobook_btn = gr.Button("🎵 Create Multi-Voice Audiobook", variant="primary", size="lg")
                        multi_project_progress = gr.HTML("<div class='audiobook-status'>Ready to start...</div>")
            
            with gr.Row():
                multi_audio_output = gr.Audio(label="Result Preview")
                with gr.Column():
                    download_multi_btn = gr.Button("📥 Combine & Download Multi-Voice Book")
                    multi_download_status = gr.HTML("")
            
            with gr.Accordion("💡 Instructions for Multi-Voice", open=False):
                gr.Markdown("""
                ### How to use:
                1. Use tags like `[CharacterName]` before dialogue.
                2. Use `[Narrator]` (or any specific name) for narration.
                3. Click **Analyze Characters** to see detected voices.
                4. The system will look for voices in your library that match the tag names.
                """)
             
        # [Original Production Studio Tab - Code Unchanged]

        with gr.TabItem("🎬 Production Studio", id="production_studio"):
            gr.HTML("<div class='audiobook-header'><h3>🎬 Production Studio</h3><p>Polish your audiobook: clean audio, edit chunks, and listen to the final product</p></div>")
            
            with gr.Tabs():
                # Sub-tab 1: Clean Samples
                with gr.TabItem("🧹 Clean Samples", id="clean_samples"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            clean_project_dropdown = gr.Dropdown(choices=get_project_choices(), label="Select Project to Clean")
                            refresh_clean_projects_btn = gr.Button("🔄 Refresh List", size="sm")
                            
                            with gr.Group():
                                gr.HTML("<h4>🧼 Cleaning Options</h4>")
                                silence_threshold = gr.Slider(-60.0, -30.0, value=-50.0, step=1.0, label="Silence Threshold (dB)")
                                min_silence_duration = gr.Slider(0.1, 1.0, value=0.5, step=0.1, label="Min Silence Duration (s)")
                                auto_clean_btn = gr.Button("🚀 Auto-Remove Dead Space", variant="primary")
                        
                        with gr.Column(scale=2):
                            analyze_quality_btn = gr.Button("📊 Analyze Audio Quality")
                            quality_report = gr.Markdown("Analysis report will appear here...")
                            clean_status = gr.HTML("<div class='audiobook-status'>Ready...</div>")

                # Sub-tab 2: Listen & Edit
                with gr.TabItem("🎧 Listen & Edit", id="listen_edit"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            edit_project_dropdown = gr.Dropdown(choices=get_project_choices(), label="Select Project")
                            load_project_edit_btn = gr.Button("📂 Load for Editing", variant="primary")
                            
                            edit_chunk_index = gr.Number(label="Chunk Number to Edit", value=1, precision=0)
                            edit_chunk_btn = gr.Button("🔄 Regenerate Chunk")
                            
                            edit_status = gr.HTML("<div class='audiobook-status'>Select a project to start</div>")
                            
                        with gr.Column(scale=2):
                            continuous_audio = gr.Audio(label="Continuous Playback (Full Project)")
                            with gr.Accordion("📝 Chunk Details", open=True):
                                chunk_text_display = gr.Textbox(label="Current Chunk Text", lines=5, interactive=False)
                            
                            with gr.Row():
                                jump_to_chunk_btn = gr.Button("🎯 Jump to Chunk", size="sm")
                                save_trim_btn = gr.Button("✂️ Save Current Trim", size="sm")
                    
                    with gr.Accordion("💡 Listen & Edit Tips", open=False):
                        gr.Markdown("""
                        - **Continuous Playback:** Listen to your entire project in one go.
                        - **Regeneration:** If a certain part sounds off, note the chunk number and click 'Regenerate Chunk'.
                        - **Text View:** The text of the currently selected chunk is shown for reference.
                        """)
                
                # Sub-tab 3: Chunk Manager
                with gr.TabItem("📂 Chunk Manager", id="chunk_manager"):
                    with gr.Row():
                        manager_project_dropdown = gr.Dropdown(choices=get_project_choices(), label="Select Project")
                        load_manager_btn = gr.Button("📂 View Chunks")
                    
                    chunk_list_display = gr.HTML("<div class='voice-status'>Load a project to see chunks</div>")

    # --- Load Events & Handlers ---

    # 1. Load initial model
    demo.load(fn=load_model, inputs=[], outputs=model_state)
    
    # 2. Refresh lists
    demo.load(fn=lambda: refresh_voice_list(SAVED_VOICE_LIBRARY_PATH), inputs=[], outputs=voice_dropdown)
    demo.load(fn=lambda: refresh_voice_choices(SAVED_VOICE_LIBRARY_PATH), inputs=[], outputs=tts_voice_selector)

    # 3. TTS Tab Handlers
    tts_voice_selector.change(
        fn=lambda path, voice: load_voice_for_tts(path, voice),
        inputs=[voice_library_path_state, tts_voice_selector],
        outputs=[ref_wav, exaggeration, cfg_weight, temp, ref_wav, tts_voice_status]
    )

    refresh_voices_btn.click(
        fn=lambda path: refresh_voice_choices(path),
        inputs=voice_library_path_state,
        outputs=tts_voice_selector
    )

    # UPDATED: Generate Speech Button Handler (includes language_selector)
    run_btn.click(
        fn=generate,
        inputs=[
            model_state,
            text,
            ref_wav,
            exaggeration,
            temp,
            seed_num,
            cfg_weight,
            language_selector,  # Added Language Selector
            min_p_slider,
            top_p_slider,
            repetition_penalty_slider
        ],
        outputs=audio_output,
    )

    # ... [Remaining handlers for Voice Library, VC, Audiobook, etc. - maintained] ...
    # Voice Library Handlers
    update_path_btn.click(fn=update_voice_library_path, inputs=voice_library_path, outputs=[voice_library_path_state, config_status, voice_dropdown, tts_voice_selector, gr.Dropdown()]) # Dummy drop
    refresh_btn.click(fn=lambda path: (refresh_voice_list(path), refresh_voice_choices(path), refresh_audiobook_voice_choices(path)), inputs=voice_library_path_state, outputs=[voice_dropdown, tts_voice_selector, gr.Dropdown()])
    load_voice_btn.click(fn=lambda path, name: load_voice_profile(path, name), inputs=[voice_library_path_state, voice_dropdown], outputs=[voice_audio, voice_exaggeration, voice_cfg, voice_temp, voice_min_p, voice_top_p, voice_repetition_penalty, voice_status])
    # Test/Save Voice
    test_voice_btn.click(fn=lambda model, text, audio, exag, temp, cfg, min_p, top_p, rep: generate(model, text, audio, exag, temp, 0, cfg, "en", min_p, top_p, rep), inputs=[model_state, test_text, voice_audio, voice_exaggeration, voice_temp, voice_cfg, voice_min_p, voice_top_p, voice_repetition_penalty], outputs=test_audio_output)
    save_voice_btn.click(fn=save_voice_profile, inputs=[voice_library_path_state, voice_name, voice_display_name, voice_description, voice_audio, voice_exaggeration, voice_cfg, voice_temp, enable_voice_normalization, target_volume_level, voice_min_p, voice_top_p, voice_repetition_penalty], outputs=voice_status)
    delete_voice_btn.click(fn=delete_voice_profile, inputs=[voice_library_path_state, voice_dropdown], outputs=[voice_status, voice_dropdown])


    # VC Handlers
    vc_run_btn.click(fn=generate_vc, inputs=[vc_src_audio, vc_voice_selector, vc_target_audio], outputs=[vc_audio_output, vc_download_file]).then(fn=lambda p: gr.update(visible=bool(p)), inputs=vc_download_file, outputs=vc_download_file)
    vc_refresh_voices_btn.click(fn=lambda path: refresh_audiobook_voice_choices(path), inputs=voice_library_path_state, outputs=vc_voice_selector)
    vc_voice_selector.change(fn=lambda vn, path: get_voice_info_html(vn, path), inputs=[vc_voice_selector, voice_library_path_state], outputs=vc_voice_info)

    # 4. Audiobook Single Handlers
    audiobook_voice_refresh.click(fn=lambda path: refresh_audiobook_voice_choices(path), inputs=voice_library_path_state, outputs=audiobook_voice_selector)
    audiobook_file_upload.change(fn=load_text_file, inputs=audiobook_file_upload, outputs=[audiobook_text, single_project_progress])
    
    create_audiobook_btn.click(
        fn=create_audiobook_wrapper,
        inputs=[model_state, audiobook_text, voice_library_path_state, audiobook_voice_selector, project_name, resume_checkbox],
        outputs=[audiobook_output, single_project_progress]
    )
    
    download_project_btn.click(fn=lambda p: combine_project_audio_chunks(p), inputs=project_name, outputs=[download_status, download_status])

    # 5. Audiobook Multi Handlers
    analyze_multi_btn.click(fn=analyze_multi_voice_wrapper, inputs=multi_text, outputs=character_stats)
    multi_file_upload.change(fn=load_text_file, inputs=multi_file_upload, outputs=[multi_text, multi_project_progress])
    
    create_multi_audiobook_btn.click(
        fn=create_multi_voice_audiobook_with_assignments_wrapper,
        inputs=[model_state, multi_text, voice_library_path_state, multi_project_name],
        outputs=[multi_audio_output, multi_project_progress]
    )

    # 6. Production Studio Handlers
    refresh_clean_projects_btn.click(fn=refresh_project_dropdown, outputs=clean_project_dropdown)
    analyze_quality_btn.click(fn=analyze_project_audio_quality, inputs=clean_project_dropdown, outputs=quality_report)
    auto_clean_btn.click(fn=auto_remove_dead_space, inputs=[clean_project_dropdown, silence_threshold, min_silence_duration], outputs=[clean_status, gr.State(0), gr.State([])])

    load_project_edit_btn.click(fn=load_continuous_audio_wrapper, inputs=edit_project_dropdown, outputs=[continuous_audio, edit_status, chunk_text_display])
    edit_chunk_index.change(fn=update_chunk_display, inputs=[edit_project_dropdown, edit_chunk_index], outputs=chunk_text_display)
    edit_chunk_btn.click(fn=regenerate_chunk, inputs=[model_state, edit_project_dropdown, edit_chunk_index, voice_library_path_state], outputs=[continuous_audio, edit_status])

    load_manager_btn.click(fn=list_chunks_html, inputs=manager_project_dropdown, outputs=chunk_list_display)

if __name__ == "__main__":
    demo.queue(
        max_size=50,
        default_concurrency_limit=1,
    ).launch(share=True)