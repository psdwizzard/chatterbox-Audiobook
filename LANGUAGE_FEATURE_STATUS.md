# 🎭 Language Selection Feature - Installation Summary

## ✅ Completed Steps

### 1. Backend Components Created
- ✅ **Created** `src/chatterbox/mtl_tts.py` - Multilingual TTS model supporting 23 languages
- ✅ **Created** `src/audiobook/language_config.py` - Language configuration and helper functions  
- ✅ **Updated** `src/chatterbox/models/t3/modules/t3_config.py` - Added multilingual configuration support
- ✅ **Copied** MTLTokenizer from source chatterbox to enable multilingual tokenization
- ✅ **Updated** `src/chatterbox/models/tokenizers/__init__.py` - Added MTLTokenizer export

### 2. Main App Updates (Partial)
- ✅ **Updated** imports section in `gradio_tts_app_audiobook.py` to load multilingual modules
- ⚠️ **Pending** - Model loading functions need manual update
- ⚠️ **Pending** - Gradio UI needs language dropdown added
- ⚠️ **Pending** - Generate functions need language_id parameter

---

## 🔧 Remaining Manual Steps

### Step 1: Update Model Loading Functions

Find the `load_model()` function (around line 235) and replace it with:

```python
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
```

### Step 2: Add Language Dropdown to Gradio UI

In the TTS tab creation section (search for `gr.Textbox` with label containing "Text to"), add this AFTER the text input:

```python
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
```

### Step 3: Add Language Change Handler

Add this function near other UI helper functions:

```python
def on_language_change(selected_lang):
    """Update sample text when language changes"""
    if MULTILINGUAL_SUPPORTED and selected_lang:
        return get_default_text(selected_lang)
    return ""

# Connect the handler to the dropdown
language_selector.change(
    fn=on_language_change,
    inputs=[language_selector],
    outputs=[text_input_component],  # Replace with actual text component name
    show_progress=False
)
```

### Step 4: Update Generate Function Signature

Find the `generate()` function and add `language_id="en"` parameter:

```python
def generate(model, text, audio_prompt_path, exaggeration, temperature, seed_num, cfgw, 
             language_id="en", min_p=0.05, top_p=1.0, repetition_penalty=1.2):
```

Then update the model.generate() call to include language_id:

```python
# Check if model is multilingual
is_mtl = hasattr(model, '__class__') and model.__class__.__name__ == 'ChatterboxMultilingualTTS'

if is_mtl:
    wav = model.generate(
        text_segment,
        language_id=language_id,  # Add this line
        audio_prompt_path=audio_prompt_path,
        exaggeration=exaggeration,
        temperature=temperature,
        cfg_weight=cfgw,
        min_p=min_p,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
else:
    # English-only model (existing code)
    conds = model.prepare_conditionals(audio_prompt_path, exaggeration)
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
```

### Step 5: Update Button Click Handler

Find the generate button's `.click()` handler and add `language_selector` to inputs:

```python
generate_button.click(
    fn=generate,
    inputs=[
        model_state,  # or however model is passed
        text_input,
        audio_input,
        exaggeration_slider,
        temperature_slider,
        seed_number,
        cfg_weight_slider,
        language_selector,  # ADD THIS LINE
        min_p_slider,
        top_p_slider,
        repetition_penalty_slider
    ],
    outputs=[audio_output]
)
```

---

##  23 Supported Languages

Arabic (ar), Danish (da), German (de), Greek (el), **English (en)**, Spanish (es), 
Finnish (fi), French (fr), Hebrew (he), Hindi (hi), Italian (it), Japanese (ja), 
Korean (ko), Malay (ms), Dutch (nl), Norwegian (no), Polish (pl), Portuguese (pt), 
Russian (ru), Swedish (sv), Swahili (sw), Turkish (tr), Chinese (zh)

---

## 📦 Required Model Files

The multilingual model will auto-download these files to `models/` on first use:
- `t3_mtl23ls_v2.safetensors` (~1.5GB)
- `grapheme_mtl_merged_expanded_v1.json` (tokenizer)
- `Cangjie5_TC.json` (Chinese support)
- `ve.pt`, `s3gen.pt` (shared with English model)

---

## 🧪 Testing

1. Launch the app: `launch_audiobook.bat`
2. Check console for: "✅ Multilingual model loaded (23 languages)"
3. In the UI, select a different language from the dropdown
4. The sample text should auto-update to that language
5. Upload a reference voice or use default
6. Click Generate to test TTS in the selected language

---

## 🔄 Fallback Behavior

- If multilingual model files are missing: Falls back to English-only mode
- If selected language is unsupported: Defaults to English
- If language dropdown is disabled: Running in English-only mode

---

## 🆘 Troubleshooting

**"ℹ️ Multilingual TTS not available"**
- The required model files haven't been downloaded yet
- They will download automatically on first use
- Or check if `src/chatterbox/mtl_tts.py` exists

**"ModuleNotFoundError: No module named 'src.audiobook.language_config'"**
- Verify `src/audiobook/language_config.py` exists
- Check file permissions

**Language dropdown shows only English**
- `MULTILINGUAL_SUPPORTED = False` - check import errors in console
- Model files may not have downloaded successfully

---

## 📄 Files Modified/Created

1. `src/chatterbox/mtl_tts.py` (new)
2. `src/audiobook/language_config.py` (new)
3. `src/chatterbox/models/t3/modules/t3_config.py` (modified)
4. `src/chatterbox/models/tokenizers/tokenizer.py` (copied)
5. `src/chatterbox/models/tokenizers/__init__.py` (modified)
6. `gradio_tts_app_audiobook.py` (partially modified - needs manual completion)
