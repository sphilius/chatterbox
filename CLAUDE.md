# Chatterbox TTS - Developer Documentation

## Project Overview

**Chatterbox** is Resemble AI's production-grade, open-source multilingual text-to-speech (TTS) system. Licensed under MIT, it represents a state-of-the-art approach to zero-shot voice cloning with unique emotion control capabilities across 23 languages.

**Version**: 0.1.4
**Repository**: https://github.com/resemble-ai/chatterbox
**License**: MIT
**Python Support**: 3.10+
**Platform**: Linux (primary), macOS (MPS/CPU), Windows (CUDA/CPU)

## Architecture Overview

### Core Components

```
┌─────────────────────────────────────────────────────────────┐
│                     Chatterbox Pipeline                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Text Input → Tokenizer → T3 Model → Speech Tokens         │
│                              ↑                               │
│                         Conditionals                         │
│                         (Voice + Emotion)                    │
│                                                              │
│  Speech Tokens → S3Gen → Audio Waveform → Perth Watermark  │
│                    ↑                                         │
│              Reference Audio                                 │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

#### 1. **T3 (Text-to-Speech Transformer)**
- **Base Architecture**: Llama 3 (520M parameters)
- **Purpose**: Converts text tokens to speech tokens
- **Configurations**:
  - English-only: 704 text tokens
  - Multilingual: 2352 text tokens (23 languages)
- **Key Features**:
  - Learned positional embeddings
  - Speaker conditioning via voice encoder embeddings
  - Speech prompt conditioning (150 tokens)
  - Emotion/exaggeration control
  - Classifier-Free Guidance (CFG) support
  - Perceiver resampler for efficient conditioning

**Location**: `src/chatterbox/models/t3/`

#### 2. **S3Gen (Speech Generator)**
- **Architecture**: Flow matching-based speech synthesis
- **Sample Rate**: 24kHz output
- **Purpose**: Converts speech tokens to audio waveforms
- **Components**:
  - S3Tokenizer for speech tokenization (16kHz)
  - HiFT-GAN inspired vocoder
  - Reference audio embedding system
  - Flow matching decoder (Matcha-inspired)

**Location**: `src/chatterbox/models/s3gen/`

#### 3. **Voice Encoder**
- **Purpose**: Extract speaker embeddings for voice cloning
- **Output**: 256-dimensional speaker embeddings
- **Input**: 16kHz audio (6 seconds for conditioning)
- **Based on**: Real-Time-Voice-Cloning architecture

**Location**: `src/chatterbox/models/voice_encoder/`

#### 4. **Tokenizers**
- **EnTokenizer**: English-only text tokenization (704 tokens)
- **MTLTokenizer**: Multilingual text tokenization (2352 tokens, 23 languages)
- **S3Tokenizer**: Speech tokenization at 16kHz

**Location**: `src/chatterbox/models/tokenizers/`

#### 5. **Perth Watermarker**
- **Purpose**: Responsible AI - embed imperceptible watermarks
- **Robustness**: Survives MP3 compression, editing, manipulation
- **Detection**: ~100% accuracy
- **Integration**: Automatic on all generated audio

## Project Structure

```
chatterbox/
├── src/chatterbox/          # Main package
│   ├── tts.py              # English TTS interface
│   ├── mtl_tts.py          # Multilingual TTS interface
│   ├── vc.py               # Voice conversion interface
│   └── models/             # Model implementations
│       ├── t3/             # T3 transformer model
│       ├── s3gen/          # Speech generation
│       ├── s3tokenizer/    # Speech tokenizer
│       ├── tokenizers/     # Text tokenizers
│       └── voice_encoder/  # Speaker embedding
├── example_tts.py          # TTS usage examples
├── example_vc.py           # Voice conversion examples
├── example_for_mac.py      # Mac-specific examples
├── gradio_tts_app.py       # English Gradio demo
├── multilingual_app.py     # Multilingual Gradio demo
├── gradio_vc_app.py        # Voice conversion demo
├── pyproject.toml          # Package configuration
├── README.md               # User documentation
└── CLAUDE.md               # This file
```

## Supported Languages

Arabic (ar) • Danish (da) • German (de) • Greek (el) • English (en) • Spanish (es) • Finnish (fi) • French (fr) • Hebrew (he) • Hindi (hi) • Italian (it) • Japanese (ja) • Korean (ko) • Malay (ms) • Dutch (nl) • Norwegian (no) • Polish (pl) • Portuguese (pt) • Russian (ru) • Swedish (sv) • Swahili (sw) • Turkish (tr) • Chinese (zh)

## Key Features

### Zero-Shot Voice Cloning
Provide a 3-10 second reference audio clip, and Chatterbox will synthesize speech in that voice without any training.

**Best Practices**:
- Reference audio should be clean, clear speech
- 6 seconds minimum for optimal quality
- Match language of reference to target language for best results
- For language transfer, set `cfg_weight=0.0` to avoid accent inheritance

### Emotion/Exaggeration Control
Unique feature allowing control over speech expressiveness:
- **Range**: 0.25 to 2.0
- **Neutral**: 0.5 (matches reference audio emotion)
- **Subtle**: 0.25-0.4 (more monotone)
- **Moderate**: 0.5-0.7 (natural variation)
- **Dramatic**: 0.7-1.5 (heightened emotion)
- **Extreme**: 1.5-2.0 (very expressive, may be unstable)

**Note**: Higher exaggeration tends to speed up speech. Compensate by lowering `cfg_weight` to ~0.3.

### Classifier-Free Guidance (CFG)
Controls pacing and adherence to reference style:
- **Range**: 0.0 to 1.0
- **Default**: 0.5 (balanced)
- **0.0**: Disable CFG, useful for language transfer to avoid accent
- **0.3-0.4**: Slower, more deliberate pacing
- **0.5-0.7**: Standard pacing
- **0.8-1.0**: Stronger guidance, closer to reference

### Advanced Sampling Controls

#### Temperature (0.05 - 5.0)
- Controls randomness in generation
- **Default**: 0.8
- **Lower** (0.5-0.7): More conservative, consistent
- **Higher** (1.0-2.0): More varied, creative

#### Min_P Sampling (0.0 - 1.0)
- Modern sampling method, handles high temperatures better
- **Default**: 0.05
- **Recommended**: 0.02 - 0.1
- **0.0**: Disabled
- Better than Top_P for most use cases

#### Top_P Sampling (0.0 - 1.0)
- Classic nucleus sampling
- **Default**: 1.0 (disabled)
- **Original**: 0.8
- Recommend using Min_P instead

#### Repetition Penalty (1.0 - 2.0)
- Prevents word/phrase repetition
- **Default**: 1.2 (English), 2.0 (Multilingual)
- **Higher**: More penalty against repetition

## Usage Examples

### Basic English TTS

```python
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

# Initialize model
model = ChatterboxTTS.from_pretrained(device="cuda")

# Generate with default voice
text = "Hello world! This is Chatterbox speaking."
wav = model.generate(text)
ta.save("output.wav", wav, model.sr)

# Generate with custom voice
wav = model.generate(
    text,
    audio_prompt_path="my_voice.wav",
    exaggeration=0.6,
    cfg_weight=0.5
)
ta.save("custom_voice.wav", wav, model.sr)
```

### Multilingual TTS

```python
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

# Initialize multilingual model
model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")

# French synthesis
french_text = "Bonjour! Comment allez-vous?"
wav = model.generate(french_text, language_id="fr")
ta.save("french.wav", wav, model.sr)

# Spanish with custom voice
spanish_text = "Hola, ¿cómo estás?"
wav = model.generate(
    spanish_text,
    language_id="es",
    audio_prompt_path="spanish_voice.wav",
    exaggeration=0.7,
    cfg_weight=0.3
)
ta.save("spanish.wav", wav, model.sr)
```

### Voice Conversion

```python
from chatterbox.vc import ChatterboxVC

# Initialize VC model
vc_model = ChatterboxVC.from_pretrained(device="cuda")

# Convert voice
output_wav = vc_model.generate(
    audio="source_speech.wav",
    target_voice_path="target_voice.wav"
)
ta.save("converted.wav", output_wav, vc_model.sr)
```

### Expressive/Dramatic Speech

```python
# For highly expressive speech
wav = model.generate(
    "This is absolutely incredible! I can't believe it!",
    audio_prompt_path="reference.wav",
    exaggeration=0.8,        # Higher expressiveness
    cfg_weight=0.3,          # Lower to compensate for speed
    temperature=0.9          # More variation
)
```

### Language Transfer (Cross-lingual Voice Cloning)

```python
# Clone English voice speaking French
multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")

wav = multilingual_model.generate(
    "Bonjour, comment ça va?",
    language_id="fr",
    audio_prompt_path="english_speaker.wav",
    cfg_weight=0.0  # Important: Set to 0 to avoid accent inheritance
)
```

## Model Details

### Training Data
- **Scale**: 0.5 million hours of cleaned, high-quality speech data
- **Languages**: 23 languages with balanced representation
- **Quality**: Filtered for clarity, pronunciation, and naturalness

### Model Sizes
- **T3**: ~520M parameters (Llama-based)
- **S3Gen**: Speech generation network
- **Voice Encoder**: 256-dim embeddings
- **Total**: Optimized for production deployment

### Performance Benchmarks
- **Quality**: Outperforms ElevenLabs in side-by-side evaluations
- **Latency**: Sub-200ms achievable with Resemble's hosted service
- **Stability**: Alignment-informed inference ensures consistent output
- **Watermarking**: ~100% detection accuracy with imperceptible degradation

## Technical Implementation Notes

### Device Support

```python
import torch

# Auto-detect best device
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"  # Mac M1/M2
else:
    device = "cpu"

model = ChatterboxTTS.from_pretrained(device=device)
```

### Conditionals System

The `Conditionals` dataclass manages both T3 and S3Gen conditioning:

```python
@dataclass
class Conditionals:
    t3: T3Cond       # Text-to-speech conditioning
    gen: dict        # Speech generation conditioning
```

**T3Cond** includes:
- `speaker_emb`: Voice encoder embeddings (256-dim)
- `cond_prompt_speech_tokens`: Speech tokens from reference (150 tokens)
- `emotion_adv`: Exaggeration level (1x1x1 tensor)

**Gen dict** includes:
- `prompt_token`: Reference speech tokens
- `prompt_token_len`: Length of reference tokens
- `prompt_feat`: Reference acoustic features
- `prompt_feat_len`: Length of reference features
- `embedding`: Additional embeddings

### Text Normalization

Automatic text preprocessing in `punc_norm()`:
- Capitalize first letter
- Remove multiple spaces
- Replace uncommon punctuation (ellipsis, em-dash, smart quotes)
- Add sentence-ending punctuation if missing
- Supports multilingual punctuation (CJK)

### Inference Flow

1. **Text Processing**:
   - Normalize punctuation
   - Tokenize text based on language
   - Add start/stop tokens

2. **T3 Generation**:
   - Apply speaker conditioning
   - Apply emotion/exaggeration
   - Generate speech tokens with sampling
   - Apply CFG if enabled

3. **S3Gen Synthesis**:
   - Filter invalid tokens (>6561)
   - Apply reference voice conditioning
   - Generate waveform via flow matching
   - Apply Perth watermark

4. **Output**:
   - 24kHz mono audio
   - Watermarked for responsible AI
   - Ready for downstream use

## Development History

### Major Milestones

**v0.1.0** (Initial Release)
- English-only TTS model
- Zero-shot voice cloning
- Emotion exaggeration control
- Basic Gradio demo

**v0.1.1-0.1.2** (Improvements)
- Optional CFG (can be set to 0)
- Min_P sampler integration
- Mac MPS support
- CUDA error fixes
- Safetensors migration for security
- Python 3.13 support

**v0.1.3** (Multilingual)
- 23 language support
- Multilingual tokenizer (2352 tokens)
- Cross-lingual voice cloning
- Updated Gradio apps

**v0.1.4** (Current)
- Documentation improvements
- Image link fixes
- Stability enhancements

### Key Achievements

✅ Outperforms closed-source ElevenLabs in evaluations
✅ First open-source TTS with emotion exaggeration control
✅ Production-grade quality with 0.5M hours training data
✅ Robust multilingual zero-shot cloning (23 languages)
✅ Built-in watermarking for responsible AI
✅ Active community (Discord, HuggingFace demos)
✅ MIT licensed for commercial use

### Known Issues & Solutions

**Issue**: CUDA memory errors on some GPUs
**Solution**: Use lower batch sizes, enable gradient checkpointing (PR #114)

**Issue**: Language transfer with accent inheritance
**Solution**: Set `cfg_weight=0.0` to disable CFG

**Issue**: Fast reference speakers cause rushed output
**Solution**: Lower `cfg_weight` to ~0.3 for slower pacing

**Issue**: MPS not available on older Macs
**Solution**: Automatic fallback to CPU with helpful error messages

## Deployment Considerations

### Resource Requirements

**Minimum**:
- GPU: 4GB VRAM (CUDA 11.8+)
- RAM: 8GB system memory
- Storage: 2GB for models

**Recommended**:
- GPU: 8GB+ VRAM (RTX 3070 or better)
- RAM: 16GB system memory
- Storage: 5GB (models + cache)

**CPU-only** (slower):
- RAM: 16GB minimum
- Inference time: ~10-30x slower than GPU

### Production Scaling

For high-throughput production use:
1. Use Resemble AI's hosted service (sub-200ms latency)
2. Implement batching for multiple requests
3. Cache voice encoder embeddings for repeated voices
4. Pre-load models to avoid initialization overhead
5. Use CUDA streams for concurrent inference

### Integration Examples

**Chatbot/Agent**:
```python
class VoiceAgent:
    def __init__(self):
        self.tts = ChatterboxTTS.from_pretrained(device="cuda")
        self.tts.prepare_conditionals("agent_voice.wav")

    def speak(self, text):
        wav = self.tts.generate(text, exaggeration=0.6)
        return wav
```

**Game Dialogue**:
```python
# Pre-generate character voices
characters = {
    "hero": "hero_voice.wav",
    "villain": "villain_voice.wav"
}

def generate_dialogue(character, text):
    wav = model.generate(
        text,
        audio_prompt_path=characters[character],
        exaggeration=0.7  # More dramatic for games
    )
    return wav
```

## Troubleshooting

### Common Issues

**Q: Model fails to load on Mac M1/M2**
A: Ensure PyTorch 2.6.0 with MPS support. Falls back to CPU automatically.

**Q: Generated audio sounds robotic**
A: Try lowering `cfg_weight` to 0.3-0.4 or increasing `temperature` to 0.9-1.0

**Q: Voice doesn't match reference**
A: Ensure reference audio is:
- At least 3-6 seconds long
- Clear, clean speech
- Matches target language (or set `cfg_weight=0.0`)

**Q: CUDA out of memory**
A: Reduce max_new_tokens or process shorter text segments

**Q: Watermark detection failing**
A: Ensure audio hasn't been heavily compressed or filtered (>80% should still detect)

### Debugging

Enable verbose logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

Check model device placement:
```python
print(f"T3 device: {next(model.t3.parameters()).device}")
print(f"S3Gen device: {next(model.s3gen.parameters()).device}")
```

## Future Roadmap

### Planned Features
- ⏳ Streaming TTS for real-time applications
- ⏳ Fine-tuning scripts for custom voice training
- ⏳ Extended language support (30+ languages)
- ⏳ Prosody controls (pitch, speed, pause)
- ⏳ Long-form content handling (books, articles)
- ⏳ Better error handling and validation
- ⏳ ONNX export for edge deployment
- ⏳ WebAssembly support for browser deployment

### Research Directions
- Improved emotional control granularity
- Real-time voice conversion
- Lower latency inference
- Smaller model variants for edge devices
- Multi-speaker synthesis from single prompt

## Contributing

Chatterbox is open-source under MIT license. Contributions welcome!

**Areas for Contribution**:
- Additional language support
- Performance optimizations
- Example use cases and integrations
- Documentation improvements
- Bug fixes and testing

**Community**:
- Discord: https://discord.gg/rJq9cRJBJ6
- GitHub Issues: https://github.com/resemble-ai/chatterbox/issues
- HuggingFace: https://huggingface.co/spaces/ResembleAI/Chatterbox

## Citation

```bibtex
@misc{chatterboxtts2025,
  author       = {{Resemble AI}},
  title        = {{Chatterbox-TTS}},
  year         = {2025},
  howpublished = {\url{https://github.com/resemble-ai/chatterbox}},
  note         = {GitHub repository}
}
```

## Acknowledgements

Built on the shoulders of giants:
- **Cosyvoice**: Flow matching architecture inspiration
- **Real-Time-Voice-Cloning**: Voice encoder architecture
- **HiFT-GAN**: Vocoder design
- **Llama 3**: Transformer backbone
- **S3Tokenizer**: Speech tokenization approach

## License

MIT License - Copyright (c) 2025 Resemble AI

Free for commercial and non-commercial use. See LICENSE file for details.

---

**Made with ❤️ by Resemble AI**

For production-grade TTS with sub-200ms latency and custom voice training, check out [Resemble AI's hosted service](https://resemble.ai).
