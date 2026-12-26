# BloxTown Video Studio (Whisper AI + HyperFrames)

Automated short-form video production pipeline for **Roblox BloxTown** YouTube Shorts, Instagram Reels, and TikTok (`1080×1920`, `9:16`, MP4 H.264/AAC).

## Workflow

```text
Video footage (.mp4/.mov with voiceover)
   │
   ▼
OpenAI Whisper Transcription   (local `openai-whisper` OR OpenAI API via env var)
   │
   ▼
Subtitle Generation            (`transcript.json`, `subtitles.srt`, `subtitles.vtt`)
   │
   ▼
Automatic Editing Analyzer     (hooks, punch words, drama/twist beats, memes, SFX cues)
   │
   ▼
SFX & Audio Mixer              (Vine boom, record scratch, sad horn, sparkle, heartbeat,
   │                            riser, footsteps, ducked BGM, normalized to -14 LUFS)
   ▼
HyperFrames Composition        (HTML/CSS/GSAP timeline + `hyperframes lint`)
   │
   ▼
Final MP4 Export               (`npx hyperframes render` -> 1080×1920 9:16 MP4)
```

## Project Structure

```text
.
├── .env.example                 # Safe env var template (never commit .env!)
├── hyperframes.json             # HyperFrames configuration
├── package.json                 # Node dependencies (hyperframes, gsap) & scripts
├── requirements.txt             # Python dependencies (openai-whisper, openai, dotenv, ...)
├── bloxtown_short.mp4           # Preserved original Part 1 Short
├── assets/
│   ├── fonts/Anton-Regular.ttf  # Offline display font for captions
│   ├── vendor/gsap.min.js       # Offline GSAP runtime for deterministic renders
│   ├── scenes/                  # Clean caption-free BloxTown scene images
│   └── sample_bloxtown_raw.mp4  # Clean sample footage used for end-to-end testing
├── pipeline/
│   ├── transcribe.py            # Whisper transcription (local / OpenAI API) + SRT/VTT/JSON
│   ├── analyze.py               # Auto-edit beat, emphasis, meme & SFX cue analyzer
│   ├── sfx.py                   # Programmatic SFX synthesizer + ducked stereo mixer
│   ├── compose_hyperframes.py   # HyperFrames HTML/CSS/GSAP composition generator
│   └── run_pipeline.py          # End-to-end CLI orchestrator
├── legacy/
│   ├── build_audio.py           # Preserved v1 audio generator (edge-tts + SFX)
│   └── render_video.py          # Preserved v1 Pillow/FFmpeg renderer
├── compositions/generated/      # Generated HyperFrames project (gitignored)
├── output/                      # Generated MP4, SRT, VTT, JSON & edit plan (gitignored)
└── tests/test_pipeline.py       # Automated unit tests
```

## Setup

### 1. System prerequisites
- **Node.js 22+**
- **Python 3.10+**
- **FFmpeg & FFprobe** (`sudo apt-get install -y ffmpeg`)

### 2. Install dependencies
```bash
npm install
pip install -r requirements.txt
```
*(On CPU-only Linux machines, install the lightweight CPU PyTorch build first:)*
```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio
pip install -r requirements.txt
```

### 3. Configure environment variables (optional)
By default, Whisper runs **locally** (`openai-whisper` — free, no API key needed).  
To use the **OpenAI Whisper API** instead:

```bash
cp .env.example .env
# Edit .env and set:
#   WHISPER_BACKEND=openai
#   OPENAI_API_KEY=sk-...
```

> **Security:** `.env` is listed in `.gitignore`. Never commit API keys to source control.

## How to Run

### Test with the included BloxTown sample video
```bash
python3 -m pipeline.run_pipeline \
  --input assets/sample_bloxtown_raw.mp4 \
  --output output/bloxtown_hyperframes.mp4
```
Or via npm:
```bash
npm run test:sample
```

### Generate a new Roblox BloxTown video from your own footage
Record your BloxTown gameplay + voiceover as an MP4/MOV (`30–60s` recommended), then run:
```bash
python3 -m pipeline.run_pipeline \
  --input path/to/my_bloxtown_clip.mp4 \
  --output output/bloxtown_part2.mp4 \
  --whisper-model base.en \
  --quality standard
```

### Useful CLI options
| Flag | Description |
| :--- | :--- |
| `--whisper-backend local\|openai` | Choose local `openai-whisper` (default) or OpenAI API (`whisper-1`) |
| `--whisper-model tiny.en\|base.en\|small.en\|medium.en` | Local Whisper model size (default: `base.en`) |
| `--language en` | Language code for transcription (default: `en`) |
| `--no-bgm` | Disable synthesized music bed (keeps original audio + SFX) |
| `--quality draft\|standard\|high` | HyperFrames render quality (default: `standard`) |
| `--fps 30` | Output frame rate (default: `30`) |
| `--workers N` | Parallel browser workers for faster HyperFrames rendering |
| `--endscreen` / `--no-endscreen` | Force-enable or disable the `PART 2?` end screen card |
| `--skip-render` | Generate transcript, SRT/VTT, SFX mix & HyperFrames HTML only |

### Preview or re-render the HyperFrames composition directly
```bash
npm run hf:lint      # Validate generated composition
npm run hf:preview   # Open interactive HyperFrames Studio preview
npm run hf:render    # Re-render compositions/generated -> MP4
```

### Outputs written to `output/`
- `bloxtown_hyperframes.mp4` — Final `1080×1920` MP4
- `transcript.json` — Word-level Whisper transcript with timestamps & sentences
- `subtitles.srt` / `subtitles.vtt` — Standard punctuated subtitle files
- `edit_plan.json` — Auto-detected camera motions, flashes, badges, meme callouts & SFX cues
- `mixed_audio.wav` — Ducked master audio normalized to `-14 LUFS`

## Preserved Legacy (v1) Generator
The original standalone script-to-video tools remain intact in `legacy/`:
- `legacy/build_audio.py` — Edge TTS voiceover + SFX generator
- `legacy/render_video.py` — Direct Pillow + FFmpeg vertical Short renderer
- `bloxtown_short.mp4` — Original rendered Part 1 Short

## Run Unit Tests
```bash
npm run test:unit
```
