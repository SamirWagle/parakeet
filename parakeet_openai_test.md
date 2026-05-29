# Parakeet OpenAI-Compatible Local Test

This test harness uses the official Hugging Face model `./models/nvidia-parakeet-tdt-0.6b-v3`
with Transformers on CUDA and exposes OpenAI-style ASR endpoints via FastAPI.

## Start

```bash
cd /home/samir/parakeet
/home/samir/Samir_Works/.venv310/bin/python -m uvicorn parakeet_openai_server:app --host 127.0.0.1 --port 5092
```

For lazy loading instead of loading the model at startup:

```bash
cd /home/samir/parakeet
PARAKEET_LOAD_ON_STARTUP=0 /home/samir/Samir_Works/.venv310/bin/python -m uvicorn parakeet_openai_server:app --host 127.0.0.1 --port 5092
```

## Browser Recorder

Open this URL in a browser on the same machine:

```text
http://127.0.0.1:5092/record
```

Use **Start recording**, **Stop**, then **Transcribe**.

## Test

```bash
curl -s http://127.0.0.1:5092/health
curl -s http://127.0.0.1:5092/v1/models
curl -s -X POST http://127.0.0.1:5092/v1/audio/transcriptions \
  -F file=@/path/to/audio.wav \
  -F model=whisper-1 \
  -F response_format=json
```

## Endpoint Coverage

- `GET /health`
- `GET /v1/models`
- `POST /v1/audio/transcriptions`

Supported `response_format` values: `json`, `text`, `verbose_json`, `srt`, `vtt`.
