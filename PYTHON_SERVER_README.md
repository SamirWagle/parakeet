# Parakeet Local STT Server

Local Parakeet speech-to-text server using the same endpoint format as `https://stt.telvox.ai/docs`.

It serves:

```text
POST /v1/audio/transcriptions
```

Use this base URL for OpenAI-style STT clients:

```text
http://localhost:8000/v1
```

## Run

Run from the project root:

```bash
cd /home/samir/parakeet
/home/samir/Samir_Works/.venv310/bin/python -m uvicorn parakeet_openai_server:app --host 0.0.0.0 --port 8000
```

The model is preloaded on startup.

## Exact Endpoint Format

The supported endpoints follow the Telvox `vox-box` OpenAPI shape:

```text
GET  /
GET  /health
GET  /v1/models
GET  /v1/models/{model_id}
GET  /v1/languages
GET  /v1/voices
POST /v1/audio/speech
POST /v1/audio/transcriptions
```

`/v1/audio/speech` exists only to match the shared schema. This local Parakeet service is for STT, so speech synthesis returns a not-implemented response.

## Model

- Model id: `/home/samir/parakeet/models/nvidia-parakeet-tdt-0.6b-v3`
- Source model: `nvidia/parakeet-tdt-0.6b-v3`
- Local model path: `/home/samir/parakeet/models/nvidia-parakeet-tdt-0.6b-v3`
- Main file: `model.safetensors`
- Approximate size: `2.4G`
- Backend metadata: `vox-box`, task type `stt`

## API Tests

Root:

```bash
curl -s http://127.0.0.1:8000/
```

Health:

```bash
curl -s http://127.0.0.1:8000/health
```

Models:

```bash
curl -s http://127.0.0.1:8000/v1/models
```

Model info:

```bash
curl -s http://127.0.0.1:8000/v1/models/foo
```

Languages:

```bash
curl -s http://127.0.0.1:8000/v1/languages
```

Voices:

```bash
curl -s http://127.0.0.1:8000/v1/voices
```

Transcribe:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@/path/to/audio.wav \
  -F model=whisper-1 \
  -F response_format=json
```

Missing file response matches the Telvox shape:

```json
{"status_code":400,"detail":"Field file is required","headers":null}
```

Successful transcription response:

```json
{"text":"transcribed text"}
```

## OpenAPI

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

OpenAPI JSON:

```text
http://127.0.0.1:8000/openapi.json
```

The OpenAPI title/version are:

```json
{"title":"vox-box","version":"v0.0.21"}
```

## Local Hosting

The server binds to `0.0.0.0:8000`. Inference runs locally from the local model directory and uses CUDA when available.
