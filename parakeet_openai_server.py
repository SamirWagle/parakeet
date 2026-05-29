import asyncio
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import librosa
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "nvidia-parakeet-tdt-0.6b-v3")
MODEL_ID = os.getenv("PARAKEET_MODEL_ID", DEFAULT_MODEL_PATH)
DEVICE = os.getenv("PARAKEET_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
DTYPE_NAME = os.getenv("PARAKEET_DTYPE", "auto")
LOAD_ON_STARTUP = os.getenv("PARAKEET_LOAD_ON_STARTUP", "1") != "0"
MODEL_CREATED = int(time.time())

LANGUAGES = [
    {"auto": "auto"}, {"en": "english"}, {"zh": "chinese"}, {"de": "german"},
    {"es": "spanish"}, {"ru": "russian"}, {"ko": "korean"}, {"fr": "french"},
    {"ja": "japanese"}, {"pt": "portuguese"}, {"pl": "polish"}, {"ca": "catalan"},
    {"nl": "dutch"}, {"it": "italian"}, {"th": "thai"}, {"tr": "turkish"},
    {"ar": "arabic"}, {"sv": "swedish"}, {"id": "indonesian"}, {"hi": "hindi"},
    {"fi": "finnish"}, {"vi": "vietnamese"}, {"he": "hebrew"}, {"uk": "ukrainian"},
    {"el": "greek"}, {"ms": "malay"}, {"cs": "czech"}, {"ro": "romanian"},
    {"da": "danish"}, {"hu": "hungarian"}, {"ta": "tamil"}, {"no": "norwegian"},
    {"ur": "urdu"}, {"hr": "croatian"}, {"bg": "bulgarian"}, {"lt": "lithuanian"},
    {"la": "latin"}, {"mi": "maori"}, {"ml": "malayalam"}, {"cy": "welsh"},
    {"sk": "slovak"}, {"te": "telugu"}, {"fa": "persian"}, {"lv": "latvian"},
    {"bn": "bengali"}, {"sr": "serbian"}, {"az": "azerbaijani"}, {"sl": "slovenian"},
    {"kn": "kannada"}, {"et": "estonian"}, {"mk": "macedonian"}, {"br": "breton"},
    {"eu": "basque"}, {"is": "icelandic"}, {"hy": "armenian"}, {"ne": "nepali"},
    {"mn": "mongolian"}, {"bs": "bosnian"}, {"kk": "kazakh"}, {"sq": "albanian"},
    {"sw": "swahili"}, {"gl": "galician"}, {"mr": "marathi"}, {"pa": "punjabi"},
    {"si": "sinhala"}, {"km": "khmer"}, {"sn": "shona"}, {"yo": "yoruba"},
    {"so": "somali"}, {"af": "afrikaans"}, {"oc": "occitan"}, {"ka": "georgian"},
    {"be": "belarusian"}, {"tg": "tajik"}, {"sd": "sindhi"}, {"gu": "gujarati"},
    {"am": "amharic"}, {"yi": "yiddish"}, {"lo": "lao"}, {"uz": "uzbek"},
    {"fo": "faroese"}, {"ht": "haitian creole"}, {"ps": "pashto"}, {"tk": "turkmen"},
    {"nn": "nynorsk"}, {"mt": "maltese"}, {"sa": "sanskrit"}, {"lb": "luxembourgish"},
    {"my": "myanmar"}, {"bo": "tibetan"}, {"tl": "tagalog"}, {"mg": "malagasy"},
    {"as": "assamese"}, {"tt": "tatar"}, {"haw": "hawaiian"}, {"ln": "lingala"},
    {"ha": "hausa"}, {"ba": "bashkir"}, {"jw": "javanese"}, {"su": "sundanese"},
    {"yue": "cantonese"},
]


class SpeechRequest(BaseModel):
    model: str = Field(...)
    input: str = Field(...)
    voice: str = Field(...)
    response_format: str = Field(default="mp3")
    speed: float = Field(default=1.0)


class ParakeetEngine:
    def __init__(self, model_id: str, device: str, dtype_name: str):
        self.model_id = model_id
        self.device = device
        self.dtype_name = dtype_name
        self.processor = None
        self.model = None
        self.lock = threading.Lock()

    def load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModelForTDT, AutoProcessor

        dtype: Any = self.dtype_name
        if self.dtype_name == "bfloat16":
            dtype = torch.bfloat16
        elif self.dtype_name == "float16":
            dtype = torch.float16
        elif self.dtype_name == "float32":
            dtype = torch.float32

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        try:
            self.model = AutoModelForTDT.from_pretrained(
                self.model_id,
                dtype=dtype,
                device_map=self.device,
            )
        except TypeError:
            self.model = AutoModelForTDT.from_pretrained(self.model_id, torch_dtype=dtype)
            self.model.to(self.device)
        self.model.eval()

    def transcribe_path(self, path: str) -> str:
        self.load()
        assert self.processor is not None
        assert self.model is not None

        sampling_rate = self.processor.feature_extractor.sampling_rate
        audio, _ = librosa.load(path, sr=sampling_rate, mono=True)
        with self.lock, torch.inference_mode():
            inputs = self.processor(audio=[audio], sampling_rate=sampling_rate, return_tensors="pt")
            inputs.to(device=self.model.device, dtype=self.model.dtype)
            output = self.model.generate(**inputs, return_dict_in_generate=True)
            decoded = self.processor.decode(output.sequences, skip_special_tokens=True)

        if isinstance(decoded, str):
            text = decoded
        elif decoded and isinstance(decoded[0], str):
            text = decoded[0]
        else:
            text = str(decoded)
        return text.strip()


engine = ParakeetEngine(MODEL_ID, DEVICE, DTYPE_NAME)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if LOAD_ON_STARTUP:
        await asyncio.to_thread(engine.load)
    yield


app = FastAPI(title="vox-box", version="v0.0.21", lifespan=lifespan)


def model_info() -> dict[str, Any]:
    return {
        "id": MODEL_ID,
        "object": "model",
        "created": MODEL_CREATED,
        "owner": "vox-box",
        "backend": "vox-box",
        "task_type": "stt",
        "backend_framework": "ParakeetTransformers",
        "languages": LANGUAGES,
    }


@app.get("/")
def read_root():
    return {"message": "Welcome"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models")
def get_model_list():
    return {"object": "list", "data": [model_info()]}


@app.get("/v1/models/{model_id}")
def get_model_info(model_id: str):
    return model_info()


@app.get("/v1/languages")
def get_languages():
    return {"languages": LANGUAGES}


@app.get("/v1/voices")
def get_voice():
    return {"voices": []}


@app.post("/v1/audio/speech")
def speech(request: SpeechRequest):
    return JSONResponse(
        status_code=501,
        content={"status_code": 501, "detail": "Text to speech is not available on this STT server", "headers": None},
    )


@app.post("/v1/audio/transcriptions")
async def transcribe(request: Request):
    try:
        form = await request.form()
    except Exception:
        form = {}

    file = form.get("file") if hasattr(form, "get") else None
    if file is None:
        return {"status_code": 400, "detail": "Field file is required", "headers": None}

    filename = getattr(file, "filename", "") or "audio.wav"
    suffix = os.path.splitext(filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        text = await asyncio.to_thread(engine.transcribe_path, tmp_path)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"status_code": 500, "detail": f"Transcription failed: {exc}", "headers": None},
        )
    finally:
        os.unlink(tmp_path)

    return {"text": text}
