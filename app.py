import torch
import static_ffmpeg
static_ffmpeg.add_paths()

import os
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel
from contextlib import asynccontextmanager
from typing import Optional
from transformers.pipelines.audio_utils import ffmpeg_read

from asr import PazaASR


# CONFIGURATION & STATE MANIFEST
BASE_MODEL_NAME = "facebook/nllb-200-distilled-600M"
FINAL_ADAPTER_PATH = "MCAA1-MSU/mcaaiNLLB"
ASR_MODEL_NAME = "microsoft/paza-whisper-large-v3-turbo"

NLLB_LANG_TAGS = {
    "en": "eng_Latn",
    "sw": "swh_Latn",
    "ki": "kik_Latn",
    "kln": "kln_Latn"
}

# Paza language codes -> NLLB adapter codes (only these can be translated)
ASR_TO_NLLB = {"kik": "ki", "sw": "sw", "en": "en", "kln": "kln"}

# Persistent shared system RAM/VRAM containers
ml_models = {}

# LIFESPAN MANAGEMENT (Atomic Boot/Shutdown)
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Guarantees the translation model, its adapters, and the ASR model are loaded
    into RAM/VRAM exactly once on boot, and cleanly flushed on API termination.
    """
    print("🚀 Initializing system infrastructure. Loading NLLB-LoRA weights into memory...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        # Load NLLB Model & Tokenizer
        # FINAL_ADAPTER_PATH may hold a LoRA adapter (adapter_config.json) or a fully merged model;
        # MCAA1-MSU/mcaaiNLLB is currently published as a merged model.
        from huggingface_hub import file_exists
        is_adapter = (os.path.isfile(os.path.join(FINAL_ADAPTER_PATH, "adapter_config.json"))
                      or (not os.path.isdir(FINAL_ADAPTER_PATH)
                          and file_exists(FINAL_ADAPTER_PATH, "adapter_config.json")))
        if is_adapter:
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
            base_model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME)
            model = PeftModel.from_pretrained(base_model, FINAL_ADAPTER_PATH)
        else:
            tokenizer = AutoTokenizer.from_pretrained(FINAL_ADAPTER_PATH)
            model = AutoModelForSeq2SeqLM.from_pretrained(FINAL_ADAPTER_PATH)
        model.eval()
        model.to(device)
        
        # Pin to application global scope state
        ml_models["tokenizer"] = tokenizer
        ml_models["model"] = model
        ml_models["device"] = device
        print("✅ Core translation architectures successfully loaded.")
        
        # Load Paza Whisper ASR (custom decoding: see asr.py for why the HF pipeline is not used)
        print(f"🎙️ Loading Whisper ASR model ({ASR_MODEL_NAME})...")
        ml_models["asr"] = PazaASR(ASR_MODEL_NAME, device=device)
        print("✅ Whisper ASR model successfully loaded.")
        
        print("✅ All model pipelines online.")
    except Exception as e:
        print(f"❌ Failed to initialize weights: {str(e)}")
        raise SystemExit(e)
        
    yield
    # Cleanup phase when server stops
    print("Shutting down... Purging runtime memory allocations.")
    ml_models.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def translate_text(text: str, src_lang: str, tgt_lang: str) -> str:
    """
    Helper function to translate text using the loaded NLLB-LoRA model.
    """
    if src_lang not in NLLB_LANG_TAGS or tgt_lang not in NLLB_LANG_TAGS:
        raise ValueError(f"Unsupported language pairing. Available codes: {list(NLLB_LANG_TAGS.keys())}")
        
    tokenizer = ml_models.get("tokenizer")
    model = ml_models.get("model")
    device = ml_models.get("device")
    
    if not tokenizer or not model:
        raise RuntimeError("ML Models are not loaded. Ensure lifespan startup completed successfully.")

    # Dynamically set runtime language target paths
    tokenizer.src_lang = NLLB_LANG_TAGS[src_lang]
    tokenizer.tgt_lang = NLLB_LANG_TAGS[tgt_lang]
    target_lang_id = tokenizer.convert_tokens_to_ids(NLLB_LANG_TAGS[tgt_lang])
    
    # Tokenize incoming request text payload
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    # Execute forward decoding pass
    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=target_lang_id,
            max_length=256,
            num_beams=4,
            early_stopping=True
        )
        
    translated_output = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
    return translated_output.strip()

# Initialize FastAPI App
app = FastAPI(
    title="AgriTranslate AI - ASR MT API",
    description="High-performance API engine serving fine-tuned LoRA translation matrices for Kenyan Languages.",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for frontend application web integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, swap "*" for specific trusted web domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# REQUEST DATA STRUCT VALIDATORS (Pydantic)
class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, example="Hello, how are you today?")
    src_lang: str = Field(..., example="en", description="Supported: en, sw, ki, kln")
    tgt_lang: str = Field(..., example="sw", description="Supported: en, sw, ki, kln")

class TranslationResponse(BaseModel):
    source_text: str
    translated_text: str
    src_lang: str
    tgt_lang: str

# ENDPOINT CONTRACTS
@app.post("/translate", response_model=TranslationResponse)
async def perform_translation(payload: TranslationRequest):
    try:
        translated_output = translate_text(payload.text, payload.src_lang, payload.tgt_lang)
        return TranslationResponse(
            source_text=payload.text,
            translated_text=translated_output,
            src_lang=payload.src_lang,
            tgt_lang=payload.tgt_lang
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution engine failure: {str(e)}")

@app.get("/health")
async def health_check():
    """System heartbeat verification indicator."""
    return {"status": "healthy", "gpu_active": torch.cuda.is_available()}
# API ENDPOINTS FOR AUDIO TRANSCRIPTION & TRANSLATION

def _run_asr(file: UploadFile, language_choice: str) -> dict:
    """Decode the upload with ffmpeg (16 kHz mono) and transcribe it with Paza."""
    asr = ml_models.get("asr")
    if not asr:
        raise HTTPException(status_code=503, detail="Whisper ASR model is not loaded.")
    audio_bytes = file.file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    try:
        wav = ffmpeg_read(audio_bytes, 16000)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {e}")
    try:
        result = asr.transcribe(wav, language_choice)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    print(f"📝 [{result['language']}] {result['text']}  warnings={result['warnings']}")
    return result


@app.post("/transcribe")
async def perform_transcription(
    file: UploadFile = File(...),
    language_choice: str = Form("Auto-detect")
):
    """
    Transcribe an audio upload with Paza Whisper.
    language_choice: Auto-detect | Kikuyu | Swahili | English | Kalenjin | Dholuo | Somali | Maasai
    """
    print(f"🎙️ Transcribing: {file.filename} with language hint: {language_choice}")
    try:
        result = _run_asr(file, language_choice)
        return {"transcript": result["text"], "detected_language": result["language"],
                "asr_warnings": result["warnings"]}
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Transcription error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@app.post("/process-audio")
async def process_audio_endpoint(
    file: UploadFile = File(...),
    language_choice: str = Form("Auto-detect"),
    tgt_lang: Optional[str] = Form(None)
):
    """
    Transcribe an audio upload, then translate the transcript from the spoken language.
    Default target: English speech -> Swahili, anything else -> English. Override with tgt_lang
    (en, sw, ki, kln).
    """
    print(f"🎙️ Processing Audio: {file.filename} with language hint: {language_choice}")
    try:
        result = _run_asr(file, language_choice)
        transcript_text = result["text"]
        base = {"detected_language": result["language"], "asr_warnings": result["warnings"]}
        if not transcript_text:
            return {"transcript": "Haikupata maneno yoyote.", "translation": "", **base}

        src_lang = ASR_TO_NLLB.get(result["language"])
        if src_lang is None:
            # language the translation adapter does not cover (e.g. Dholuo, Somali, Maasai) or detection failed
            return {"transcript": transcript_text, "translation": "", **base,
                    "asr_warnings": base["asr_warnings"] + [f"no_translation_for_{result['language']}"]}
        tgt_lang = tgt_lang or ("sw" if src_lang == "en" else "en")
        if tgt_lang == src_lang:
            translated_text = transcript_text
        else:
            translated_text = translate_text(transcript_text, src_lang=src_lang, tgt_lang=tgt_lang)
        print(f"🌍 {src_lang}->{tgt_lang}: {translated_text}")
        return {"transcript": transcript_text, "translation": translated_text,
                "src_lang": src_lang, "tgt_lang": tgt_lang, **base}
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        print(f"❌ Processing error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


# Mount Gradio UI at the root path of the FastAPI server
import gradio as gr
from ui import demo
app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn
    import os
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 8000))
    # Disable reload by default to avoid reloading double models on CPU which takes too long
    uvicorn.run("app:app", host=host, port=port, reload=False)