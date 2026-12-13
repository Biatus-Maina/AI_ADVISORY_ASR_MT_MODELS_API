"""
Paza Whisper (microsoft/paza-whisper-large-v3-turbo) transcription with hallucination control.

Why this exists (measured on 200 held-out Africa Next Voices Kikuyu clips, see
AI-Advsiory-Hub-Voice-Enablement/V2_Modeling/scripts/paza_pilot.py):
  * Paza rarely emits end-of-text on short clips. It transcribes the speech, then keeps "transcribing"
    Whisper's 30 s zero padding with fluent invented Kikuyu (WER ~335% with model-card settings).
  * return_timestamps=True stops the run-on but returns an empty transcript for ~20% of clips: the added
    language tokens (<|kik|>=51866 ... <|kln|>=51870) sit right after the last timestamp token (51865).
  * <|kik|> & co. are missing from generation_config.lang_to_id, so they cannot be forced and
    auto-detection can never return them.
  * Kikuyu output mostly uses macron vowels (ī/ū) instead of standard tilde (ĩ/ũ) orthography, which
    costs ~9 chrF++ in the downstream NLLB translation.

Fix: force (or detect) the language, beam-search without timestamps, then use Whisper's cross-attention
token timestamps to cut every token aligned past the real end of the audio (WER 34%, CER 12%,
hallucination flags on 1% of clips).
"""
import re
import unicodedata
import zlib

import numpy as np
import torch

PAZA_MODEL = "microsoft/paza-whisper-large-v3-turbo"
SR = 16000
TEXT_VOCAB = 50257          # ids below this are text tokens
# Max chunk length per language (validated 2026-12-12). Kikuyu: multi-sentence windows degrade badly
# (45 s read Kikuyu: CER 41.6 with 28 s windows, 14.5 with 8 s). Swahili/English: short chunks cut words
# (FLEURS sw WER 37.3 with 8 s vs 30.6 with 28 s; LibriSpeech en 37.1 vs 30.4).
CHUNK_MAX_S = {"kik": 8.0}
DEFAULT_CHUNK_MAX_S = 28.0  # Whisper window is 30 s; leave room for the alignment margin
ALIGN_MARGIN_S = 0.3
MIN_CPS = 4.0               # chars/sec below which an aligned cut is treated as over-truncated
MAX_CPS = 30.0              # ~1.5x the 99th percentile of read Kikuyu speech
TOKENS_PER_S = 26.0         # decode cap (2x the 99th percentile of gold token rate)

# Paza's added language tokens + the stock Whisper ones we expose
PAZA_LANG_TOKENS = {"kik": "<|kik|>", "luo": "<|luo|>", "som": "<|som|>", "mas": "<|mas|>", "kln": "<|kln|>"}
KIKUYU_VOWELS = set("ĩũīūĨŨĪŪ")
KIK_WORD_RATIO = 0.10       # auto-detect: share of words with Kikuyu vowels in a Swahili-forced draft
CHOICE_TO_LANG = {"Kikuyu": "kik", "Swahili": "sw", "English": "en", "Kalenjin": "kln",
                  "Dholuo": "luo", "Somali": "som", "Maasai": "mas"}
MACRON_TO_TILDE = {"ī": "ĩ", "ū": "ũ", "Ī": "Ĩ", "Ū": "Ũ"}
_HALLUCINATED_STUB = re.compile(r"([.?!])\s*[^\W\d_]{1,2}$")
_TRAILING_JUNK = re.compile(r"(\s+['\"‘’`.,]+)+\s*$")


def canonicalize_kikuyu(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return "".join(MACRON_TO_TILDE.get(c, c) for c in text)


def _max_ngram_run(words, max_n=4):
    best = 1
    for n in range(1, max_n + 1):
        for s in range(len(words) - n + 1):
            k, j = 1, s + n
            while words[j:j + n] == words[s:s + n]:
                k, j = k + 1, j + n
            best = max(best, k)
    return best


def collapse_loops(text: str, max_n: int = 4) -> str:
    """Keep at most two consecutive copies of any 1-4 word n-gram (Kikuyu reduplicates, e.g. "mũno mũno")."""
    words, changed = text.split(), True
    while changed:
        changed = False
        for n in range(max_n, 0, -1):
            i = 0
            while i + 2 * n <= len(words):
                if words[i:i + n] == words[i + n:i + 2 * n]:
                    j = i + n
                    while words[j:j + n] == words[i:i + n]:
                        j += n
                    if (j - i) // n > 2:
                        words = words[:i + 2 * n] + words[j:]
                        changed = True
                i += 1
    return " ".join(words)


def split_on_silence(wav: np.ndarray, max_s: float = DEFAULT_CHUNK_MAX_S, search_s: float = None):
    """Split long audio into <= max_s chunks, cutting at the quietest 100 ms frame in the last search_s."""
    search_s = search_s or min(8.0, max_s / 2)
    max_len, chunks, start = int(max_s * SR), [], 0
    frame = int(0.1 * SR)
    while len(wav) - start > max_len:
        lo, hi = start + max_len - int(search_s * SR), start + max_len
        seg = wav[lo:hi]
        n = len(seg) // frame
        energy = (seg[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * frame + frame // 2
        chunks.append(wav[start:cut])
        start = cut
    chunks.append(wav[start:])
    return [c for c in chunks if len(c) > int(0.2 * SR)]


class PazaASR:
    def __init__(self, model_name: str = PAZA_MODEL, device: str = None):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.tok = self.processor.tokenizer
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=self.dtype)
        self.model.to(self.device).eval()
        l2i = self.model.generation_config.lang_to_id
        for tok in PAZA_LANG_TOKENS.values():
            tid = self.tok.convert_tokens_to_ids(tok)
            if tid is not None and tid != self.tok.unk_token_id:
                l2i[tok] = tid
        self.id_to_lang = {v: k.strip("<|>") for k, v in l2i.items()}
        self._word_start = {}

    # ---------------------------------------------------------------------------------------------
    def _starts_word(self, tid: int) -> bool:
        if tid not in self._word_start:
            piece = self.tok.convert_ids_to_tokens(tid) or ""
            self._word_start[tid] = piece.startswith("Ġ") or not piece[:1].isalnum()
        return self._word_start[tid]

    def _text(self, ids):
        t = self.tok.decode([i for i in ids if i < TEXT_VOCAB], skip_special_tokens=True).replace("\ufffd", "")
        return _TRAILING_JUNK.sub("", " ".join(t.split()))

    def _generate(self, wav, language_token):
        feats = self.processor.feature_extractor(wav, sampling_rate=SR, return_tensors="pt").input_features
        feats = feats.to(self.device, self.dtype)
        dur = len(wav) / SR
        kw = dict(task="transcribe", num_beams=5, length_penalty=0.8, early_stopping=True,
                  no_repeat_ngram_size=0, max_new_tokens=min(440, int(TOKENS_PER_S * dur) + 16),
                  return_token_timestamps=True, return_dict_in_generate=True)
        if language_token:
            kw["language"] = language_token
        with torch.no_grad():
            g = self.model.generate(feats, **kw)
        ids = g["sequences"][0].tolist()
        ts = g["token_timestamps"][0].tolist()
        ts = ts[-len(ids):] if len(ts) >= len(ids) else [0.0] * (len(ids) - len(ts)) + ts
        return ids, ts

    def _transcribe_chunk(self, wav, language_token):
        dur = len(wav) / SR
        ids, ts = self._generate(wav, language_token)
        lang = next((self.id_to_lang[i] for i in ids if i in self.id_to_lang), None)
        text_pos = [k for k, i in enumerate(ids) if i < TEXT_VOCAB]
        warnings = []

        # cut at the first text token aligned past the end of the audio, then finish that word
        cut = next((k for k in text_pos if ts[k] > dur + ALIGN_MARGIN_S), None)
        if cut is None:
            kept = [ids[k] for k in text_pos]
        else:
            kept_pos = [k for k in text_pos if k < cut]
            rest = [k for k in text_pos if k >= cut]
            # Finish a word that the cut split ("kũnyih" -> "kũnyihia"), but only when the last kept piece is
            # mid-word and the cut lies close to the audio end: after "." or a bare space Paza starts
            # hallucinated words without a leading space (".ũndũ"), which must not be glued on.
            raw_kept = self.tok.decode([ids[k] for k in kept_pos], skip_special_tokens=True)
            mid_word = raw_kept[-1:].isalpha()  # no trailing space / punctuation
            if mid_word and ts[cut] <= dur + 1.0:
                for k in rest[:4]:
                    if self._starts_word(ids[k]) or ts[k] > dur + 1.0:
                        break
                    kept_pos.append(k)
            kept = [ids[k] for k in kept_pos]
            warnings.append("trailing_hallucination_removed")
        text = self._text(kept)
        if cut is not None:
            # a 1-2 letter stub after the final full stop is the start of a hallucinated sentence ("gũkũra. ũ")
            text = _HALLUCINATED_STUB.sub(r"\1", text)

        # over-truncation fallback: alignment occasionally places real speech past the end
        raw = self._text([ids[k] for k in text_pos])
        if dur > 1.5 and len(text) < MIN_CPS * (dur - 0.5) and len(raw) > len(text):
            m = re.match(r"(.+?[.?!])(\s|$)", raw)
            first = m.group(1) if m else raw
            limit = int(MAX_CPS * dur)
            if len(first) > limit:
                first = first[:limit].rsplit(" ", 1)[0]
            text = first
            warnings.append("alignment_fallback_first_sentence")

        looped = collapse_loops(text)
        if looped != text:
            warnings.append("repetition_collapsed")
            text = looped
        b = text.encode("utf-8")
        compressible = len(text) > 40 and len(b) / max(1, len(zlib.compress(b))) > 2.4
        if compressible or _max_ngram_run(text.lower().split()) >= 3:
            warnings.append("possible_hallucination")
        if not text:
            warnings.append("empty")
        return text, lang, warnings

    # ---------------------------------------------------------------------------------------------
    def detect_language(self, wav: np.ndarray) -> str:
        """Best-effort auto-detection between English, Swahili and Kikuyu. Other Paza languages (Kalenjin,
        Dholuo, Somali, Maasai) cannot be auto-detected: choose them explicitly.

        Validated 2026-12-12 (LibriSpeech en, FLEURS sw_ke, ANV Kikuyu test):
          1. English gate: stock Whisper language logits after <|startoftranscript|>, en vs sw
             (en caught 37/40; 0/120 Swahili/Kikuyu clips misrouted).
          2. Kikuyu vs Swahili: greedy-decode the start as Swahili. Paza keeps writing Kikuyu vowels
             (ĩ/ũ/ī/ū) for Kikuyu speech even when told it is Swahili. >= 10% of words with them -> Kikuyu
             (Kikuyu 58/60, Swahili 54/60).
        Paza's own language signals are unusable: the token after <|transcribe|> is <|kik|> for every
        input, and Paza inserts <|kik|> into Swahili transcripts too."""
        feats = self.processor.feature_extractor(wav[: 30 * SR], sampling_rate=SR, return_tensors="pt")
        feats = feats.input_features.to(self.device, self.dtype)
        gc = self.model.generation_config
        l2i = gc.lang_to_id
        with torch.no_grad():
            logits = self.model(input_features=feats,
                                decoder_input_ids=torch.tensor([[gc.decoder_start_token_id]], device=self.device)
                                ).logits[0, -1].float()
            if logits[l2i["<|en|>"]] > logits[l2i["<|sw|>"]]:
                return "en"
            ids = self.model.generate(feats, language="sw", task="transcribe", num_beams=1,
                                      max_new_tokens=min(48, int(TOKENS_PER_S * min(len(wav) / SR, 30)) + 8))[0].tolist()
        words = re.findall(r"\w+", self._text(ids).lower())
        kik_words = sum(any(c in KIKUYU_VOWELS for c in w) for w in words)
        return "kik" if words and kik_words / len(words) >= KIK_WORD_RATIO else "sw"

    def transcribe(self, wav: np.ndarray, language_choice: str = "Auto-detect"):
        """Returns dict(text, language, warnings). language_choice: UI label, ISO-ish code, or Auto-detect."""
        code = CHOICE_TO_LANG.get(language_choice, language_choice if language_choice != "Auto-detect" else None)
        lang_token = PAZA_LANG_TOKENS.get(code, f"<|{code}|>") if code else None
        if lang_token and lang_token not in self.model.generation_config.lang_to_id:
            raise ValueError(f"Unsupported language choice: {language_choice}")

        wav = np.asarray(wav, dtype=np.float32)
        texts, warnings = [], []
        if not code:  # auto-detect once per request, then force it for every chunk
            code = self.detect_language(wav)
            lang_token = PAZA_LANG_TOKENS.get(code, f"<|{code}|>")
            warnings.append("language_auto_detected")
        for chunk in split_on_silence(wav, CHUNK_MAX_S.get(code, DEFAULT_CHUNK_MAX_S)):
            t, _, w = self._transcribe_chunk(chunk, lang_token)
            texts.append(t)
            warnings += w
        language = code
        text = " ".join(t for t in texts if t)
        if language == "kik":
            text = canonicalize_kikuyu(text)
        return dict(text=text, language=language, warnings=sorted(set(warnings)))
