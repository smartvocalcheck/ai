import os
import re
import json
import time
import math
import random
import tempfile
import subprocess
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any
from uuid import uuid4

import numpy as np

from fastapi import FastAPI, UploadFile, File, Request, HTTPException, Query
from fastapi.responses import JSONResponse

from faster_whisper import WhisperModel
from transformers import pipeline
import pronouncing

# Audio decode/analyze
try:
    import soundfile as sf
except Exception:
    sf = None

try:
    import librosa
except Exception:
    librosa = None

# ASR2 agreement penalty
try:
    from jiwer import cer as jiwer_cer
except Exception:
    jiwer_cer = None

# Lexical plausibility penalty
try:
    from wordfreq import zipf_frequency
except Exception:
    zipf_frequency = None


app = FastAPI(title="SmartVocalCheck API")

# ----------------------------
# Message formatting
# ----------------------------
MESSAGE_SINGLE_LINE = os.getenv("MESSAGE_SINGLE_LINE", "1") == "1"
MESSAGE_USE_SINGLE_QUOTES = os.getenv("MESSAGE_USE_SINGLE_QUOTES", "1") == "1"

def one_line(msg: str) -> str:
    msg = (msg or "").replace("\r", " ").replace("\n", " ").strip()
    msg = re.sub(r"\s+", " ", msg)
    return msg

def q(text: str) -> str:
    """Quote helper: prefers single quotes to avoid JSON escaping noise."""
    s = (text or "").replace("\r", " ").replace("\n", " ").strip()
    s = re.sub(r"\s+", " ", s)
    if MESSAGE_USE_SINGLE_QUOTES:
        s = s.replace("'", "’")  # avoid breaking the wrapper quotes
        return f"'{s}'"
    return f"\"{s}\""

def finalize_message(msg: str) -> str:
    msg = (msg or "").strip()
    return one_line(msg) if MESSAGE_SINGLE_LINE else msg

# ----------------------------
# Helpers (math)
# ----------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def tri_profile(values, s: float) -> float:
    lo, mid, hi = values
    s = clamp(float(s), 0.0, 1.0)
    if s <= 0.5:
        t = s / 0.5
        return lerp(float(lo), float(mid), t)
    t = (s - 0.5) / 0.5
    return lerp(float(mid), float(hi), t)

def tri_env(name_len: str, name_mid: str, name_strict: str,
            default_len: float, default_mid: float, default_strict: float, s: float) -> float:
    lo = float(os.getenv(name_len, str(default_len)))
    mid = float(os.getenv(name_mid, str(default_mid)))
    hi = float(os.getenv(name_strict, str(default_strict)))
    return tri_profile((lo, mid, hi), s)

# ----------------------------
# Config (env)
# ----------------------------
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "").strip() or None

GRAMMAR_MODEL = os.getenv("GRAMMAR_MODEL", "AventIQ-AI/T5-small-grammar-correction")
MAX_SECONDS = int(os.getenv("MAX_SECONDS", "60"))

SAVE_AUDIO = False #os.getenv("SAVE_AUDIO", "1") == "1"
AUDIO_SAVE_DIR = os.getenv("AUDIO_SAVE_DIR", "recordings")
SAVE_META_JSON = os.getenv("SAVE_META_JSON", "1") == "1"
KEEP_TMP_FILES = os.getenv("KEEP_TMP_FILES", "0") == "1"

LEGACY_UNCLEAR_PROB_THRESHOLD = float(os.getenv("UNCLEAR_PROB_THRESHOLD", "0.45"))
LEGACY_VERY_UNCLEAR_THRESHOLD = float(os.getenv("VERY_UNCLEAR_THRESHOLD", "0.25"))
MAX_FLAG_WORDS = int(os.getenv("MAX_FLAG_WORDS", "2"))
MIN_WORD_LEN = int(os.getenv("MIN_WORD_LEN", "4"))
LEGACY_MIN_TRANSCRIPT_WORDS = int(os.getenv("MIN_TRANSCRIPT_WORDS", "1"))

FALLBACK_PICK_IF_EMPTY = os.getenv("FALLBACK_PICK_IF_EMPTY", "1") == "1"
FALLBACK_MAX_WORDS = int(os.getenv("FALLBACK_MAX_WORDS", "2"))
LEGACY_FALLBACK_MIN_PROB = float(os.getenv("FALLBACK_MIN_PROB", "0.60"))

IGNORE_WORDS = set(
    w.strip().lower()
    for w in os.getenv(
        "IGNORE_WORDS",
        "good,morning,thanks,thank,you,yes,no,okay,ok,everyone,please"
    ).split(",")
    if w.strip()
)

# ----------------------------
# STRICTNESS (0..1)
# ----------------------------
STRICTNESS_RAW = os.getenv("STRICTNESS", "").strip()
STRICTNESS: Optional[float] = None
if STRICTNESS_RAW != "":
    try:
        STRICTNESS = clamp(float(STRICTNESS_RAW), 0.0, 1.0)
    except:
        STRICTNESS = 0.5

STRICT_ENABLE_PASSFAIL = os.getenv("STRICT_ENABLE_PASSFAIL", "1") == "1"

PROFILE = {
    "UNCLEAR_PROB_THRESHOLD": (0.35, 0.45, 0.55),
    "VERY_UNCLEAR_THRESHOLD": (0.20, 0.25, 0.30),
    "FALLBACK_MIN_PROB": (0.50, 0.60, 0.75),
    "MIN_TRANSCRIPT_WORDS": (1, 1, 1),

    "PASS_SCORE_MIN": (60, 75, 90),
    "MIN_CONFIDENCE": (0.40, 0.55, 0.70),
    "MAX_UNCLEAR_ALLOWED": (3, 2, 1),

    "LOUD_TOO_QUIET_DBFS": (-45, -40, -35),
    "LOUD_TOO_LOUD_DBFS": (-10, -9, -8),
    "CLIP_RATIO_MAX": (0.020, 0.010, 0.005),
    "SNR_GOOD_DB": (10, 14, 18),
    "SNR_BAD_DB": (4, 6, 8),
    "WPM_TOO_SLOW": (70, 80, 90),
    "WPM_TOO_FAST": (170, 160, 150),
    "PAUSE_RATIO_MAX": (0.55, 0.50, 0.45),
}

UNCLEAR_PROB_THRESHOLD = LEGACY_UNCLEAR_PROB_THRESHOLD
VERY_UNCLEAR_THRESHOLD = LEGACY_VERY_UNCLEAR_THRESHOLD
FALLBACK_MIN_PROB = LEGACY_FALLBACK_MIN_PROB
MIN_TRANSCRIPT_WORDS = LEGACY_MIN_TRANSCRIPT_WORDS

PASS_SCORE_MIN = 75
MIN_CONFIDENCE = 0.55
MAX_UNCLEAR_ALLOWED = 2

LOUD_TOO_QUIET_DBFS = float(os.getenv("LOUD_TOO_QUIET_DBFS", "-40"))
LOUD_TOO_LOUD_DBFS = float(os.getenv("LOUD_TOO_LOUD_DBFS", "-9"))
CLIP_RATIO_MAX = float(os.getenv("CLIP_RATIO_MAX", "0.010"))
SNR_GOOD_DB = float(os.getenv("SNR_GOOD_DB", "14"))
SNR_BAD_DB = float(os.getenv("SNR_BAD_DB", "6"))
WPM_TOO_SLOW = float(os.getenv("WPM_TOO_SLOW", "80"))
WPM_TOO_FAST = float(os.getenv("WPM_TOO_FAST", "160"))
PAUSE_RATIO_MAX = float(os.getenv("PAUSE_RATIO_MAX", "0.50"))

if STRICTNESS is not None:
    UNCLEAR_PROB_THRESHOLD = tri_profile(PROFILE["UNCLEAR_PROB_THRESHOLD"], STRICTNESS)
    VERY_UNCLEAR_THRESHOLD = tri_profile(PROFILE["VERY_UNCLEAR_THRESHOLD"], STRICTNESS)
    FALLBACK_MIN_PROB = tri_profile(PROFILE["FALLBACK_MIN_PROB"], STRICTNESS)
    MIN_TRANSCRIPT_WORDS = int(round(tri_profile(PROFILE["MIN_TRANSCRIPT_WORDS"], STRICTNESS)))

    PASS_SCORE_MIN = int(round(tri_profile(PROFILE["PASS_SCORE_MIN"], STRICTNESS)))
    MIN_CONFIDENCE = tri_profile(PROFILE["MIN_CONFIDENCE"], STRICTNESS)
    MAX_UNCLEAR_ALLOWED = int(round(tri_profile(PROFILE["MAX_UNCLEAR_ALLOWED"], STRICTNESS)))

    LOUD_TOO_QUIET_DBFS = tri_profile(PROFILE["LOUD_TOO_QUIET_DBFS"], STRICTNESS)
    LOUD_TOO_LOUD_DBFS = tri_profile(PROFILE["LOUD_TOO_LOUD_DBFS"], STRICTNESS)
    CLIP_RATIO_MAX = tri_profile(PROFILE["CLIP_RATIO_MAX"], STRICTNESS)
    SNR_GOOD_DB = tri_profile(PROFILE["SNR_GOOD_DB"], STRICTNESS)
    SNR_BAD_DB = tri_profile(PROFILE["SNR_BAD_DB"], STRICTNESS)
    WPM_TOO_SLOW = tri_profile(PROFILE["WPM_TOO_SLOW"], STRICTNESS)
    WPM_TOO_FAST = tri_profile(PROFILE["WPM_TOO_FAST"], STRICTNESS)
    PAUSE_RATIO_MAX = tri_profile(PROFILE["PAUSE_RATIO_MAX"], STRICTNESS)

random.seed()

if SAVE_AUDIO:
    os.makedirs(AUDIO_SAVE_DIR, exist_ok=True)

# ----------------------------
# Load models
# ----------------------------
whisper = WhisperModel(
    WHISPER_MODEL,
    device=WHISPER_DEVICE,
    compute_type=WHISPER_COMPUTE
)

grammar_pipe = pipeline(
    task="text2text-generation",
    model=GRAMMAR_MODEL,
    device=-1,
)

# ----------------------------
# ASR2 agreement model
# ----------------------------
ASR2_ENABLE = os.getenv("ASR2_ENABLE", "0") == "1"
ASR2_MODEL = os.getenv("ASR2_MODEL", "facebook/wav2vec2-base-960h")
ASR2_SAMPLE_RATE = int(os.getenv("ASR2_SAMPLE_RATE", "16000"))

asr2 = None
ASR2_READY = False
if ASR2_ENABLE and jiwer_cer is not None:
    try:
        asr2 = pipeline(
            task="automatic-speech-recognition",
            model=ASR2_MODEL,
            device=-1,
        )
        ASR2_READY = True
    except Exception:
        ASR2_READY = False

# ----------------------------
# Lexical plausibility settings
# ----------------------------
LEX_ENABLE = os.getenv("LEX_ENABLE", "1") == "1"
LEX_SHORT_MAX_WORDS = int(os.getenv("LEX_SHORT_MAX_WORDS", "2"))
LEX_ZIPF_BAD = float(os.getenv("LEX_ZIPF_BAD", "3.2"))
LEX_ZIPF_OK = float(os.getenv("LEX_ZIPF_OK", "4.2"))
LEX_WEIGHT = float(os.getenv("LEX_WEIGHT", "0.75"))
LEX_CAP_BAD = int(os.getenv("LEX_CAP_BAD", "30"))

# ----------------------------
# Text helpers
# ----------------------------
_WORD_RE = re.compile(r"[A-Za-z']+")

def safe_words(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())

def _clean_word(token: str) -> str:
    return re.sub(r"[^A-Za-z']", "", token).lower()

def arpabet_to_simple(phones: str) -> str:
    mapping = {
        "AA": "ah", "AE": "a", "AH": "uh", "AO": "aw", "AW": "ow", "AY": "eye",
        "B": "b", "CH": "ch", "D": "d", "DH": "th", "EH": "eh", "ER": "r",
        "EY": "ay", "F": "f", "G": "g", "HH": "h", "IH": "ih", "IY": "ee",
        "JH": "j", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ng",
        "OW": "oh", "OY": "oy", "P": "p", "R": "r", "S": "s", "SH": "sh",
        "T": "t", "TH": "th", "UH": "oo", "UW": "oo", "V": "v", "W": "w",
        "Y": "y", "Z": "z", "ZH": "zh",
    }
    parts = []
    for p in phones.split():
        base = re.sub(r"\d", "", p)
        parts.append(mapping.get(base, base.lower()))
    return "-".join(parts).replace("--", "-")

def pronunciation_hint(word: str) -> Optional[str]:
    phones_list = pronouncing.phones_for_word(word.lower())
    if not phones_list:
        return None
    return arpabet_to_simple(phones_list[0])

def grammar_correction(text: str) -> Optional[str]:
    text = (text or "").strip()
    if not text:
        return None
    clipped = text[:400]
    out = grammar_pipe(clipped, max_length=256, do_sample=False)
    fixed = (out[0].get("generated_text") or "").strip()
    if not fixed:
        return None
    if fixed.lower() == clipped.lower():
        return None
    return fixed

def pick_suffix_from_content_type(content_type: str, default: str = ".wav") -> str:
    ct = (content_type or "").lower()
    if "webm" in ct:
        return ".webm"
    if "ogg" in ct:
        return ".ogg"
    if "mpeg" in ct or "mp3" in ct:
        return ".mp3"
    if "mp4" in ct or "m4a" in ct:
        return ".mp4"
    if "wav" in ct:
        return ".wav"
    return default

def make_backup_filename(ext: str, prefix: str = "rec") -> str:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    rid = uuid4().hex[:6]
    ext = ext if ext.startswith(".") else f".{ext}"
    return f"{prefix}_{ts}_{rid}{ext}"

async def save_backup_audio(data: bytes, ext: str, meta: Dict[str, Any]) -> Optional[str]:
    if not SAVE_AUDIO:
        return None
    filename = make_backup_filename(ext, prefix="audio")
    path = os.path.join(AUDIO_SAVE_DIR, filename)
    with open(path, "wb") as f:
        f.write(data)
    if SAVE_META_JSON:
        meta_path = path + ".meta.json"
        try:
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta, mf, ensure_ascii=False, indent=2)
        except:
            pass
    return path

# ----------------------------
# Word selection (focus)
# ----------------------------
def pick_focus_words(word_probs: List[Tuple[str, float]], top_k: int = 2) -> List[str]:
    cleaned = []
    for w, p in word_probs:
        w2 = _clean_word(w)
        if not w2 or len(w2) < MIN_WORD_LEN:
            continue
        if w2 in IGNORE_WORDS and p >= VERY_UNCLEAR_THRESHOLD:
            continue
        if p < UNCLEAR_PROB_THRESHOLD:
            cleaned.append((w2, p))

    cleaned.sort(key=lambda x: x[1])

    result: List[str] = []
    seen = set()
    for w2, _p in cleaned:
        if w2 not in seen:
            seen.add(w2)
            result.append(w2)
        if len(result) >= top_k:
            return result

    if FALLBACK_PICK_IF_EMPTY and not result:
        fallback = []
        for w, p in word_probs:
            w2 = _clean_word(w)
            if not w2 or len(w2) < MIN_WORD_LEN:
                continue
            if w2 in IGNORE_WORDS:
                continue
            fallback.append((w2, p))
        fallback.sort(key=lambda x: x[1])

        for w2, p in fallback:
            if w2 in seen:
                continue
            if p <= FALLBACK_MIN_PROB:
                seen.add(w2)
                result.append(w2)
            if len(result) >= min(top_k, FALLBACK_MAX_WORDS):
                break

    return result

# ----------------------------
# Audio decode + metrics
# ----------------------------
def _ffmpeg_available() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False

def ensure_wav16k_mono(src_path: str) -> Optional[str]:
    if not _ffmpeg_available():
        return None
    out_path = src_path + ".__16kmono.wav"
    try:
        cmd = ["ffmpeg", "-y", "-i", src_path, "-ac", "1", "-ar", "16000", "-vn", out_path]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return out_path
    except Exception:
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
        except:
            pass
        return None

def load_audio_mono(path: str) -> Tuple[Optional[np.ndarray], Optional[int], str]:
    if librosa is not None:
        try:
            y, sr = librosa.load(path, sr=None, mono=True)
            if y is not None and len(y) > 0:
                y = y.astype(np.float32)
                y = np.clip(y, -1.0, 1.0)
                return y, int(sr), "librosa"
        except Exception:
            pass

    if sf is not None:
        try:
            y, sr = sf.read(path, always_2d=False)
            if y is None or len(y) == 0:
                return None, None, "soundfile_empty"
            if isinstance(y, np.ndarray) and y.ndim == 2:
                y = np.mean(y, axis=1)
            y = y.astype(np.float32)
            y = np.clip(y, -1.0, 1.0)
            return y, int(sr), "soundfile"
        except Exception:
            pass

    return None, None, "decode_failed"

def dbfs_from_rms(rms: float) -> float:
    rms = max(1e-12, float(rms))
    return 20.0 * math.log10(rms)

def estimate_audio_metrics(y: np.ndarray, sr: int) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.float32)
    if len(y) < sr // 8:
        return {"ok": False, "reason": "audio_too_short"}

    rms = float(np.sqrt(np.mean(y * y)))
    loud_dbfs = dbfs_from_rms(rms)
    clip_ratio = float(np.mean(np.abs(y) >= 0.98))

    frame_len = int(0.03 * sr)
    hop = int(0.01 * sr)
    frame_len = max(frame_len, 16)
    hop = max(hop, 8)

    fr = []
    n_frames = 1 + max(0, (len(y) - frame_len) // hop)
    for i in range(n_frames):
        a = i * hop
        b = a + frame_len
        if b > len(y):
            break
        frame = y[a:b]
        fr.append(float(np.sqrt(np.mean(frame * frame))))
    if not fr:
        return {"ok": False, "reason": "no_frames"}

    fr = np.array(fr, dtype=np.float32)
    fr_db = 20.0 * np.log10(np.maximum(fr, 1e-12))

    noise_db = float(np.percentile(fr_db, 10))
    speech_db = float(np.percentile(fr_db, 90))
    snr_db = float(speech_db - noise_db)

    silence_thr = noise_db + 3.0
    pause_ratio = float(np.mean(fr_db <= silence_thr))

    return {
        "ok": True,
        "duration_s": float(len(y) / float(sr)),
        "loud_dbfs": loud_dbfs,
        "clip_ratio": clip_ratio,
        "noise_floor_db": noise_db,
        "speech_db": speech_db,
        "snr_db": snr_db,
        "pause_ratio": pause_ratio,
    }

# ----------------------------
# Transcription (Whisper)
# ----------------------------
def transcribe_file(path: str) -> Tuple[str, float, List[Tuple[str, float]], Optional[float], Optional[float]]:
    segments, _info = whisper.transcribe(
        path,
        beam_size=1,
        word_timestamps=True,
        language=WHISPER_LANGUAGE,
        vad_filter=False,
    )

    full_text_parts: List[str] = []
    word_probs: List[Tuple[str, float]] = []
    seg_logprobs: List[float] = []
    t_start = None
    t_end = None

    for seg in segments:
        if seg.text:
            full_text_parts.append(seg.text.strip())
        if getattr(seg, "avg_logprob", None) is not None:
            seg_logprobs.append(seg.avg_logprob)
        if getattr(seg, "start", None) is not None:
            if t_start is None:
                t_start = float(seg.start)
            if getattr(seg, "end", None) is not None:
                t_end = float(seg.end)

        if getattr(seg, "words", None):
            for w in seg.words:
                token = (w.word or "").strip()
                prob = float(getattr(w, "probability", 0.0) or 0.0)
                if token:
                    word_probs.append((token, prob))

    transcript = " ".join(full_text_parts).strip()

    if seg_logprobs:
        avg_lp = sum(seg_logprobs) / len(seg_logprobs)
        conf = max(0.0, min(1.0, (avg_lp + 3.0) / 3.0))
    else:
        conf = 0.0 if not transcript else 0.35

    return transcript, conf, word_probs, t_start, t_end

# ----------------------------
# ASR2 agreement
# ----------------------------
def normalize_text_simple(t: str) -> str:
    t = (t or "").lower()
    t = re.sub(r"[^a-z'\s]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def asr2_agreement_score(audio_path: str, whisper_text: str) -> Dict[str, Any]:
    if not (ASR2_ENABLE and ASR2_READY and asr2 is not None and jiwer_cer is not None):
        return {"enabled": False, "agree": 1.0, "cer": 0.0, "asr2_text": ""}

    try:
        out = asr2(audio_path)
        asr2_text = out["text"] if isinstance(out, dict) and "text" in out else str(out)
    except Exception:
        return {"enabled": True, "agree": 0.30, "cer": 0.70, "asr2_text": ""}

    a = normalize_text_simple(whisper_text)
    b = normalize_text_simple(asr2_text)

    if not a or not b:
        return {"enabled": True, "agree": 0.30, "cer": 0.70, "asr2_text": asr2_text}

    c = float(jiwer_cer(a, b))
    c = clamp(c, 0.0, 1.5)
    agree = clamp(1.0 - c, 0.0, 1.0)

    return {"enabled": True, "agree": float(agree), "cer": float(c), "asr2_text": asr2_text}

# ----------------------------
# Lexical plausibility (rare word penalty)
# ----------------------------
def lexical_plausibility(words: List[str]) -> Dict[str, Any]:
    if not zipf_frequency:
        return {"enabled": False, "plaus": 1.0, "zipf_min": 10.0, "zipf": []}
    if not words:
        return {"enabled": True, "plaus": 0.0, "zipf_min": 0.0, "zipf": []}

    z = [float(zipf_frequency(w.lower(), "en")) for w in words]
    zipf_min = min(z) if z else 0.0

    if zipf_min <= LEX_ZIPF_BAD:
        plaus = 0.05
    elif zipf_min >= LEX_ZIPF_OK:
        plaus = 1.0
    else:
        plaus = (zipf_min - LEX_ZIPF_BAD) / (LEX_ZIPF_OK - LEX_ZIPF_BAD)
        plaus = clamp(plaus, 0.05, 1.0)

    return {"enabled": True, "plaus": float(plaus), "zipf_min": float(zipf_min), "zipf": z}

# ----------------------------
# Politeness (lightweight)
# ----------------------------
POLITE_MARKERS = {"please", "thank", "thanks", "excuse", "sorry", "would you", "could you", "may i", "i would like"}
RUDE_MARKERS = {"shut up", "stupid", "idiot", "dumb", "hate", "f***", "fuck", "bitch", "asshole"}
AGGRESSIVE_MARKERS = {"now", "hurry", "give me", "do it", "listen"}

def politeness_score_from_text(text: str) -> Tuple[float, List[str]]:
    t = (text or "").lower().strip()
    notes = []
    if not t:
        return 0.5, notes

    polite_hits = sum(1 for p in POLITE_MARKERS if p in t)
    rude_hits = sum(1 for r in RUDE_MARKERS if r in t)
    aggr_hits = sum(1 for a in AGGRESSIVE_MARKERS if a in t and ("!" in t or len(t.split()) <= 6))

    score = 0.55
    if polite_hits > 0:
        score += 0.15 * min(2, polite_hits)
        notes.append("Your tone sounds polite and respectful.")
    if aggr_hits > 0:
        score -= 0.10 * min(2, aggr_hits)
        notes.append("Your tone may sound a bit demanding—try softening with please or could you.")
    if rude_hits > 0:
        score -= 0.35 * min(2, rude_hits)
        notes.append("Some wording may sound rude—try using more respectful phrasing.")

    return clamp(score, 0.0, 1.0), notes

# ----------------------------
# Fluency proxy
# ----------------------------
def levenshtein(a: str, b: str) -> int:
    a = a or ""
    b = b or ""
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]

def norm_edit_distance(a: str, b: str) -> float:
    a = (a or "").strip()
    b = (b or "").strip()
    if not a and not b:
        return 0.0
    denom = max(len(a), len(b), 1)
    return levenshtein(a, b) / float(denom)

def fluency_score(transcript: str, corrected: Optional[str], word_probs: List[Tuple[str, float]]) -> Dict[str, Any]:
    words = safe_words(transcript)
    wc = len(words)
    if wc < 2:
        return {"fluency": 0.65, "lowprob_frac": 0.0, "repeat_ratio": 0.0, "grammar_delta": 0.0}

    cleaned_probs = []
    for w, p in word_probs or []:
        w2 = _clean_word(w)
        if not w2:
            continue
        cleaned_probs.append(float(p))

    lowprob_frac = float(np.mean([1.0 if p < UNCLEAR_PROB_THRESHOLD else 0.0 for p in cleaned_probs])) if cleaned_probs else 0.35
    unique = len(set(words))
    repeat_ratio = 1.0 - (unique / max(wc, 1))

    grammar_delta = 0.0
    if corrected and corrected.strip() and corrected.strip() != (transcript or "").strip():
        grammar_delta = norm_edit_distance(transcript, corrected)

    s = STRICTNESS if STRICTNESS is not None else 0.5

    lowprob_max = tri_env("LOWPROB_FRAC_LENIENT", "LOWPROB_FRAC_MID", "LOWPROB_FRAC_STRICT", 0.35, 0.25, 0.18, s)
    repeat_max  = tri_env("REPEAT_MAX_LENIENT", "REPEAT_MAX_MID", "REPEAT_MAX_STRICT", 0.35, 0.28, 0.22, s)
    gdelta_max  = tri_env("GRAMMAR_DELTA_LENIENT", "GRAMMAR_DELTA_MID", "GRAMMAR_DELTA_STRICT", 0.10, 0.15, 0.22, s)

    def quality_from_ratio(x: float, x_ok: float, floor: float = 0.05) -> float:
        if x <= x_ok:
            return 1.0
        return max(floor, x_ok / max(x, 1e-6))

    q_lowprob = quality_from_ratio(lowprob_frac, lowprob_max, floor=0.05)
    q_repeat  = quality_from_ratio(repeat_ratio, repeat_max, floor=0.05)
    q_grammar = quality_from_ratio(grammar_delta, gdelta_max, floor=0.05)

    flu = (0.50 * q_lowprob) + (0.25 * q_repeat) + (0.25 * q_grammar)
    flu_min = float(os.getenv("FLUENCY_MIN", "0.10"))
    flu = clamp(flu, flu_min, 1.0)

    return {
        "fluency": float(flu),
        "lowprob_frac": float(lowprob_frac),
        "repeat_ratio": float(repeat_ratio),
        "grammar_delta": float(grammar_delta),
        "thresholds": {
            "lowprob_max": float(lowprob_max),
            "repeat_max": float(repeat_max),
            "gdelta_max": float(gdelta_max),
        }
    }

# ----------------------------
# Pace
# ----------------------------
def pace_wpm(words: List[str], speech_seconds: Optional[float], fallback_duration: Optional[float]) -> Optional[float]:
    if speech_seconds is None or speech_seconds <= 0:
        if fallback_duration and fallback_duration > 0:
            speech_seconds = fallback_duration
        else:
            return None
    if not words:
        return None
    return float(len(words) / speech_seconds * 60.0)

# ----------------------------
# Scoring core
# ----------------------------
def score_components(
    conf: float,
    metrics: Optional[Dict[str, Any]],
    transcript: str,
    t_start: Optional[float],
    t_end: Optional[float],
    corrected: Optional[str],
    word_probs: List[Tuple[str, float]],
    asr2_info: Dict[str, Any],
) -> Dict[str, Any]:
    words = safe_words(transcript)
    wc = len(words)

    pron = clamp(conf, 0.0, 1.0)

    clarity = 0.55
    loudness = 0.55
    delivery = 0.55
    audio_notes = []

    duration_s = None
    if metrics and metrics.get("ok"):
        duration_s = float(metrics.get("duration_s") or 0.0)

        loud_dbfs = float(metrics["loud_dbfs"])
        clip_ratio = float(metrics["clip_ratio"])
        snr_db = float(metrics["snr_db"])
        pause_ratio = float(metrics["pause_ratio"])

        # Loudness
        if loud_dbfs < LOUD_TOO_QUIET_DBFS:
            loudness = clamp((loud_dbfs - (LOUD_TOO_QUIET_DBFS - 15)) / 15.0, 0.0, 1.0)
            audio_notes.append("Your voice is too quiet—move closer to the mic or speak louder.")
        elif loud_dbfs > LOUD_TOO_LOUD_DBFS:
            loudness = clamp(((LOUD_TOO_LOUD_DBFS + 6) - loud_dbfs) / 6.0, 0.0, 1.0)
            audio_notes.append("Your voice is too loud—reduce volume or increase mic distance.")
        else:
            loudness = 1.0

        if clip_ratio > CLIP_RATIO_MAX:
            loudness = clamp(loudness * (CLIP_RATIO_MAX / max(clip_ratio, 1e-6)), 0.0, 1.0)
            audio_notes.append("Audio is clipping (distorting). Lower gain or speak softer.")

        # Clarity from SNR
        if snr_db >= SNR_GOOD_DB:
            clarity = 1.0
        elif snr_db <= SNR_BAD_DB:
            clarity = 0.20
            audio_notes.append("The recording is noisy or muffled—reduce background noise and speak clearly.")
        else:
            clarity = clamp((snr_db - SNR_BAD_DB) / (SNR_GOOD_DB - SNR_BAD_DB), 0.20, 1.0)
            if clarity < 0.6:
                audio_notes.append("Your voice is somewhat unclear—try slower, clearer syllables.")

        # Delivery from pace + pauses
        speech_s = None
        if t_start is not None and t_end is not None and t_end > t_start:
            speech_s = (t_end - t_start)

        wpm = pace_wpm(words, speech_s, duration_s)
        wpm = wpm or 0.0

        pace_score = 1.0
        if wpm > 0:
            if wpm < WPM_TOO_SLOW:
                pace_score = clamp(wpm / WPM_TOO_SLOW, 0.0, 1.0)
            elif wpm > WPM_TOO_FAST:
                pace_score = clamp(WPM_TOO_FAST / wpm, 0.0, 1.0)
            else:
                pace_score = 1.0

        pause_penalty = 1.0
        if pause_ratio > PAUSE_RATIO_MAX:
            pause_penalty = clamp(PAUSE_RATIO_MAX / pause_ratio, 0.0, 1.0)

        delivery = clamp(pace_score * pause_penalty, 0.0, 1.0)
        metrics["wpm"] = float(wpm)

    polite_score, polite_notes = politeness_score_from_text(transcript)

    flu_data = {"fluency": 0.65}
    if os.getenv("FLUENCY_ENABLE", "1") == "1":
        flu_data = fluency_score(transcript, corrected, word_probs)
    fluency = float(flu_data.get("fluency", 0.65))

    # Short utterances: deweight fluency
    w_flu_base = clamp(float(os.getenv("FLUENCY_WEIGHT", "0.50")), 0.0, 0.75)
    w_flu = min(w_flu_base, 0.10) if wc <= 1 else w_flu_base

    rem = max(0.0, 1.0 - w_flu)
    w_pron = 0.30 * rem
    w_clarity = 0.30 * rem
    w_loud = 0.15 * rem
    w_delivery = 0.15 * rem
    w_polite = 0.10 * rem

    combined = (
        w_flu * fluency +
        w_pron * pron +
        w_clarity * clarity +
        w_loud * loudness +
        w_delivery * delivery +
        w_polite * polite_score
    )
    combined = clamp(combined, 0.0, 1.0)

    # Lexical plausibility penalty (rare word on short utterance)
    lex_info = {"enabled": False}
    if LEX_ENABLE and zipf_frequency and wc > 0 and wc <= LEX_SHORT_MAX_WORDS:
        lex_info = lexical_plausibility(words)
        plaus = float(lex_info.get("plaus", 1.0))
        combined = clamp(combined * ((1.0 - LEX_WEIGHT) + LEX_WEIGHT * plaus), 0.0, 1.0)
        if float(lex_info.get("zipf_min", 10.0)) <= LEX_ZIPF_BAD:
            combined = min(combined, LEX_CAP_BAD / 100.0)

    # ASR2 agreement penalty
    agree = float(asr2_info.get("agree", 1.0))
    asr2w = clamp(float(os.getenv("ASR2_WEIGHT", "0.65")), 0.0, 0.95)
    asr2pow = clamp(float(os.getenv("ASR2_POWER", "2.7")), 1.0, 6.0)
    low_agree = clamp(float(os.getenv("ASR2_LOW_AGREE", "0.65")), 0.0, 1.0)
    cap_low = int(os.getenv("ASR2_CAP_LOW", "20"))

    agree_mult = clamp(agree ** asr2pow, 0.0, 1.0)
    combined = clamp(combined * ((1.0 - asr2w) + asr2w * agree_mult), 0.0, 1.0)
    if agree < low_agree:
        combined = min(combined, cap_low / 100.0)

    if wc == 0:
        combined = min(combined, 0.35)

    score = int(round(clamp(combined, 0.0, 1.0) * 100))

    return {
        "score": score,
        "pron": float(pron),
        "clarity": float(clarity),
        "loudness": float(loudness),
        "delivery": float(delivery),
        "politeness": float(polite_score),
        "fluency": float(fluency),
        "fluency_detail": flu_data,
        "asr2": asr2_info,
        "lexical": lex_info,
        "polite_notes": polite_notes,
        "audio_notes": audio_notes,
        "word_count": wc,
    }

# ----------------------------
# Feedback builder (single-line + single quotes)
# ----------------------------
def build_feedback(
    score: int,
    transcript: str,
    focus_words: List[str],
    corrected: Optional[str],
    comp: Dict[str, Any],
) -> str:
    words = safe_words(transcript)

    # 0 words
    if len(words) == 0:
        out = "I couldn’t catch any clear spoken word in this recording. Try speaking closer to the microphone and say the word clearly."
        for n in comp.get("audio_notes", [])[:2]:
            out += " " + n
        return finalize_message(out)

    # 1 word (valid)
    if len(words) == 1:
        notes = []
        asr2 = comp.get("asr2", {})
        lex = comp.get("lexical", {})
        if asr2.get("enabled") and float(asr2.get("agree", 1.0)) < 0.70:
            notes.append("That word was hard to recognize—try slower pronunciation and clearer syllables.")
        if lex.get("enabled") and float(lex.get("zipf_min", 10.0)) <= LEX_ZIPF_BAD:
            notes.append("It was recognized as an uncommon term—this often happens when pronunciation is unclear.")
        for n in comp.get("audio_notes", [])[:1]:
            notes.append(n)

        word_notes = []
        if focus_words:
            w = focus_words[0]
            hint = pronunciation_hint(w)
            if hint:
                word_notes.append(f"The word {q(w)} sounded unclear — try saying it like {q(hint)}.")
            else:
                word_notes.append(f"The word {q(w)} sounded unclear — try pronouncing it more slowly and clearly.")

        if score >= 80:
            out = "Good attempt."
            if notes:
                out += " " + " ".join(notes)
            if word_notes:
                out += " " + " ".join(word_notes)
            return finalize_message(out)

        if score >= 45:
            out = "Your pronunciation was not very clear for this word."
            if notes:
                out += " " + " ".join(notes)
            if word_notes:
                out += " " + " ".join(word_notes)
            out += " Try repeating the word slowly with steady volume."
            return finalize_message(out)

        out = "This word was very unclear."
        if notes:
            out += " " + " ".join(notes)
        if word_notes:
            out += " " + " ".join(word_notes)
        out += " Say it slowly, one clean syllable at a time, then repeat."
        return finalize_message(out)

    # Multi-word feedback
    word_notes = []
    for w in (focus_words or [])[:MAX_FLAG_WORDS]:
        hint = pronunciation_hint(w)
        if hint:
            word_notes.append(f"The word {q(w)} sounded unclear — try saying it like {q(hint)}.")
        else:
            word_notes.append(f"The word {q(w)} sounded unclear — try pronouncing it more slowly and clearly.")

    grammar_note = ""
    if corrected and corrected.strip() and corrected.strip() != transcript.strip() and score < 70:
        grammar_note = f"Additionally, you can improve grammar like this: {q(corrected.strip())}."

    extra_notes = []
    asr2 = comp.get("asr2", {})
    if asr2.get("enabled") and float(asr2.get("agree", 1.0)) < 0.70:
        extra_notes.append("Many words were hard to recognize—your pronunciation may be unclear or non-standard.")
    lex = comp.get("lexical", {})
    if lex.get("enabled") and float(lex.get("zipf_min", 10.0)) <= LEX_ZIPF_BAD:
        extra_notes.append("Some words were recognized as uncommon terms—this often happens when pronunciation is unclear.")
    extra_notes.extend(comp.get("audio_notes", []))
    extra_notes.extend(comp.get("polite_notes", []))

    if score >= 85:
        msg = ["Great job! Your delivery sounded clear and confident."]
        if extra_notes:
            msg.append(extra_notes[0])
        msg.append("Keep practicing with consistent volume and natural pacing.")
        return finalize_message(" ".join([m for m in msg if m]))

    if 65 <= score < 85:
        msg = ["Good effort overall—your message was understandable, with a few things to polish."]
        msg.extend(extra_notes[:2] if extra_notes else [])
        if word_notes:
            msg.append(" ".join(word_notes))
        if grammar_note:
            msg.append(grammar_note)
        msg.append("Try a slightly slower pace and clearer syllables to improve delivery.")
        return finalize_message(" ".join([m for m in msg if m]))

    if 45 <= score < 65:
        msg = ["Your message was partially understandable, but major pronunciation or fluency issues were detected."]
        msg.extend(extra_notes[:3] if extra_notes else [])
        if word_notes:
            msg.append(" ".join(word_notes))
        if grammar_note:
            msg.append(grammar_note)
        msg.append("Focus on clear syllables, steady volume, and slower pace in your next attempt.")
        return finalize_message(" ".join([m for m in msg if m]))

    msg = ["Your vocal delivery needs major improvement, but keep going."]
    msg.extend(extra_notes[:3] if extra_notes else [])
    if word_notes:
        msg.append(" ".join(word_notes))
    if grammar_note:
        msg.append(grammar_note)
    msg.append("Practice one short sentence at a time. Speak clearly and avoid rushing.")
    return finalize_message(" ".join([m for m in msg if m]))

# ----------------------------
# Pass/Fail
# ----------------------------
def strict_pass(score: int, conf: float, focus_words: List[str], comp: Dict[str, Any]) -> bool:
    if STRICTNESS is None:
        return True
    if STRICTNESS <= 0.0:
        return True
    if not STRICT_ENABLE_PASSFAIL:
        return True

    if score < PASS_SCORE_MIN:
        return False
    if conf < MIN_CONFIDENCE:
        return False
    if len(focus_words) > MAX_UNCLEAR_ALLOWED:
        return False

    if STRICTNESS >= 0.5:
        if comp.get("clarity", 0.0) < 0.55:
            return False
        if comp.get("loudness", 0.0) < 0.50:
            return False
        if comp.get("delivery", 0.0) < 0.45:
            return False
        asr2 = comp.get("asr2", {})
        if asr2.get("enabled") and float(asr2.get("agree", 1.0)) < float(os.getenv("ASR2_LOW_AGREE", "0.65")):
            return False

    return True

def assume_request_route(name: str) -> str:
    return name

# ----------------------------
# API
# ----------------------------
@app.post("/analyze")
async def analyze_upload(file: UploadFile = File(...), debug: bool = Query(False)):
    if not file:
        raise HTTPException(status_code=400, detail="No file uploaded")

    suffix = os.path.splitext(file.filename or "")[1].lower()
    if not suffix:
        suffix = pick_suffix_from_content_type(file.content_type, default=".wav")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    backup_meta = {
        "route": assume_request_route("/analyze"),
        "time_unix": int(time.time()),
        "filename": file.filename,
        "content_type": file.content_type,
        "size_bytes": len(data),
        "ext": suffix,
    }
    backup_path = await save_backup_audio(data, suffix, backup_meta)

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
        tmp.write(data)

    wav_path = ensure_wav16k_mono(tmp_path)

    try:
        metric_src = wav_path if wav_path else tmp_path
        y, sr, decode_tag = load_audio_mono(metric_src)
        if y is not None and sr is not None:
            metrics = estimate_audio_metrics(y, sr)
            metrics["decode"] = decode_tag
        else:
            metrics = {"ok": False, "reason": "decode_failed", "decode": decode_tag}

        transcript, conf, word_probs, t_start, t_end = transcribe_file(tmp_path)
        focus = pick_focus_words(word_probs, top_k=MAX_FLAG_WORDS)
        corrected = grammar_correction(transcript)

        asr2_src = wav_path if wav_path else tmp_path
        asr2_info = asr2_agreement_score(asr2_src, transcript)

        comp = score_components(conf, metrics, transcript, t_start, t_end, corrected, word_probs, asr2_info)
        score = int(comp["score"])
        message = build_feedback(score, transcript, focus, corrected, comp)

        passed = strict_pass(score, conf, focus, comp)

        payload: Dict[str, Any] = {"score": score, "message": message}
        if STRICTNESS is not None:
            payload["passed"] = passed
            payload["strictness"] = STRICTNESS

        if debug:
            payload["debug"] = {
                "transcript": transcript,
                "confidence": conf,
                "focus_words": focus,
                "saved_backup_path": backup_path,
                "wav_for_asr2": wav_path,
                "audio_metrics": metrics,
                "components": {
                    "pron": comp.get("pron"),
                    "clarity": comp.get("clarity"),
                    "loudness": comp.get("loudness"),
                    "delivery": comp.get("delivery"),
                    "politeness": comp.get("politeness"),
                    "fluency": comp.get("fluency"),
                    "fluency_detail": comp.get("fluency_detail"),
                    "asr2": comp.get("asr2"),
                    "lexical": comp.get("lexical"),
                }
            }

        return JSONResponse(payload)

    finally:
        try:
            if not KEEP_TMP_FILES and os.path.exists(tmp_path):
                os.remove(tmp_path)
        except:
            pass
        try:
            if wav_path and (not KEEP_TMP_FILES) and os.path.exists(wav_path):
                os.remove(wav_path)
        except:
            pass


@app.post("/analyze-bytes")
async def analyze_bytes(request: Request, debug: bool = Query(False)):
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Request body is empty")

    ext = pick_suffix_from_content_type(request.headers.get("content-type", ""), default=".wav")

    backup_meta = {
        "route": assume_request_route("/analyze-bytes"),
        "time_unix": int(time.time()),
        "content_type": request.headers.get("content-type", ""),
        "size_bytes": len(body),
        "ext": ext,
    }
    backup_path = await save_backup_audio(body, ext, backup_meta)

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp_path = tmp.name
        tmp.write(body)

    wav_path = ensure_wav16k_mono(tmp_path)

    try:
        metric_src = wav_path if wav_path else tmp_path
        y, sr, decode_tag = load_audio_mono(metric_src)
        if y is not None and sr is not None:
            metrics = estimate_audio_metrics(y, sr)
            metrics["decode"] = decode_tag
        else:
            metrics = {"ok": False, "reason": "decode_failed", "decode": decode_tag}

        transcript, conf, word_probs, t_start, t_end = transcribe_file(tmp_path)
        focus = pick_focus_words(word_probs, top_k=MAX_FLAG_WORDS)
        corrected = grammar_correction(transcript)

        asr2_src = wav_path if wav_path else tmp_path
        asr2_info = asr2_agreement_score(asr2_src, transcript)

        comp = score_components(conf, metrics, transcript, t_start, t_end, corrected, word_probs, asr2_info)
        score = int(comp["score"])
        message = build_feedback(score, transcript, focus, corrected, comp)

        passed = strict_pass(score, conf, focus, comp)

        payload: Dict[str, Any] = {"score": score, "message": message}
        if STRICTNESS is not None:
            payload["passed"] = passed
            payload["strictness"] = STRICTNESS

        if debug:
            payload["debug"] = {
                "transcript": transcript,
                "confidence": conf,
                "focus_words": focus,
                "saved_backup_path": backup_path,
                "wav_for_asr2": wav_path,
                "audio_metrics": metrics,
                "components": {
                    "pron": comp.get("pron"),
                    "clarity": comp.get("clarity"),
                    "loudness": comp.get("loudness"),
                    "delivery": comp.get("delivery"),
                    "politeness": comp.get("politeness"),
                    "fluency": comp.get("fluency"),
                    "fluency_detail": comp.get("fluency_detail"),
                    "asr2": comp.get("asr2"),
                    "lexical": comp.get("lexical"),
                }
            }

        return JSONResponse(payload)

    finally:
        try:
            if not KEEP_TMP_FILES and os.path.exists(tmp_path):
                os.remove(tmp_path)
        except:
            pass
        try:
            if wav_path and (not KEEP_TMP_FILES) and os.path.exists(wav_path):
                os.remove(wav_path)
        except:
            pass


@app.get("/health")
def health():
    return {"ok": True}
