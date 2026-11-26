from faster_whisper import WhisperModel

model = WhisperModel("base", device="cpu", compute_type="int8")

def transcribe_audio(file_path: str) -> list[dict]:
    segments, info = model.transcribe(file_path, beam_size=5, language="ru")
    results = []
    for seg in segments:
        results.append({
            "text": seg.text.strip(),
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "confidence": round(seg.avg_logprob, 3),
        })
    return results