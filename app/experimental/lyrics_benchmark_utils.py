from __future__ import annotations

import re
import subprocess
import threading
from typing import Any

import jiwer


def normalize_text(text: str) -> str:
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text.casefold())
    return " ".join(word.replace("’", "'") for word in words)


def repeated_lines(text: str) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    originals: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = normalize_text(raw_line)
        if len(line.split()) < 3:
            continue
        counts[line] = counts.get(line, 0) + 1
        originals.setdefault(line, raw_line.strip())
    return [
        {"text": originals[line], "count": count}
        for line, count in counts.items()
        if count > 1
    ]


def evaluate_text(reference: str, hypothesis: str) -> dict[str, Any] | None:
    reference_normalized = normalize_text(reference)
    hypothesis_normalized = normalize_text(hypothesis)
    if not reference_normalized:
        return None
    words = jiwer.process_words(reference_normalized, hypothesis_normalized)
    characters = jiwer.process_characters(reference_normalized, hypothesis_normalized)
    return {
        "reference_word_count": len(reference_normalized.split()),
        "hypothesis_word_count": len(hypothesis_normalized.split()),
        "word_error_rate": words.wer,
        "character_error_rate": characters.cer,
        "substitutions": words.substitutions,
        "deletions_missing_words": words.deletions,
        "insertions_extra_words": words.insertions,
        "hits": words.hits,
        "repeated_lines_in_hypothesis": repeated_lines(hypothesis),
    }


class GpuMemoryMonitor:
    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.samples_mib: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _read_used_mib() -> float | None:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
            )
            if result.returncode != 0:
                return None
            return float(result.stdout.strip().splitlines()[0].strip())
        except (FileNotFoundError, IndexError, ValueError, subprocess.TimeoutExpired):
            return None

    def start(self) -> None:
        value = self._read_used_mib()
        if value is not None:
            self.samples_mib.append(value)

        def sample() -> None:
            while not self._stop.wait(self.interval_s):
                value = self._read_used_mib()
                if value is not None:
                    self.samples_mib.append(value)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float | None]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if not self.samples_mib:
            return {"baseline_mib": None, "peak_mib": None, "peak_delta_mib": None}
        baseline = self.samples_mib[0]
        peak = max(self.samples_mib)
        return {
            "baseline_mib": baseline,
            "peak_mib": peak,
            "peak_delta_mib": max(0.0, peak - baseline),
        }
