"""Run the isolated Stage 5E.2 official BART-fusion feasibility test.

The adapter preserves the released architecture and checkpoint while replacing
only the repository's hard-coded Linux audio path loader. It reads existing
confirmed lyrics and canonical full-mix audio, and writes only to the separate
evaluation directory. It never reads or writes project.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Iterator

import numpy as np
import psutil
import soundfile as sf
import torch
import torchaudio.functional as audio_functional
from transformers import BartConfig, BartTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "app/config/bart_fusion_feasibility.json"
DEFAULT_CASES = PROJECT_ROOT / "data/evaluation/stage5e2_bart_fusion_cases.json"

STOPWORDS = {
    "a", "about", "all", "also", "am", "an", "and", "are", "as", "at",
    "be", "because", "been", "but", "by", "can", "could", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his",
    "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on",
    "or", "our", "ours", "she", "so", "song", "that", "the", "their", "them",
    "they", "this", "to", "was", "we", "were", "what", "when", "where", "which",
    "who", "will", "with", "would", "you", "your", "yours", "think", "lyrics",
    "not", "oh", "can't", "you're", "i'm", "he's", "she's", "they're"
}

RELATIONSHIP_TERMS = {
    "boyfriend", "brother", "child", "daughter", "father", "friend", "friendship",
    "girlfriend", "husband", "lover", "mother", "parent", "partner", "sister", "son",
    "wife", "woman", "women", "man", "men", "boy", "girl"
}

EMOTION_TERMS = {
    "affection", "afraid", "anger", "angry", "confident", "confusion", "fear",
    "grief", "happy", "hope", "hopeful", "joy", "lonely", "loneliness", "longing",
    "love", "regret", "sad", "sadness", "tender", "tenderness", "uncertain",
    "uncertainty", "vulnerable", "warm", "wistful"
}

SAFE_INTERPRETIVE_TERMS = EMOTION_TERMS | {
    "emotion", "emotional", "express", "expresses", "feeling", "feelings", "feels",
    "interpretation", "meaning", "means", "possibly", "possible", "says", "saying",
    "singer", "speaker", "suggest", "suggests", "theme", "themes", "trying", "wants"
}

IMAGERY_TERMS = {
    "cloud", "dark", "darkness", "day", "door", "dream", "eyes", "fire", "forest",
    "hand", "heart", "home", "light", "moon", "night", "ocean", "picture", "rain",
    "river", "road", "room", "sea", "shadow", "sky", "stars", "sun", "window", "woods"
}

TURN_MARKERS = {"but", "however", "instead", "now", "then", "though", "until", "yet"}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def content_tokens(text: str) -> list[str]:
    return [token for token in tokens(text) if token not in STOPWORDS and len(token) > 1]


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if part.strip()]


def lexical_overlap(left: str, right: str) -> float:
    left_tokens = set(content_tokens(left))
    right_tokens = set(content_tokens(right))
    if not left_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens)


def unsupported_specifics(sentence: str, lyrics: str) -> list[str]:
    lyric_tokens = set(tokens(lyrics))
    findings: list[str] = []
    for number in re.findall(r"\b\d+(?:[./-]\d+)*\b", sentence):
        if number.lower() not in lyric_tokens:
            findings.append(f"unsupported_number:{number}")
    for word in set(content_tokens(sentence)) & RELATIONSHIP_TERMS:
        if word not in lyric_tokens:
            findings.append(f"unsupported_relationship:{word}")
    for match in re.finditer(r"(?<![.!?]\s)\b[A-Z][a-z]{2,}\b", sentence):
        if match.group(0).lower() not in lyric_tokens:
            findings.append(f"unsupported_capitalized_detail:{match.group(0)}")
    return sorted(set(findings))


def best_supporting_lines(sentence: str, lines: list[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    ranked = []
    for line in lines:
        score = lexical_overlap(sentence, line["text"])
        if score > 0:
            ranked.append((score, line))
    ranked.sort(key=lambda item: (-item[0], item[1]["line_id"]))
    return [
        {
            "line_id": line["line_id"],
            "lyrics": line["text"],
            "overlap": round(score, 4),
        }
        for score, line in ranked[:limit]
    ]


def ground_interpretation(raw: str, lines: list[dict[str, Any]]) -> dict[str, Any]:
    full_lyrics = "\n".join(line["text"] for line in lines)
    lyric_content = set(content_tokens(full_lyrics))
    sentence_audit = []
    accepted = []
    for sentence in split_sentences(raw):
        overlap = lexical_overlap(sentence, full_lyrics)
        specifics = unsupported_specifics(sentence, full_lyrics)
        sentence_content = set(content_tokens(sentence))
        unsupported_novel_terms = sorted(
            sentence_content - lyric_content - SAFE_INTERPRETIVE_TERMS
        )
        supporting = best_supporting_lines(sentence, lines)
        is_supported = (
            len(sentence_content) >= 3
            and overlap >= 0.45
            and not specifics
            and not unsupported_novel_terms
            and bool(supporting)
        )
        record = {
            "text": sentence,
            "lexical_overlap": round(overlap, 4),
            "supporting_lyric_lines": supporting,
            "unsupported_specifics": specifics,
            "unsupported_novel_terms": unsupported_novel_terms,
            "accepted_as_grounded": is_supported,
        }
        sentence_audit.append(record)
        if is_supported:
            accepted.append(record)

    lyric_counter = Counter(content_tokens(full_lyrics))
    model_tokens = set(content_tokens(raw))
    theme_terms = [
        word for word, _ in lyric_counter.most_common()
        if word in model_tokens and word not in EMOTION_TERMS
    ][:5]
    atmosphere = sorted(set(content_tokens(raw)) & EMOTION_TERMS)
    relationships = sorted(set(content_tokens(raw)) & set(content_tokens(full_lyrics)) & RELATIONSHIP_TERMS)
    imagery = [
        word for word, count in lyric_counter.most_common()
        if count >= 1 and word in model_tokens and word in IMAGERY_TERMS
    ][:5]
    turning_lines = []
    for line in lines:
        if set(tokens(line["text"])) & TURN_MARKERS:
            turning_lines.append({"line_id": line["line_id"], "lyrics": line["text"]})
    supporting_lines: dict[str, dict[str, Any]] = {}
    for item in accepted:
        for line in item["supporting_lyric_lines"]:
            supporting_lines[line["line_id"]] = line

    rejected = [item for item in sentence_audit if not item["accepted_as_grounded"]]
    central = None
    if accepted:
        text = re.sub(r"^(?:i think|this song is about)\s+", "", accepted[0]["text"], flags=re.I)
        central = f"One possible interpretation is that {text[0].lower() + text[1:] if text else text}"

    uncertainty = [
        "The checkpoint generates free-form user-style commentary rather than verified factual analysis."
    ]
    if rejected:
        uncertainty.append(
            f"{len(rejected)} of {len(sentence_audit)} generated sentences were withheld from structured claims because grounding evidence was insufficient."
        )
    if not accepted:
        uncertainty.append("No generated sentence met the conservative grounding threshold.")

    return {
        "possible_central_situation": central,
        "main_themes": theme_terms,
        "relationship_or_characters": relationships,
        "recurring_imagery": imagery,
        "emotional_atmosphere": atmosphere or ["ambiguous"],
        "emotional_progression": [item["text"] for item in accepted[1:4]],
        "important_turning_points": turning_lines[:5],
        "supporting_lyric_lines": list(supporting_lines.values()),
        "uncertainty_notes": uncertainty,
        "sentence_grounding_audit": sentence_audit,
    }


def load_case(project_id: str, title: str) -> dict[str, Any]:
    project = PROJECT_ROOT / "data/projects" / project_id
    alignment_path = project / "working/lyrics/word_alignment.json"
    stage5d_path = project / "working/analysis/guidance/stage5d/layered_guidance_experimental.json"
    canonical_audio = project / "working/audio/canonical.wav"
    missing = [str(path) for path in (alignment_path, stage5d_path, canonical_audio) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing feasibility input: " + ", ".join(missing))
    alignment = load_json(alignment_path)
    lines = [
        {
            "line_id": str(line["line_id"]),
            "text": str(line.get("text") or "").strip(),
            "start_s": line.get("start_s"),
            "end_s": line.get("end_s"),
        }
        for line in alignment.get("lines", [])
        if str(line.get("text") or "").strip()
    ]
    stage5d = load_json(stage5d_path)
    return {
        "project_id": project_id,
        "title": title,
        "lines": lines,
        "lyrics": "\n".join(line["text"] for line in lines),
        "audio_path": canonical_audio,
        "stage5d_song_context": stage5d.get("song_context"),
        "source_hashes": {
            "word_alignment": sha256(alignment_path),
            "stage5d": sha256(stage5d_path),
            "canonical_audio": sha256(canonical_audio),
        },
    }


def load_waveform(path: Path, sample_rate: int, seconds: float) -> torch.Tensor:
    audio, original_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1, dtype=np.float32)
    waveform = torch.from_numpy(mono)
    if original_rate != sample_rate:
        waveform = audio_functional.resample(waveform, original_rate, sample_rate)
    target = int(round(sample_rate * seconds))
    if waveform.numel() < target:
        waveform = torch.nn.functional.pad(waveform, (0, target - waveform.numel()))
    return waveform[:target].unsqueeze(0)


def encode_waveform(encoder: torch.nn.Module, waveform: torch.Tensor) -> torch.Tensor:
    spectrogram = encoder.spec(waveform)
    x = encoder.spec_bn(encoder.to_db(spectrogram).unsqueeze(1))
    for layer_name in ("layer1", "layer2", "layer3", "layer4", "layer5", "layer6", "layer7"):
        x = getattr(encoder, layer_name)(x)
    x = encoder.append_cls(x.squeeze(2).permute(0, 2, 1))
    return encoder.encoder(x)[-1]


class OfficialBartFusion(torch.nn.Module):
    def __init__(self, config: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        source = PROJECT_ROOT / config["paths"]["source_directory"]
        sys.path.insert(0, str(source))
        from modeling_bart import BartForMultimodalGeneration
        from music_encoder import CNNSA

        tokenizer_path = PROJECT_ROOT / config["paths"]["bart_tokenizer"]
        checkpoint_path = PROJECT_ROOT / config["paths"]["checkpoint"]
        self.tokenizer = BartTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        bart_config = BartConfig.from_pretrained(tokenizer_path, local_files_only=True)
        self.music_encoder = CNNSA()
        self.bart = BartForMultimodalGeneration(
            bart_config,
            fusion_layers=[4, 5],
            use_forget_gate=False,
            dim_common=768,
            n_attn_heads=1,
        )
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        incompatible = self.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"Checkpoint mismatch: {incompatible}")
        self.device = device
        self.to(device).eval()

    @torch.inference_mode()
    def interpret(self, lyrics: str, waveform: torch.Tensor, settings: dict[str, Any]) -> str:
        encoded = self.tokenizer(
            [lyrics],
            padding=True,
            truncation=True,
            max_length=int(settings["max_tokens"]),
            return_tensors="pt",
        )
        music_features = encode_waveform(self.music_encoder, waveform.to(self.device))
        output_ids = self.bart.generate(
            encoded["input_ids"].to(self.device),
            attention_mask=encoded["attention_mask"].to(self.device),
            num_beams=int(settings["num_beams"]),
            max_length=int(settings["max_length"]),
            early_stopping=bool(settings["early_stopping"]),
            do_sample=bool(settings["do_sample"]),
            music_features=music_features,
        )
        return self.tokenizer.decode(
            output_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True
        ).strip()


@contextmanager
def monitor_memory() -> Iterator[dict[str, float]]:
    process = psutil.Process(os.getpid())
    metrics = {"peak_process_rss_mb": process.memory_info().rss / (1024 * 1024)}
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(0.05):
            metrics["peak_process_rss_mb"] = max(
                metrics["peak_process_rss_mb"], process.memory_info().rss / (1024 * 1024)
            )

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield metrics
    finally:
        stop.set()
        thread.join()
        metrics["peak_process_rss_mb"] = round(metrics["peak_process_rss_mb"], 2)


def write_review_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fields = [
        "project_id", "title", "bart_fusion_interpretation", "stage5d_central_situation",
        "meaning_accuracy", "groundedness", "emotional_usefulness", "specificity",
        "excessive_invention", "preferred_interpretation", "comments"
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({
                "project_id": result["project_id"],
                "title": result["title"],
                "bart_fusion_interpretation": result["raw_interpretation"],
                "stage5d_central_situation": (result.get("stage5d_song_context") or {}).get(
                    "possible_central_situation", ""
                ),
                "meaning_accuracy": "",
                "groundedness": "",
                "emotional_usefulness": "",
                "specificity": "",
                "excessive_invention": "",
                "preferred_interpretation": "",
                "comments": "",
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--reprocess-existing",
        action="store_true",
        help="Reapply deterministic grounding to existing raw outputs without loading the model.",
    )
    args = parser.parse_args()
    config = load_json(args.config)
    checkpoint = PROJECT_ROOT / config["paths"]["checkpoint"]
    if sha256(checkpoint) != config["official_source"]["checkpoint_sha256"]:
        raise RuntimeError("Official checkpoint SHA-256 does not match the pinned configuration.")
    if args.reprocess_existing:
        output_directory = PROJECT_ROOT / config["paths"]["output_directory"]
        cases = load_json(args.cases)["cases"]
        refreshed: dict[str, dict[str, int]] = {}
        for case in cases:
            bundle = load_case(str(case["project_id"]), str(case["title"]))
            output_path = output_directory / f"{bundle['project_id']}_bart_fusion.json"
            result = load_json(output_path)
            result["structured_interpretation"] = ground_interpretation(
                str(result["raw_interpretation"]), bundle["lines"]
            )
            output_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            audit = result["structured_interpretation"]["sentence_grounding_audit"]
            refreshed[bundle["project_id"]] = {
                "accepted_grounded_sentences": sum(row["accepted_as_grounded"] for row in audit),
                "generated_sentences": len(audit),
            }
            print(f"Reprocessed: {output_path}")
        summary_path = output_directory / "bart_fusion_feasibility_summary.json"
        if summary_path.exists():
            summary = load_json(summary_path)
            for item in summary.get("results", []):
                item.update(refreshed.get(str(item.get("project_id")), {}))
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the released BART-fusion architecture on this test machine.")
    torch.manual_seed(int(config["generation"]["seed"]))
    torch.cuda.manual_seed_all(int(config["generation"]["seed"]))
    device = torch.device("cuda")
    started = time.perf_counter()
    with monitor_memory() as load_memory:
        model = OfficialBartFusion(config, device)
    load_seconds = time.perf_counter() - started
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Strict checkpoint load succeeded: {parameter_count:,} parameters")
    print(f"Model load: {load_seconds:.2f}s; process RSS peak: {load_memory['peak_process_rss_mb']:.2f} MB")
    if args.check_only:
        return

    output_directory = PROJECT_ROOT / config["paths"]["output_directory"]
    output_directory.mkdir(parents=True, exist_ok=True)
    cases = load_json(args.cases)["cases"]
    results = []
    for case in cases:
        bundle = load_case(str(case["project_id"]), str(case["title"]))
        waveform = load_waveform(
            bundle["audio_path"],
            int(config["audio"]["sample_rate"]),
            float(config["audio"]["duration_seconds"]),
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        song_started = time.perf_counter()
        with monitor_memory() as song_memory:
            raw = model.interpret(bundle["lyrics"], waveform, {
                **config["generation"], "max_tokens": config["lyrics"]["max_tokens"]
            })
        runtime = time.perf_counter() - song_started
        structured = ground_interpretation(raw, bundle["lines"])
        result = {
            "schema_version": 1,
            "status": "experimental_comparison_only",
            "created_at_utc": utc_now(),
            "project_id": bundle["project_id"],
            "title": bundle["title"],
            "model": {
                "name": "BART-fusion",
                "checkpoint": config["official_source"]["checkpoint_file"],
                "checkpoint_sha256": config["official_source"]["checkpoint_sha256"],
                "source_commit": config["official_source"]["commit"],
                "parameter_count": parameter_count,
            },
            "input": {
                "lyrics_source": "confirmed_word_alignment_lines",
                "lyric_line_count": len(bundle["lines"]),
                "lyric_word_count": len(tokens(bundle["lyrics"])),
                "audio_source": str(bundle["audio_path"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "audio_segment_seconds": config["audio"]["duration_seconds"],
                "sample_rate": config["audio"]["sample_rate"],
            },
            "raw_interpretation": raw,
            "structured_interpretation": structured,
            "stage5d_song_context": bundle["stage5d_song_context"],
            "runtime": {
                "inference_seconds": round(runtime, 4),
                "peak_cuda_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
                "peak_cuda_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
                **song_memory,
            },
            "source_hashes": bundle["source_hashes"],
            "immutability": {
                "production_stage5d_modified": False,
                "project_json_read_or_modified": False,
                "project_outputs_modified": False,
            },
        }
        output_path = output_directory / f"{bundle['project_id']}_bart_fusion.json"
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(result)
        print(f"{bundle['title']}: {runtime:.2f}s -> {output_path}", flush=True)

    review_path = output_directory / "bart_fusion_human_review.csv"
    write_review_csv(review_path, results)
    summary = {
        "schema_version": 1,
        "status": "experimental_comparison_only",
        "created_at_utc": utc_now(),
        "model_load_seconds": round(load_seconds, 4),
        "model_load_peak_process_rss_mb": load_memory["peak_process_rss_mb"],
        "parameter_count": parameter_count,
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "cuda_device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "project_count": len(results),
        "mean_inference_seconds": round(
            sum(item["runtime"]["inference_seconds"] for item in results) / len(results), 4
        ),
        "results": [
            {
                "project_id": item["project_id"],
                "title": item["title"],
                "artifact": f"{item['project_id']}_bart_fusion.json",
                "runtime": item["runtime"],
                "accepted_grounded_sentences": sum(
                    row["accepted_as_grounded"]
                    for row in item["structured_interpretation"]["sentence_grounding_audit"]
                ),
                "generated_sentences": len(
                    item["structured_interpretation"]["sentence_grounding_audit"]
                ),
            }
            for item in results
        ],
    }
    summary_path = output_directory / "bart_fusion_feasibility_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Human review template: {review_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
