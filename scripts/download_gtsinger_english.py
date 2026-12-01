"""Resumable, integrity-checked GTSinger metadata and audio downloader.

The historical filename is retained so existing documentation and commands do
not break.  English remains the default; no multilingual audio is downloaded
unless the caller explicitly selects it without --metadata-only/--estimate-only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from urllib.parse import quote
import wave

import requests
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "training" / "gtsinger"
METADATA_ROOT = DATASET_ROOT / "metadata"
AUDIO_ROOT = DATASET_ROOT / "audio"
ESTIMATE_FILE = PROJECT_ROOT / "data" / "manifests" / "gtsinger" / "multilingual_download_estimate.json"
REPO_ID = "AaronZ345/GTSinger"
LANGUAGES = (
    "Chinese", "English", "French", "German", "Italian",
    "Japanese", "Korean", "Russian", "Spanish",
)


def parse_languages(values: list[str]) -> list[str]:
    tokens = [part.strip() for value in values for part in value.split(",") if part.strip()]
    if any(token.lower() == "all" for token in tokens):
        return list(LANGUAGES)
    lookup = {language.lower(): language for language in LANGUAGES}
    unknown = [token for token in tokens if token.lower() not in lookup]
    if unknown:
        raise ValueError(f"Unknown language(s): {', '.join(unknown)}")
    return list(dict.fromkeys(lookup[token.lower()] for token in tokens))


def should_download_audio(*, metadata_only: bool, estimate_only: bool, dry_run: bool) -> bool:
    """Central safety gate used by the CLI and tests."""
    return not (metadata_only or estimate_only or dry_run)


def remote_url(relative_path: str) -> str:
    return (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/"
        f"{quote(relative_path, safe='/')}?download=true"
    )


def valid_json(path: Path) -> bool:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(value, list) and bool(value)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False


def valid_wav(path: Path) -> bool:
    try:
        if path.stat().st_size <= 44:
            return False
        with wave.open(str(path), "rb") as handle:
            return handle.getnframes() > 0 and handle.getframerate() > 0
    except (OSError, wave.Error):
        return False


def download_file(relative_path: str, destination: Path, validator) -> str:
    if destination.exists() and validator(destination):
        return "skipped"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, 6):
        try:
            existing = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing else {}
            with requests.get(
                remote_url(relative_path), headers=headers, stream=True,
                allow_redirects=True, timeout=(30, 180),
            ) as response:
                response.raise_for_status()
                append = existing > 0 and response.status_code == 206
                with partial.open("ab" if append else "wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            output.write(chunk)
            if not validator(partial):
                raise RuntimeError(f"Integrity validation failed: {relative_path}")
            os.replace(partial, destination)
            return "downloaded"
        except Exception as error:
            last_error = error
            if attempt < 5:
                time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"Download failed after 5 attempts: {last_error}")


def metadata_path(language: str) -> Path:
    return METADATA_ROOT / language / "metadata.json"


def ensure_metadata(language: str, dry_run: bool = False) -> list[dict]:
    destination = metadata_path(language)
    if not valid_json(destination):
        if dry_run:
            response = requests.get(remote_url(f"processed/{language}/metadata.json"), timeout=(30, 180))
            response.raise_for_status()
            return response.json()
        download_file(f"processed/{language}/metadata.json", destination, valid_json)
    return json.loads(destination.read_text(encoding="utf-8"))


def expected_singing_files(language: str) -> list[str]:
    metadata = ensure_metadata(language)
    return sorted({str(item["wav_fn"]).replace("\\", "/") for item in metadata})


def metadata_duration(item: dict) -> float:
    candidates = []
    for field in ("ph_durs", "word_durs", "ep_notedurs"):
        try:
            candidates.append(sum(max(0.0, float(value)) for value in item.get(field, [])))
        except (TypeError, ValueError):
            pass
    return max(candidates, default=0.0)


def calibrated_bytes_per_second() -> tuple[float, int]:
    metadata = ensure_metadata("English")
    total_bytes = 0
    total_seconds = 0.0
    valid_files = 0
    for item in metadata:
        path = AUDIO_ROOT / str(item["wav_fn"]).replace("\\", "/")
        duration = metadata_duration(item)
        if duration > 0 and valid_wav(path):
            total_bytes += path.stat().st_size
            total_seconds += duration
            valid_files += 1
    if total_seconds <= 0:
        # Conservative 44.1-kHz mono, 24-bit PCM fallback.
        return 44100.0 * 3.0, 0
    return total_bytes / total_seconds, valid_files


def build_remote_estimate(languages: list[str], write: bool = True) -> dict:
    bytes_per_second, calibration_files = calibrated_bytes_per_second()
    report_languages: dict[str, dict] = {}
    total_bytes = 0
    total_recordings = 0
    for language in languages:
        metadata = ensure_metadata(language)
        expected = {str(item["wav_fn"]).replace("\\", "/") for item in metadata}
        total_duration = sum(metadata_duration(item) for item in metadata)
        size_bytes = round(total_duration * bytes_per_second)
        local_valid = sum(valid_wav(AUDIO_ROOT / path) for path in expected)
        singers = sorted({str(item.get("singer", "unknown")) for item in metadata})
        report_languages[language] = {
            "singers": singers,
            "singer_count": len(singers),
            "recording_count": len(expected),
            "remote_size_bytes": size_bytes,
            "remote_size_gib": round(size_bytes / 1024**3, 3),
            "metadata_duration_hours": round(total_duration / 3600, 3),
            "local_valid_recordings": local_valid,
            "remaining_recordings": len(expected) - local_valid,
            "estimate_method": "metadata duration multiplied by English local WAV bytes/second",
        }
        total_bytes += size_bytes
        total_recordings += len(expected)
    report = {
        "repository": REPO_ID,
        "available_languages": list(LANGUAGES),
        "selected_languages": languages,
        "languages": report_languages,
        "estimated_total_recordings": total_recordings,
        "estimated_total_size_bytes": total_bytes,
        "estimated_total_size_gib": round(total_bytes / 1024**3, 3),
        "estimate_calibration": {
            "language": "English",
            "valid_local_files": calibration_files,
            "bytes_per_second": round(bytes_per_second, 3),
            "limitation": "Estimated rather than a remote Content-Length sum; encoding/sample-format differences between languages may change actual size.",
        },
        "audio_downloaded_by_this_command": False,
    }
    if write:
        ESTIMATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        ESTIMATE_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Download selected GTSinger metadata/audio; English is the default.")
    parser.add_argument("--languages", nargs="+", default=["English"], help="One/more languages, comma-separated values, or 'all'.")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()
    languages = parse_languages(args.languages)

    for language in languages:
        metadata = ensure_metadata(language, dry_run=args.dry_run)
        print(f"{language}: {len(metadata)} metadata records, {len({item.get('singer') for item in metadata})} singers")

    if args.estimate_only:
        report = build_remote_estimate(languages, write=not args.dry_run)
        print(f"Estimated recordings: {report['estimated_total_recordings']}")
        print(f"Estimated size: {report['estimated_total_size_gib']:.3f} GiB")
        if not args.dry_run:
            print(f"Created: {ESTIMATE_FILE}")
        return
    if not should_download_audio(
        metadata_only=args.metadata_only,
        estimate_only=args.estimate_only,
        dry_run=args.dry_run,
    ):
        print("No audio downloaded (metadata-only/dry-run mode).")
        return

    jobs: list[tuple[str, Path]] = []
    for language in languages:
        expected = expected_singing_files(language)
        selected = expected[args.start_index : args.start_index + args.limit] if args.limit else expected
        jobs.extend((path, AUDIO_ROOT / path) for path in selected)
    failures: list[tuple[str, str]] = []
    results = {"downloaded": 0, "skipped": 0}
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(download_file, path, destination, valid_wav): path for path, destination in jobs}
        with tqdm(total=len(futures), unit="file", desc="GTSinger") as progress:
            for future in as_completed(futures):
                path = futures[future]
                try:
                    results[future.result()] += 1
                except Exception as error:
                    failures.append((path, f"{type(error).__name__}: {error}"))
                progress.update(1)
    print(f"Downloaded: {results['downloaded']}; valid existing skipped: {results['skipped']}; failures: {len(failures)}")
    if failures:
        for path, error in failures[:10]:
            print(f"  {path}: {error}")
        raise RuntimeError("Some downloads failed; rerun the same command to resume.")


if __name__ == "__main__":
    main()
