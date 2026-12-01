"""Conservative lyric-extender and slur decisions for production MusicXML.

This module annotates an existing final note sequence.  It never edits note
pitch, timing, duration, ordering, or count.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


CONFIG_PATH = Path(__file__).resolve().parent / "config" / "melisma_notation_v1.json"
EXTEND_MARKERS = {
    "start": "__VOCALIS_EXTEND_START__",
    "continue": "__VOCALIS_EXTEND_CONTINUE__",
    "stop": "__VOCALIS_EXTEND_STOP__",
}


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def normalize_lyric_token(value: str) -> str:
    return "".join(
        character
        for character in value.lower().replace("’", "'").replace("â€™", "'")
        if character.isalnum() or character == "'"
    )


def _line_tokens(value: str) -> list[str]:
    return re.findall(
        r"[^\W_]+(?:['’][^\W_]+)?(?:-[^\W_]+)*(?:[.,!?;:…]+)?",
        value,
        flags=re.UNICODE,
    )


def _display_words(line: dict[str, Any]) -> dict[str, str]:
    tokens = _line_tokens(str(line.get("text", "")))
    result: dict[str, str] = {}
    token_index = 0
    for word in line.get("words", []):
        raw = str(word.get("text", "")).strip()
        normalized = normalize_lyric_token(raw)
        selected = raw
        while token_index < len(tokens):
            candidate = tokens[token_index]
            token_index += 1
            if normalize_lyric_token(candidate) == normalized:
                selected = candidate
                break
        result[str(word.get("word_id", raw))] = selected
    return result


def _likely_syllable_count(word: str) -> int:
    """Return a deliberately conservative English orthographic estimate."""

    normalized = re.sub(r"[^a-z]", "", word.lower())
    if not normalized:
        return 1
    groups = re.findall(r"[aeiouy]+", normalized)
    count = len(groups)
    if normalized.endswith("e") and not normalized.endswith(("le", "ye")) and count > 1:
        count -= 1
    return max(1, count)


def _optional_syllables(document: dict[str, Any] | list[Any] | None) -> list[dict[str, Any]]:
    if document is None:
        return []
    if isinstance(document, list):
        source = document
    else:
        source = document.get("syllables", [])
        if not source:
            for line in document.get("lines", []):
                for syllable in line.get("syllables", []):
                    source.append({**syllable, "line_id": line.get("line_id")})
    output: list[dict[str, Any]] = []
    for item in source:
        start = item.get("start_s", item.get("start_time_s"))
        end = item.get("end_s", item.get("end_time_s"))
        if start is None or end is None:
            continue
        output.append(
            {
                **item,
                "start_s": float(start),
                "end_s": float(end),
                "text": str(item.get("text", item.get("syllable", ""))),
            }
        )
    return output


def build_lyric_units(
    alignment: dict[str, Any],
    syllable_document: dict[str, Any] | list[Any] | None = None,
    *,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build timed lyric units, preferring real syllable timing when present."""

    settings = config or load_config()
    aligned_syllables = _optional_syllables(syllable_document)
    by_word: dict[str, list[dict[str, Any]]] = {}
    for item in aligned_syllables:
        word_id = item.get("word_id")
        if word_id is not None:
            by_word.setdefault(str(word_id), []).append(item)

    units: list[dict[str, Any]] = []
    for line in alignment.get("lines", []):
        display_by_word = _display_words(line)
        words = line.get("words", [])
        for word_index, word in enumerate(words):
            start = word.get("start_s")
            end = word.get("end_s")
            if start is None or end is None:
                continue
            word_id = str(word.get("word_id", f"word_{word_index + 1}"))
            display = display_by_word.get(word_id, str(word.get("text", "")))
            score = word.get("score")
            supplied = sorted(by_word.get(word_id, []), key=lambda item: item["start_s"])
            if supplied:
                count = len(supplied)
                for index, item in enumerate(supplied):
                    text = item["text"] or display
                    if index == count - 1:
                        punctuation = re.search(r"[.,!?;:…]+$", display)
                        if punctuation and not text.endswith(punctuation.group(0)):
                            text += punctuation.group(0)
                    units.append(
                        {
                            "unit_id": str(item.get("syllable_id", f"{word_id}_syllable_{index + 1}")),
                            "phrase_id": str(line.get("line_id", "")),
                            "word_id": word_id,
                            "word": display,
                            "syllable": text,
                            "syllabic": "single" if count == 1 else ("begin" if index == 0 else "end" if index == count - 1 else "middle"),
                            "start_s": item["start_s"],
                            "end_s": item["end_s"],
                            "alignment_score": item.get("alignment_score", item.get("score", score)),
                            "source": "aligned_syllable",
                            "source_reliability": settings["aligned_syllable_reliability"],
                        }
                    )
                continue

            components = display.rstrip(".,!?;:…").split("-")
            if len(components) > 1 and all(components):
                punctuation_match = re.search(r"[.,!?;:…]+$", display)
                lengths = [max(1, len(normalize_lyric_token(item))) for item in components]
                total = sum(lengths)
                cursor = float(start)
                for index, (component, length) in enumerate(zip(components, lengths, strict=True)):
                    unit_end = float(end) if index == len(components) - 1 else cursor + (float(end) - float(start)) * length / total
                    text = component + (punctuation_match.group(0) if index == len(components) - 1 and punctuation_match else "")
                    units.append(
                        {
                            "unit_id": f"{word_id}_explicit_{index + 1}",
                            "phrase_id": str(line.get("line_id", "")),
                            "word_id": word_id,
                            "word": display,
                            "syllable": text,
                            "syllabic": "begin" if index == 0 else "end" if index == len(components) - 1 else "middle",
                            "start_s": cursor,
                            "end_s": unit_end,
                            "alignment_score": score,
                            "source": "explicit_hyphenation",
                            "source_reliability": settings["explicit_syllable_reliability"],
                        }
                    )
                    cursor = unit_end
                continue

            normalized = normalize_lyric_token(display)
            is_short_vocalisation = normalized in set(settings["short_vocalisations"])
            units.append(
                {
                    "unit_id": f"{word_id}_word_proxy",
                    "phrase_id": str(line.get("line_id", "")),
                    "word_id": word_id,
                    "word": display,
                    "syllable": display,
                    "syllabic": "single",
                    "start_s": float(start),
                    "end_s": float(end),
                    "alignment_score": score,
                    "source": "word_level_proxy",
                    "source_reliability": settings["word_proxy_reliability"],
                    "likely_multisyllabic": _likely_syllable_count(normalized) > 1 and not is_short_vocalisation,
                    "short_vocalisation": is_short_vocalisation,
                }
            )
    return units


def _load_onset_evidence(onsets: list[dict[str, Any]] | None) -> tuple[list[dict[str, float]], float]:
    values: list[dict[str, float]] = []
    for item in onsets or []:
        try:
            values.append({"time_s": float(item["time_s"]), "strength": float(item["strength"])})
        except (KeyError, TypeError, ValueError):
            continue
    strengths = sorted(item["strength"] for item in values)
    if not strengths:
        return values, 1.0
    index = min(len(strengths) - 1, int(math.floor(0.9 * len(strengths))))
    return values, max(strengths[index], 1e-9)


def _boundary_onset_prominence(
    boundary_s: float,
    onsets: list[dict[str, float]],
    onset_p90: float,
    tolerance_s: float,
) -> float:
    nearby = [item["strength"] for item in onsets if abs(item["time_s"] - boundary_s) <= tolerance_s]
    return max(nearby, default=0.0) / onset_p90


def _assignment_score(note_item: dict[str, Any], unit: dict[str, Any]) -> float:
    duration = max(1e-9, float(note_item["end_time_s"]) - float(note_item["start_time_s"]))
    shared = overlap(
        float(note_item["start_time_s"]),
        float(note_item["end_time_s"]),
        float(unit["start_s"]),
        float(unit["end_s"]),
    )
    centre = (float(note_item["start_time_s"]) + float(note_item["end_time_s"])) / 2
    centre_bonus = 0.15 if float(unit["start_s"]) <= centre <= float(unit["end_s"]) else 0.0
    return shared / duration + centre_bonus


def detect_melismas(
    notes: list[dict[str, Any]],
    alignment: dict[str, Any],
    *,
    bpm: float,
    config: dict[str, Any] | None = None,
    syllable_document: dict[str, Any] | list[Any] | None = None,
    onsets: list[dict[str, Any]] | None = None,
    transcription_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return lyric attachments, slur groups, and full candidate diagnostics."""

    settings = config or load_config()
    ordered_notes = sorted(notes, key=lambda item: (float(item["start_time_s"]), float(item["end_time_s"])))
    note_indices = {str(item["note_id"]): index for index, item in enumerate(ordered_notes)}
    units = build_lyric_units(alignment, syllable_document, config=settings)
    onset_rows, onset_p90 = _load_onset_evidence(onsets)
    beat_duration_s = 60.0 / max(float(bpm), 1e-9)

    assignments: dict[str, tuple[dict[str, Any], float]] = {}
    for note_item in ordered_notes:
        best: tuple[dict[str, Any], float] | None = None
        for unit in units:
            score = _assignment_score(note_item, unit)
            if score <= 0:
                continue
            if best is None or score > best[1]:
                best = (unit, score)
        if best is not None:
            assignments[str(note_item["note_id"])] = best

    attachments: dict[str, list[dict[str, Any]]] = {}
    slur_groups: list[list[str]] = []
    candidates: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = [
        {
            "phrase_id": line.get("line_id"),
            "word_id": word.get("word_id"),
            "word": word.get("text"),
            "reason": "unaligned_word",
        }
        for line in alignment.get("lines", [])
        for word in line.get("words", [])
        if word.get("start_s") is None or word.get("end_s") is None
    ]
    selective_merges = (
        (transcription_metadata or {}).get("cleanup", {}).get("selective_merges", [])
    )

    for unit in units:
        assigned = [
            (item, assignments[str(item["note_id"])][1])
            for item in ordered_notes
            if str(item["note_id"]) in assignments
            and assignments[str(item["note_id"])][0]["unit_id"] == unit["unit_id"]
        ]
        if not assigned:
            warnings.append({"phrase_id": unit["phrase_id"], "word": unit["word"], "syllable": unit["syllable"], "reason": "no_overlapping_note"})
            continue

        note_items = [item for item, _ in assigned]
        first_note = note_items[0]
        base_attachment = {
            "text": unit["syllable"],
            "syllabic": unit["syllabic"],
            "word_id": unit["word_id"],
            "unit_id": unit["unit_id"],
            "extend_state": None,
        }

        if len(note_items) < int(settings["minimum_notes_per_melisma"]):
            attachments.setdefault(str(first_note["note_id"]), []).append(base_attachment)
            continue

        indices = [note_indices[str(item["note_id"])] for item in note_items]
        consecutive = all(second == first + 1 for first, second in zip(indices, indices[1:]))
        gaps = [
            float(second["start_time_s"]) - float(first["end_time_s"])
            for first, second in zip(note_items, note_items[1:])
        ]
        gap_beats = [value / beat_duration_s for value in gaps]
        durations = [float(item["end_time_s"]) - float(item["start_time_s"]) for item in note_items]
        pitches = [int(item["pitch_midi"]) for item in note_items]
        pitch_changes = [abs(second - first) for first, second in zip(pitches, pitches[1:])]
        overlap_scores = [min(1.0, score) for _, score in assigned]
        boundary_prominences = [
            _boundary_onset_prominence(
                float(second["start_time_s"]),
                onset_rows,
                onset_p90,
                float(settings["onset_boundary_tolerance_s"]),
            )
            for second in note_items[1:]
        ]
        alignment_score = float(unit["alignment_score"]) if unit.get("alignment_score") is not None else 0.55
        short_ratio = sum(value <= float(settings["likely_fragment_max_note_duration_s"]) for value in durations) / len(durations)
        same_pitch_only = not any(change >= float(settings["slur_pitch_change_requirement_semitones"]) for change in pitch_changes)
        likely_fragmentation = bool(
            same_pitch_only
            and short_ratio >= float(settings["likely_fragment_short_note_ratio"])
        )
        merge_history_overlap = sum(
            1
            for item in selective_merges
            if overlap(
                float(note_items[0]["start_time_s"]),
                float(note_items[-1]["end_time_s"]),
                float(item.get("previous_end_s", 0.0)),
                float(item.get("second_end_s", 0.0)),
            ) > 0
        )

        gap_quality = max(0.0, 1.0 - max([max(0.0, item) for item in gaps], default=0.0) / max(float(settings["maximum_inter_note_gap_s"]), 1e-9))
        duration_quality = sum(value >= float(settings["minimum_note_duration_s"]) for value in durations) / len(durations)
        confidence = round(
            max(
                0.0,
                min(
                    1.0,
                    0.30 * alignment_score
                    + 0.25 * (sum(overlap_scores) / len(overlap_scores))
                    + 0.20 * gap_quality
                    + 0.10 * duration_quality
                    + 0.15 * float(unit["source_reliability"]),
                ),
            ),
            4,
        )
        rejection_reasons: list[str] = []
        if not consecutive:
            rejection_reasons.append("non_consecutive_final_notes")
        if max(gaps, default=0.0) > float(settings["maximum_inter_note_gap_s"]) or max(gap_beats, default=0.0) > float(settings["maximum_inter_note_gap_beats"]):
            rejection_reasons.append("meaningful_inter_note_gap")
        if min(overlap_scores, default=0.0) < float(settings["minimum_syllable_note_overlap"]):
            rejection_reasons.append("insufficient_syllable_note_overlap")
        if min(durations, default=0.0) < float(settings["minimum_note_duration_s"]):
            rejection_reasons.append("note_too_short")
        if alignment_score < float(settings["minimum_alignment_score"]):
            rejection_reasons.append("low_alignment_confidence")
        if len(note_items) > int(settings["maximum_automatic_melisma_length"]):
            rejection_reasons.append("automatic_length_limit_exceeded")
        if unit.get("likely_multisyllabic"):
            rejection_reasons.append("syllable_timing_unavailable_for_multisyllabic_word")
        if likely_fragmentation and unit["source"] == "word_level_proxy":
            rejection_reasons.append("likely_same_pitch_transcription_fragmentation")
        if confidence < float(settings["extender_confidence_threshold"]):
            rejection_reasons.append("extender_confidence_below_threshold")

        extender_added = not rejection_reasons
        slur_added = False
        reasons: list[str] = []
        candidate_warnings: list[str] = []
        if extender_added:
            reasons.append("one aligned lyric unit spans consecutive final notes")
            if unit["source"] == "word_level_proxy":
                candidate_warnings.append("word-level timing used as a monosyllabic proxy")
            if likely_fragmentation:
                candidate_warnings.append("possible transcription fragmentation; extender retained from explicit syllable evidence")
            has_pitch_change = any(
                change >= float(settings["slur_pitch_change_requirement_semitones"])
                for change in pitch_changes
            )
            strong_onset = any(value >= float(settings["strong_onset_prominence"]) for value in boundary_prominences)
            interval_safe = max(pitch_changes, default=0) <= float(settings["maximum_slur_interval_semitones"])
            slur_confidence = confidence + (0.08 if has_pitch_change else -0.2) - (0.16 if strong_onset else 0.0)
            slur_added = bool(
                has_pitch_change
                and not same_pitch_only
                and not likely_fragmentation
                and not strong_onset
                and interval_safe
                and slur_confidence >= float(settings["slur_confidence_threshold"])
            )
            if slur_added:
                reasons.append("connected changing-pitch gesture with no strong internal onset")
            elif same_pitch_only:
                reasons.append("extender only: same-pitch notes are not slurred or substituted for ties")
            elif strong_onset:
                reasons.append("extender only: strong internal onset weakens legato evidence")
            elif not interval_safe:
                reasons.append("extender only: pitch interval exceeds conservative slur limit")
            else:
                reasons.append("extender only: slur confidence below threshold")

            first_attachment = {**base_attachment, "extend_state": "start"}
            attachments.setdefault(str(first_note["note_id"]), []).append(first_attachment)
            for index, note_item in enumerate(note_items[1:], start=1):
                state = "stop" if index == len(note_items) - 1 else "continue"
                attachments.setdefault(str(note_item["note_id"]), []).append(
                    {
                        "text": "",
                        "syllabic": None,
                        "word_id": unit["word_id"],
                        "unit_id": unit["unit_id"],
                        "extend_state": state,
                    }
                )
            if slur_added:
                slur_groups.append([str(item["note_id"]) for item in note_items])
        else:
            attachments.setdefault(str(first_note["note_id"]), []).append(base_attachment)

        candidates.append(
            {
                "candidate_id": f"melisma_{len(candidates) + 1:04d}",
                "phrase_id": unit["phrase_id"],
                "word_id": unit["word_id"],
                "lyric_word": unit["word"],
                "syllable": unit["syllable"],
                "syllabic": unit["syllabic"],
                "alignment_source": unit["source"],
                "note_ids": [str(item["note_id"]) for item in note_items],
                "midi_pitches": pitches,
                "start_time_s": float(note_items[0]["start_time_s"]),
                "end_time_s": float(note_items[-1]["end_time_s"]),
                "inter_note_gaps_s": [round(item, 6) for item in gaps],
                "inter_note_gaps_beats": [round(item, 6) for item in gap_beats],
                "note_durations_s": [round(item, 6) for item in durations],
                "syllable_note_overlap_scores": [round(item, 4) for item in overlap_scores],
                "internal_onset_prominence": [round(item, 4) for item in boundary_prominences],
                "same_pitch_only": same_pitch_only,
                "likely_fragmentation": likely_fragmentation,
                "merge_history_entries_in_span": merge_history_overlap,
                "harmonic_filter_applied_upstream": bool((transcription_metadata or {}).get("counts", {}).get("after_harmonic_removal") is not None),
                "extender_added": extender_added,
                "slur_added": slur_added,
                "confidence": confidence,
                "reasons": reasons,
                "rejection_reason": rejection_reasons or None,
                "warnings": candidate_warnings,
            }
        )

    summary = {
        "candidate_count": len(candidates),
        "extender_count": sum(bool(item["extender_added"]) for item in candidates),
        "slur_count": sum(bool(item["slur_added"]) for item in candidates),
        "extender_only_count": sum(bool(item["extender_added"] and not item["slur_added"]) for item in candidates),
        "rejected_count": sum(not bool(item["extender_added"]) for item in candidates),
        "timing_or_alignment_rejection_count": sum(
            bool(set(item["rejection_reason"] or []) & {"meaningful_inter_note_gap", "insufficient_syllable_note_overlap", "low_alignment_confidence", "syllable_timing_unavailable_for_multisyllabic_word"})
            for item in candidates
        ),
        "fragmentation_protection_count": sum("likely_same_pitch_transcription_fragmentation" in (item["rejection_reason"] or []) for item in candidates),
    }
    return {
        "attachments": attachments,
        "slur_groups": slur_groups,
        "candidates": candidates,
        "warnings": warnings,
        "summary": summary,
        "lyric_unit_count": len(units),
    }


def artifact_document(
    *,
    project_id: str,
    created_at_utc: str,
    plan: dict[str, Any],
    config: dict[str, Any],
    source_paths: dict[str, str | None],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "configuration_id": config["configuration_id"],
        "created_at_utc": created_at_utc,
        "project_id": project_id,
        "purpose": "notation-only melisma, lyric-extender, and conservative slur evidence",
        "note_events_modified": False,
        "sources": source_paths,
        "thresholds": config,
        "summary": plan["summary"],
        "lyric_unit_count": plan["lyric_unit_count"],
        "warnings": plan["warnings"],
        "candidates": plan["candidates"],
    }
