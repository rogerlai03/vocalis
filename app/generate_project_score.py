"""Generate a project MusicXML score with lyrics and phrase techniques."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from music21 import (
    beam,
    clef,
    expressions,
    key,
    metadata as music_metadata,
    meter,
    note,
    spanner,
    stream,
    tempo,
)

from app.ingest_project_audio import (
    load_project,
    relative_to_project_root,
    resolve_project_path,
    save_project,
    set_stage_completed,
    set_stage_failed,
    set_stage_running,
    utc_now,
)
from app.project_workflow import sha256_text
from app.melisma_notation import (
    EXTEND_MARKERS,
    artifact_document,
    detect_melismas,
    load_config as load_melisma_config,
)


def overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def load_notes(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [
        {
            "note_id": row["note_id"],
            "start_time_s": float(row["start_time_s"]),
            "end_time_s": float(row["end_time_s"]),
            "pitch_midi": int(float(row["pitch_midi"])),
            "start_beat": float(row["start_beat"]),
            "duration_beats": max(0.25, float(row["duration_beats"])),
        }
        for row in rows
    ]


def readable_key(tonic: str, mode: str) -> key.Key:
    major_names = {"C#": "D-", "D#": "E-", "G#": "A-", "A#": "B-"}
    minor_names = {"D#": "E-", "A#": "B-"}
    tonic = (major_names if mode == "major" else minor_names).get(tonic, tonic)
    return key.Key(tonic, mode)


def add_note_lyric(
    musical_note: note.Note,
    attachments: list[dict[str, Any]],
) -> int:
    placed = 0
    for item in attachments:
        lyric_text = str(item.get("text", ""))
        state = item.get("extend_state")
        if state == "start":
            lyric_text = f"{lyric_text}{EXTEND_MARKERS['start']}"
        elif state in {"continue", "stop"}:
            lyric_text = EXTEND_MARKERS[state]
        if not lyric_text:
            continue
        musical_note.lyrics.append(
            note.Lyric(
                text=lyric_text,
                syllabic=item.get("syllabic") or "single",
            )
        )
        if str(item.get("text", "")).strip():
            placed += 1
    return placed


def replace_melisma_tokens(musicxml_path: Path) -> None:
    """Convert internal markers to MusicXML extender state elements."""

    import re

    document = musicxml_path.read_text(encoding="utf-8")
    document = document.replace(
        f"{EXTEND_MARKERS['start']}</text>",
        '</text>\n          <extend type="start" />',
    )
    for state in ("continue", "stop"):
        marker = re.escape(EXTEND_MARKERS[state])
        pattern = re.compile(
            r"(<lyric\b[^>]*>)\s*"
            r"(?:<syllabic>[^<]*</syllabic>\s*)?"
            rf"<text>{marker}</text>\s*</lyric>"
        )
        document = pattern.sub(
            rf'\1\n          <extend type="{state}" />\n        </lyric>',
            document,
        )
    if any(marker in document for marker in EXTEND_MARKERS.values()):
        raise RuntimeError("MusicXML melisma marker replacement was incomplete.")
    musicxml_path.write_text(document, encoding="utf-8")


def technique_annotations(
    notes: list[dict[str, Any]],
    technique_path: Path | None,
) -> dict[str, list[dict[str, Any]]]:
    if technique_path is None or not technique_path.exists():
        return {}

    analysis = json.loads(technique_path.read_text(encoding="utf-8"))
    annotations: dict[str, list[dict[str, Any]]] = {}
    for phrase in analysis.get("phrase_mappings", []):
        display_technique = phrase.get("display_technique")
        if not display_technique:
            continue
        start = float(phrase["start_time_s"])
        end = float(phrase["end_time_s"])
        overlapping_notes = [
            item
            for item in notes
            if overlap(start, end, item["start_time_s"], item["end_time_s"]) > 0
        ]
        if not overlapping_notes:
            continue
        first_note = min(overlapping_notes, key=lambda item: item["start_time_s"])
        annotations.setdefault(first_note["note_id"], []).append(display_technique)
    return annotations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate MusicXML/MIDI with lyrics and phrase techniques."
    )
    parser.add_argument("project_id")
    arguments = parser.parse_args()

    project_directory, metadata_file, metadata = load_project(arguments.project_id)
    stage_name = "score_generation"
    set_stage_running(metadata, stage_name)
    save_project(metadata_file, metadata)

    try:
        notes_value = metadata["outputs"].get("quantized_notes") or metadata[
            "outputs"
        ].get("detected_notes")
        tempo_value = metadata["outputs"].get("tempo_analysis")
        key_value = metadata["outputs"].get("key_analysis")
        if not notes_value or not tempo_value or not key_value:
            raise RuntimeError("Note transcription and music analysis must complete first.")

        notes = load_notes(resolve_project_path(notes_value))
        tempo_data = json.loads(
            resolve_project_path(tempo_value).read_text(encoding="utf-8")
        )
        key_data = json.loads(resolve_project_path(key_value).read_text(encoding="utf-8"))
        bpm = float(tempo_data["estimated_bpm"])
        detected_key = readable_key(str(key_data["tonic"]), str(key_data["mode"]))

        word_alignment_value = metadata["outputs"].get("word_alignment")
        if not word_alignment_value:
            raise RuntimeError("Confirmed lyric alignment must complete first.")
        word_alignment_path = resolve_project_path(word_alignment_value)
        if not word_alignment_path.exists():
            raise RuntimeError(f"Word alignment was not found: {word_alignment_path}")
        word_alignment = json.loads(word_alignment_path.read_text(encoding="utf-8"))

        syllable_value = metadata["outputs"].get("syllable_alignment")
        syllable_path = resolve_project_path(syllable_value) if syllable_value else None
        syllable_document = (
            json.loads(syllable_path.read_text(encoding="utf-8"))
            if syllable_path is not None and syllable_path.exists()
            else None
        )
        onset_value = metadata["outputs"].get("vocal_onsets")
        onset_path = resolve_project_path(onset_value) if onset_value else None
        onset_rows: list[dict[str, Any]] = []
        if onset_path is not None and onset_path.exists():
            with onset_path.open("r", encoding="utf-8") as handle:
                onset_rows = list(csv.DictReader(handle))
        transcription_value = metadata["outputs"].get("note_transcription")
        transcription_path = (
            resolve_project_path(transcription_value)
            if transcription_value
            else None
        )
        transcription_metadata = (
            json.loads(transcription_path.read_text(encoding="utf-8"))
            if transcription_path is not None and transcription_path.exists()
            else None
        )
        melisma_config = load_melisma_config()
        melisma_plan = detect_melismas(
            notes,
            word_alignment,
            bpm=bpm,
            config=melisma_config,
            syllable_document=syllable_document,
            onsets=onset_rows,
            transcription_metadata=transcription_metadata,
        )
        lyrics = melisma_plan["attachments"]
        lyric_warnings = melisma_plan["warnings"]
        aligned_lyric_count = melisma_plan["lyric_unit_count"]
        technique_value = metadata["outputs"].get("technique_analysis")
        techniques = technique_annotations(
            notes,
            resolve_project_path(technique_value) if technique_value else None,
        )

        score = stream.Score()
        score.metadata = music_metadata.Metadata()
        score.metadata.title = f"{metadata['title']} — Lead Vocal"
        score.metadata.composer = "Automatic transcription by Vocalis"
        vocal_part = stream.Part(id="Lead Vocal")
        vocal_part.partName = "Lead Vocal"
        vocal_part.insert(0, clef.TrebleClef())
        vocal_part.insert(0, meter.TimeSignature("4/4"))
        vocal_part.insert(
            0,
            tempo.MetronomeMark(number=int(round(bpm)), numberSounding=bpm),
        )
        vocal_part.insert(0, detected_key)

        lyric_count = 0
        annotation_count = 0
        note_objects: dict[str, note.Note] = {}
        for detected_note in notes:
            musical_note = note.Note(detected_note["pitch_midi"])
            musical_note.duration.quarterLength = detected_note["duration_beats"]
            lyric_count += add_note_lyric(
                musical_note,
                lyrics.get(detected_note["note_id"], []),
            )
            vocal_part.insert(detected_note["start_beat"], musical_note)
            note_objects[str(detected_note["note_id"])] = musical_note

            note_labels = techniques.get(detected_note["note_id"], [])
            if note_labels:
                text = ", ".join(item["name"] for item in note_labels)
                expression = expressions.TextExpression(text)
                expression.placement = "above"
                expression.style.fontSize = 9
                expression.style.fontStyle = "italic"
                vocal_part.insert(detected_note["start_beat"], expression)
                annotation_count += 1

        for group in melisma_plan["slur_groups"]:
            members = [note_objects[note_id] for note_id in group if note_id in note_objects]
            if len(members) >= 2:
                vocal_part.insert(0, spanner.Slur(members))

        score.insert(0, vocal_part)
        notated_score = score.makeNotation(inPlace=False, bestClef=False)
        # music21 can generate inconsistent partial beams around heavily
        # syncopated automatic quantisation. Unbeamed flagged notes are more
        # portable across MusicXML renderers and preserve the same durations.
        for exported_note in notated_score.recurse().notes:
            exported_note.beams = beam.Beams()
        output_directory = project_directory / "output" / "scores"
        output_directory.mkdir(parents=True, exist_ok=True)
        musicxml_path = output_directory / "lead_vocal_annotated.musicxml"
        midi_path = output_directory / "lead_vocal_annotated.mid"
        score_metadata_path = output_directory / "score_metadata.json"
        warning_path = output_directory / "lyric_attachment_warnings.json"
        notation_directory = project_directory / "working" / "analysis" / "notation"
        notation_directory.mkdir(parents=True, exist_ok=True)
        melisma_path = notation_directory / "melisma_notation_v1.json"
        notated_score.write("musicxml", fp=str(musicxml_path))
        replace_melisma_tokens(musicxml_path)
        notated_score.write("midi", fp=str(midi_path))

        # Validate the exported file immediately. This catches empty or
        # malformed MusicXML before the UI presents it as downloadable.
        from music21 import converter

        validation_score = converter.parse(str(musicxml_path))
        exported_note_count = len(validation_score.recurse().notes)
        if exported_note_count == 0:
            raise RuntimeError("MusicXML validation failed: no pitched notes were exported.")

        created_at = utc_now()
        melisma_document = artifact_document(
            project_id=metadata["project_id"],
            created_at_utc=created_at,
            plan=melisma_plan,
            config=melisma_config,
            source_paths={
                "final_score_notes": str(notes_value),
                "word_alignment": str(word_alignment_value),
                "syllable_alignment": str(syllable_value) if syllable_value else None,
                "vocal_onsets": str(onset_value) if onset_value else None,
                "note_transcription_metadata": (
                    str(transcription_value) if transcription_value else None
                ),
            },
        )
        melisma_path.write_text(
            json.dumps(melisma_document, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        corrected_lyrics_value = metadata["outputs"].get(
            "corrected_lyrics"
        )
        corrected_lyrics_text = ""
        if corrected_lyrics_value:
            corrected_path = resolve_project_path(
                corrected_lyrics_value
            )
            if corrected_path.exists():
                corrected_lyrics_text = corrected_path.read_text(
                    encoding="utf-8"
                )
        warning_document = {
            "schema_version": 1,
            "created_at_utc": created_at,
            "project_id": metadata["project_id"],
            "authoritative_lyrics_source": "corrected_lyrics",
            "warning_count": len(lyric_warnings),
            "warnings": lyric_warnings,
        }
        warning_path.write_text(
            json.dumps(
                warning_document,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        score_metadata = {
            "schema_version": 4,
            "created_at_utc": created_at,
            "project_id": metadata["project_id"],
            "notes_written": len(notes),
            "exported_musicxml_note_elements": exported_note_count,
            "lyrics_placed": lyric_count,
            "aligned_words_considered": aligned_lyric_count,
            "lyric_attachment_warning_count": len(lyric_warnings),
            "lyric_attachment_warnings": relative_to_project_root(
                warning_path
            ),
            "authoritative_lyrics_source": "corrected_lyrics",
            "confirmed_lyrics_sha256": (
                sha256_text(corrected_lyrics_text)
                if corrected_lyrics_text.strip()
                else None
            ),
            "automatic_technique_annotations": annotation_count,
            "melisma_notation": {
                **melisma_plan["summary"],
                "configuration_id": melisma_config["configuration_id"],
                "artifact": relative_to_project_root(melisma_path),
                "note_events_modified": False,
            },
            "technique_policy": (
                "one smoothed phrase-level display label; confidence hidden; "
                "word mappings inherit the phrase result"
            ),
            "time_signature": "4/4 (current MVP assumption)",
            "tempo_bpm": bpm,
            "key": f"{detected_key.tonic.name} {detected_key.mode}",
        }
        score_metadata_path.write_text(
            json.dumps(score_metadata, indent=2), encoding="utf-8"
        )

        metadata["outputs"]["musicxml"] = relative_to_project_root(musicxml_path)
        metadata["outputs"]["midi"] = relative_to_project_root(midi_path)
        metadata["outputs"]["score_metadata"] = relative_to_project_root(
            score_metadata_path
        )
        metadata["outputs"]["score_lyric_warnings"] = (
            relative_to_project_root(warning_path)
        )
        metadata["outputs"]["melisma_notation"] = relative_to_project_root(
            melisma_path
        )
        set_stage_completed(metadata, stage_name)
        save_project(metadata_file, metadata)

        print(f"Notes written: {len(notes)}")
        print(f"Lyrics placed: {lyric_count}")
        print(f"Technique annotations: {annotation_count}")
        print(
            "Melisma notation: "
            f"{melisma_plan['summary']['extender_count']} extenders, "
            f"{melisma_plan['summary']['slur_count']} slurs, "
            f"{melisma_plan['summary']['rejected_count']} rejected candidates"
        )
        print(f"MusicXML: {musicxml_path}")
        print(f"MIDI: {midi_path}")

    except Exception as error:
        set_stage_failed(metadata, stage_name, f"{type(error).__name__}: {error}")
        save_project(metadata_file, metadata)
        raise


if __name__ == "__main__":
    main()
