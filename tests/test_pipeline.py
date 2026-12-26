"""Unit & integration tests for the Whisper + HyperFrames BloxTown pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pipeline.analyze import build_edit_plan, classify_word
from pipeline.compose_hyperframes import generate_hyperframes_project
from pipeline.transcribe import _fmt_srt_time, _fmt_vtt_time, group_caption_chunks, segment_into_sentences, write_srt, write_vtt


SAMPLE_TRANSCRIPT = {
    "backend": "local",
    "model": "base.en",
    "language": "en",
    "text": "Bro, I thought BloxTown was normal. I was wrong! No money, no house, no friends. Then I saw drama and a free house until I saw what was inside. Nah bro, never again. Part 2?",
    "media": {"duration": 18.0, "width": 1080, "height": 1920, "fps": 30.0},
    "segments": [],
    "words": [
        {"word": "Bro,", "start": 0.1, "end": 0.4},
        {"word": "I", "start": 0.45, "end": 0.6},
        {"word": "thought", "start": 0.62, "end": 0.9},
        {"word": "BloxTown", "start": 0.92, "end": 1.35},
        {"word": "was", "start": 1.36, "end": 1.55},
        {"word": "wrong!", "start": 1.58, "end": 2.0},
        {"word": "No", "start": 2.4, "end": 2.6},
        {"word": "money,", "start": 2.62, "end": 3.0},
        {"word": "no", "start": 3.1, "end": 3.3},
        {"word": "house,", "start": 3.32, "end": 3.7},
        {"word": "no", "start": 3.8, "end": 4.0},
        {"word": "friends.", "start": 4.02, "end": 4.5},
        {"word": "Then", "start": 5.0, "end": 5.3},
        {"word": "drama", "start": 5.35, "end": 5.8},
        {"word": "free", "start": 6.2, "end": 6.5},
        {"word": "house!", "start": 6.52, "end": 7.0},
        {"word": "Until", "start": 7.6, "end": 8.0},
        {"word": "inside.", "start": 8.05, "end": 8.6},
        {"word": "Nah", "start": 9.2, "end": 9.6},
        {"word": "never", "start": 9.65, "end": 10.0},
        {"word": "again!", "start": 10.05, "end": 10.5},
        {"word": "Part", "start": 15.2, "end": 15.5},
        {"word": "2?", "start": 15.55, "end": 16.0},
    ],
}


class TestPipeline(unittest.TestCase):
    def test_timestamp_formats(self) -> None:
        self.assertEqual(_fmt_srt_time(65.432), "00:01:05,432")
        self.assertEqual(_fmt_vtt_time(65.432), "00:01:05.432")

    def test_sentence_and_chunk_grouping(self) -> None:
        sents = segment_into_sentences(SAMPLE_TRANSCRIPT)
        self.assertGreaterEqual(len(sents), 4)
        chunks = group_caption_chunks(SAMPLE_TRANSCRIPT["words"])
        self.assertTrue(all(len(c["words"]) <= 3 for c in chunks))

    def test_word_classification(self) -> None:
        self.assertEqual(classify_word("wrong!"), "red")
        self.assertEqual(classify_word("BloxTown"), "yellow")
        self.assertEqual(classify_word("and"), "normal")

    def test_auto_edit_plan(self) -> None:
        t = dict(SAMPLE_TRANSCRIPT)
        t["sentences"] = segment_into_sentences(t)
        t["caption_chunks"] = group_caption_chunks(t["words"])
        plan = build_edit_plan(t)
        self.assertGreaterEqual(len(plan["badges"]), 4)
        self.assertGreaterEqual(len(plan["sfx_cues"]), 5)
        self.assertTrue(plan["endscreen"]["enabled"])

    def test_srt_vtt_export(self) -> None:
        sents = segment_into_sentences(SAMPLE_TRANSCRIPT)
        with tempfile.TemporaryDirectory() as td:
            srt = write_srt(sents, Path(td) / "sub.srt")
            vtt = write_vtt(sents, Path(td) / "sub.vtt")
            self.assertIn("-->", srt.read_text())
            self.assertTrue(vtt.read_text().startswith("WEBVTT"))

    def test_hyperframes_html_generation(self) -> None:
        t = dict(SAMPLE_TRANSCRIPT)
        t["sentences"] = segment_into_sentences(t)
        t["caption_chunks"] = group_caption_chunks(t["words"])
        plan = build_edit_plan(t)
        with tempfile.TemporaryDirectory() as td:
            dummy_vid = Path(td) / "in.mp4"
            dummy_aud = Path(td) / "in.wav"
            dummy_vid.write_bytes(b"fake")
            dummy_aud.write_bytes(b"fake")
            out_dir = Path(td) / "proj"
            generate_hyperframes_project(dummy_vid, dummy_aud, plan, out_dir)
            html_text = (out_dir / "index.html").read_text()
            self.assertIn('data-composition-id="main"', html_text)
            self.assertIn('window.__timelines["main"]', html_text)
            self.assertIn('data-width="1080"', html_text)
            self.assertIn('data-height="1920"', html_text)
            self.assertTrue((out_dir / "assets" / "gsap.min.js").exists())


if __name__ == "__main__":
    unittest.main()
