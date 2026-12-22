"""Exercise the local Python bindings with local Epi or ONNX checkpoints."""

from array import array
import json
import math
import os
from pathlib import Path
import unittest
import time

if os.name == "nt" and "ORT_LIB_PATH" in os.environ:
    ort_dir = os.add_dll_directory(os.environ["ORT_LIB_PATH"])

import epichord


ONNX = any(m["repo"].startswith("onnx-community/") for m in epichord.supported_models())
ROOT = Path(__file__).resolve().parents[2]


class BindingsTest(unittest.TestCase):
    def test_vocoder_helper_limit(self):
        with self.assertRaisesRegex(ValueError, "cpu_vocoder_helpers"):
            epichord.Engine(cpu_vocoder_helpers=3)
        with self.assertRaisesRegex(ValueError, "cpu_vocoder_helpers"):
            epichord.Engine.from_json('{"cpu_vocoder_helpers":3}')

    def open_engine(self):
        if ONNX:
            paths = os.environ.get("EPICHORD_HF_HUB", "")
            return epichord.Engine(search_paths=paths.split(os.pathsep) if paths else [])
        config = json.loads((ROOT / "assets/epi.json").read_text())
        cache = ROOT.parent / "Epi/.runtime/voice/huggingface/hub"
        config["search_paths"] = os.environ.get("EPICHORD_HF_HUB", str(cache)).split(os.pathsep)
        return epichord.Engine.from_json(json.dumps(config))

    def test_live_dictation(self):
        live = self.open_engine().live_transcription(24000, language="en", dictation=True)
        live.push([0.0001] * 240)
        self.assertTrue(live.active)
        live.reset()
        audio = array("f", (ROOT / "tests/fixtures/clip0.f32").read_bytes())
        audio.extend([0.] * 18000)
        for start in range(0, len(audio), 512):
            live.push(audio[start:start+512])
        self.assertEqual(live.pending_finals, 1)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            result = live.poll()
            if result and not result["preview"]:
                self.assertEqual(result["text"], "Please open my notes and find the summary.")
                return
            time.sleep(0.01)
        self.fail("No final dictation result")

    def test_live_conversation(self):
        engine = self.open_engine()
        with self.assertRaises(ValueError):
            engine.live_transcription(24000, threshold_db=-100)
        live = engine.live_transcription(24000, language="en", threshold_db=-52)
        with self.assertRaises(ValueError):
            live.push([0.] * (live.block_samples + 1))
        live.set_playback_text("Here is your calendar for tomorrow.")
        audio = array("f", (ROOT / "tests/fixtures/clip0.f32").read_bytes())
        audio.extend([0.] * 12000)
        finals = []
        for start in range(0, len(audio), 512):
            live.push(audio[start:start+512], playing=True)
            result = live.poll()
            if result and not result["preview"]:
                finals.append(result["text"])
        self.assertFalse(live.active)
        live.flush()
        deadline = time.monotonic() + 30
        while live.pending_finals and time.monotonic() < deadline:
            result = live.poll()
            if result:
                self.assertFalse(result["preview"])
                finals.append(result["text"])
            else:
                time.sleep(0.01)
        self.assertEqual(finals, ["Please open my notes and find the summary."])
        self.assertTrue(live.take_interruption())
        self.assertFalse(live.take_interruption())
        live.set_playback_text(None)
        live.reset()
        self.assertIsNone(live.poll())

    def test_pauses_and_catalog(self):
        catalog = epichord.supported_models()
        self.assertEqual(sum(m["download_default"] for m in catalog), 2)
        kokoro = "onnx-community/Kokoro-82M-v1.0-ONNX" if ONNX else "mlx-community/Kokoro-82M-bf16"
        self.assertTrue(any(m["repo"] == kokoro for m in catalog))
        engine = self.open_engine()
        with self.assertRaises(ValueError):
            engine.live_transcription(16000, endpoint_ms=100, prepare_after_ms=100)
        live = engine.live_transcription(16000, speech_onset_ms=30, prepare_after_ms=0, endpoint_ms=100)
        live.push([0.1]*480)
        self.assertTrue(live.active)
        live.reset()
        with engine.speak_stream('Hello. Goodbye.\n\nReady. <break time="20ms"/> Stop.',
                                 sentence_pause_ms=100, paragraph_pause_ms=300, ssml_breaks=True) as stream:
            phrases = [array("f", pcm) for pcm, rate in stream]
        self.assertEqual(len(phrases), 4)
        for i, ms in enumerate([100, 300, 20]):
            n = ms * 24
            self.assertFalse(any(phrases[i][-n:]))
            self.assertGreater(abs(phrases[i][-n-1]), 0.0008)
            self.assertGreater(abs(phrases[i+1][0]), 0.0008)
        pcm, rate = engine.speak('Ready.<break time="0.25s"/>', ssml_breaks=True)
        self.assertFalse(any(array("f", pcm)[-rate//4:]))

    def test_streaming_speech(self):
        engine = self.open_engine()
        with self.assertRaisesRegex(ValueError, "absent"):
            engine.speak_stream("Hello.", voice="absent")
        with self.assertRaisesRegex(ValueError, "max_buffered_phrases"):
            engine.speak_stream("Hello.", max_buffered_phrases=0)
        with engine.speak_stream(
            "First we open the folder. Then we rename it.", voice="af_heart", max_buffered_phrases=1
        ) as stream:
            del engine
            self.assertIs(iter(stream), stream)
            phrases = list(stream)
            self.assertEqual(len(phrases), 2)
            for pcm, rate in phrases:
                self.assertIsInstance(pcm, bytes)
                self.assertEqual(rate, 24_000)
                self.assertGreater(len(pcm), 0)
                self.assertTrue(all(map(math.isfinite, array("f", pcm))))
        self.assertIsNone(next(stream, None))

    def test_timed_read_retries_without_consuming_audio(self):
        engine = self.open_engine()
        with engine.speak_stream("One. Two.", max_buffered_phrases=1) as stream:
            # Keep the worker paused on the first stream until we release it.
            with engine.speak_stream("Three. Four.", max_buffered_phrases=1) as queued:
                for invalid in (-1, float("inf"), float("nan")):
                    with self.assertRaises(ValueError):
                        queued.read(timeout=invalid)
                for seconds in (0, 0.005):
                    with self.assertRaises(TimeoutError):
                        queued.read(timeout=seconds)
                stream.close()
                first, rate = queued.read(timeout=30)
                self.assertTrue(first)
                self.assertEqual(rate, 24_000)
                self.assertTrue(next(queued)[0])
                self.assertIsNone(queued.read())
                self.assertIsNone(queued.read(timeout=0))

    def test_close_stream_early(self):
        engine = self.open_engine()
        with engine.speak_stream(
            "Ready when you are. " * 12, speed=1.2, as_list=True, max_buffered_phrases=1
        ) as stream:
            samples, rate = next(stream)
            self.assertIsInstance(samples, list)
            self.assertGreater(len(samples), 0)
            self.assertEqual(rate, 24_000)
        stream.close()
        self.assertIsNone(next(stream, None))
        self.assertTrue(engine.speak("Stop.")[0])

    def test_long_phrase(self):
        engine = self.open_engine()
        pcm, rate = engine.speak(
            "Please open my notes and find the summary of the meeting we had last Friday about the schedule for next week.",
            voice="af_heart",
        )
        samples = array("f", pcm)
        self.assertEqual(rate, 24_000)
        self.assertGreater(len(samples), 4 * rate)
        self.assertTrue(all(map(math.isfinite, samples)))
        text = engine.transcribe(pcm, rate, language="en")["text"].lower()
        self.assertIn("open my notes", text)
        self.assertIn("next week", text)

    def test_continuous_transcription(self):
        engine = self.open_engine()
        pcm, rate = engine.speak("Please open my notes and find the summary.")
        session = engine.continuous_transcription(rate, language="en", timestamps=True, window_seconds=6)
        del engine  # The session owns a reference to the worker.
        self.assertEqual(session.window_samples, 6 * rate)
        with self.assertRaises(ValueError):
            session.push([float("nan")])
        self.assertEqual(session.buffered_samples, 0)

        session.push(pcm)
        self.assertIn("open my notes", session.preview()["text"].lower())
        session.push(bytes(3 * rate * 4))
        session.push(pcm)
        first = session.next_segment()
        self.assertIsNotNone(first)
        self.assertIsNone(session.next_segment())
        second = session.finish()
        for result in (first, second):
            self.assertIn("open my notes", result["text"].lower())
        second_start = len(pcm) / (4 * rate) + 3
        self.assertAlmostEqual(second["words"][0]["start"], second_start, delta=0.3)
        self.assertEqual(session.buffered_samples, 0)
        session.push(pcm)
        session.reset()
        self.assertEqual(session.finish()["text"], "")


if __name__ == "__main__":
    unittest.main()
