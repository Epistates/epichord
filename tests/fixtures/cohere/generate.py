"""Record CPU reference outputs of the official Transformers `cohere_asr_v2` for the Rust tests.

Run with the voice venv (torch, transformers with cohere_asr_v2, tokenizers, scipy, mlx_audio for its
resampler and numpy CTC primitives, inlined here, which stand in for torchaudio):

    python tests/fixtures/cohere/generate.py <CohereLabs/cohere-transcribe-2.0-nano snapshot>

Writes `reference.json` next to this script.
"""

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent


def resample_audio_array(audio, orig, rate):
    """mlx_audio.resample.resample_audio_array (resampy kaiser_best-equivalent polyphase FIR)."""
    import math

    from scipy import signal

    gcd = math.gcd(orig, rate)
    up, down = rate // gcd, orig // gcd
    fir = signal.firwin(2 * 64 * max(up, down) + 1, 0.9475937167399596 / max(up, down),
                        window=("kaiser", 14.769656459379492))
    return signal.resample_poly(audio, up, down, window=fir, padtype="edge").astype(np.float32)


# Copied from mlx_audio/stt/models/cohere_asr_v2/ctc_align.py (Apache-2.0).
def ctc_forced_align(
    log_probs: np.ndarray,
    targets: np.ndarray,
    blank: int,
    require_complete: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Align `targets` (no blank) monotonically over the frames of `log_probs`.

    Args:
        log_probs: `(T, V)` log-probabilities per frame, column `blank` the CTC blank.
        targets: `(U,)` label ids to align, blank excluded.
        blank: the blank class id.

    Returns:
        `(frame_labels, frame_scores)`: the class id emitted on each of the `T`
        frames (blank where nothing is emitted) and the log-probability of that
        emission on the optimal path. Mirrors `torchaudio.functional.forced_align`.
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    t_count, vocab = log_probs.shape
    u_count = len(targets)
    if t_count == 0 or u_count == 0:
        return np.full(t_count, blank, dtype=np.int64), np.zeros(t_count)

    states = np.full(2 * u_count + 1, blank, dtype=np.int64)
    states[1::2] = targets
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    # Each transition advances zero, one or two states.
    backpointers = np.empty((t_count, len(states)), dtype=np.uint8)
    previous = np.full(len(states), -np.inf)
    previous[0] = log_probs[0, blank]
    previous[1] = log_probs[0, targets[0]]

    for frame in range(1, t_count):
        stay = previous
        advance = np.concatenate(([-np.inf], previous[:-1]))
        skip_ahead = np.concatenate(([-np.inf, -np.inf], previous[:-2]))
        skip_ahead = np.where(skip, skip_ahead, -np.inf)
        transitions = np.stack((stay, advance, skip_ahead))
        best_transition = np.argmax(transitions, axis=0)
        backpointers[frame] = best_transition
        previous = np.max(transitions, axis=0) + log_probs[frame, states]

    final_states = np.array([len(states) - 1, len(states) - 2])
    if require_complete:
        best_state = int(final_states[np.argmax(previous[final_states])])
        if not np.isfinite(previous[best_state]):
            raise ValueError("Not enough valid frames for complete CTC alignment")
    else:
        best_state = int(np.argmax(previous))
    frame_labels = np.empty(t_count, dtype=np.int64)
    frame_scores = np.empty(t_count, dtype=np.float64)
    state = best_state
    for t in range(t_count - 1, -1, -1):
        frame_labels[t] = states[state]
        frame_scores[t] = log_probs[t, frame_labels[t]]
        if t:
            state -= int(backpointers[t, state])
    return frame_labels, frame_scores


def ctc_merge_tokens(
    frame_labels: np.ndarray, frame_scores: np.ndarray, blank: int
) -> list[tuple[int, int]]:
    """Collapse each maximal run of equal non-blank frames into `(start, end)` (end exclusive).

    Mirrors `torchaudio.functional.merge_tokens`: blank runs disappear, repeated
    labels stay separate runs when a blank separates them (adjacent repeated frames
    extend one span), and the spans feed the word-span builder.
    """
    frame_labels = np.asarray(frame_labels)
    spans: list[tuple[int, int]] = []
    start = None
    for index, label in enumerate(frame_labels):
        if label == blank:
            start = None
            continue
        if start is None or frame_labels[index - 1] != label:
            start = index
        end = index + 1
        if index + 1 == len(frame_labels) or frame_labels[index + 1] != label:
            spans.append((start, end))
    return spans


def numpy_ctc():
    """torchaudio's forced_align/merge_tokens, from mlx_audio's numpy port (inlined: MLX needs Metal)."""
    import types

    ctc_align = types.SimpleNamespace(ctc_forced_align=ctc_forced_align, merge_tokens=ctc_merge_tokens)

    class Span:
        def __init__(self, start, end):
            self.start, self.end = start, end

    def forced_align(log_probs, targets, blank):
        labels, scores = ctc_align.ctc_forced_align(
            log_probs[0].numpy(), targets[0].numpy(), blank, require_complete=True
        )
        return torch.tensor(labels)[None], torch.tensor(scores)[None]

    def merge_tokens(labels, scores, blank):
        return [Span(a, b) for a, b in ctc_align.merge_tokens(labels.numpy(), scores.numpy(), blank)]

    return forced_align, merge_tokens


def main(snapshot):
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as processing

    processing.forced_align, processing.merge_tokens = numpy_ctc()
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(snapshot)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(snapshot, dtype=torch.float32).eval()
    tokenizer = processor.tokenizer
    aligner = processor.alignment_tokenizer

    texts = [
        "Please open my notes and find the summary.",
        "Every weekday at 9:05 AM, remind me to check the calendar.",
        "  Straße  ΣΊΣΥΦΟΣ — «quoted» U.S. 3.14 a.b ٣٫١٤ ﬁne Ⅻ ①\tTab",
        "Ça va? Très bien, merci! Ich heiße Jürgen.",
        "東京は日本の首都です。",
        "你好，世界！今天天气很好。",
        "안녕하세요, 반갑습니다.",
        "Xin chào thế giới, tôi là người Việt.",
        "مرحبا بالعالم",
        "emoji 😀 and tabs\tand\nnewlines",
    ]
    backend, align_backend = tokenizer.backend_tokenizer, aligner.backend_tokenizer
    cases = []
    for text in texts:
        no_space = processing._is_chinese_or_japanese_script(text)
        words = processor._map_to_ctc_labels(text, no_space)
        folded = unicodedata.normalize("NFKC", text).casefold()
        cases.append(
            {
                "text": text,
                "normalized": backend.normalizer.normalize_str(text),
                "align_normalized": align_backend.normalizer.normalize_str(folded),
                "folded": folded,
                "ids": tokenizer.encode(text, add_special_tokens=False),
                "align_ids": aligner.encode(folded, add_special_tokens=False),
                "no_space": no_space,
                "words": [[word, labels] for word, labels in words],
            }
        )
    decode = []
    for ids in ([13764, 8932, 1837, 13785], [300, 301, 302], [4, 5, 21, 8932], list(range(3000, 3040))):
        decode.append({"ids": ids, "text": tokenizer.decode(ids, skip_special_tokens=True)})

    prompts = {}
    for language in (None, "en", "de", "ja"):
        for mode in ("verbatim", "clean"):
            text = processor.apply_transcription_request(np.zeros(16000, np.float32), language, mode, tokenize=False)
            ids = [processor.decoder_start_token_id] + tokenizer.encode(text[0], add_special_tokens=False)
            prompts[f"{language or 'auto'}/{mode}"] = ids

    clips = []
    for file, language, mode in [
        ("clip0.f32", "en", "verbatim"),
        ("clip1.f32", "en", "verbatim"),
        ("clip2.f32", "en", "verbatim"),
        ("clip0.f32", None, "verbatim"),
        ("clip2.f32", "en", "clean"),
    ]:
        pcm = np.fromfile(FIXTURES / file, dtype="<f4")
        audio = resample_audio_array(pcm, 24000, 16000)
        inputs = processor.apply_transcription_request(audio, language, mode)
        with torch.no_grad():
            out = model.generate(**inputs, return_alignment_logits=True, max_new_tokens=256, do_sample=False)
        sequence = out.sequences[0].tolist()
        prompt = inputs["decoder_input_ids"][0].tolist()
        tokens = [t for t in sequence[len(prompt) :] if t not in (model.config.eos_token_id, model.config.pad_token_id)]
        text = processor.decode(out.sequences, skip_special_tokens=True)[0]
        aligned = processor._align_row(text, language, 0, out.alignment_logits, inputs["attention_mask"])
        timed, _, error = aligned
        clips.append(
            {
                "file": file,
                "language": language,
                "mode": mode,
                "prompt": prompt,
                "tokens": tokens,
                "text": text,
                "frames": int(inputs["attention_mask"][0].sum()),
                "words": [[w, round(s, 2), round(e, 2)] for w, s, e in timed],
                "alignment_error": error,
            }
        )
        print(file, language, mode, text, timed[:3], error, flush=True)

    # Small deterministic cases for the alignment primitives.
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(12, 6)).astype(np.float64)
    log_probs = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    targets = [1, 3, 3, 2]
    forced_align, merge_tokens = numpy_ctc()
    labels, _ = forced_align(torch.tensor(log_probs)[None], torch.tensor([targets]), blank=5)
    spans = [(s.start, s.end) for s in merge_tokens(labels[0], torch.zeros(12), blank=5)]
    starts, ends = rng.normal(size=40), rng.normal(size=40)
    anchors = [(2.0, 9.0), (10.0, 15.0), (18.0, 30.0), (31.0, 38.0)]
    placed = processing._place_word_boundaries(np.log(1 / (1 + np.exp(-starts))), np.log(1 / (1 + np.exp(-ends))),
                                               anchors, window=6, penalty=0.05, min_duration=3)
    primitives = {
        "log_probs": log_probs.tolist(),
        "targets": targets,
        "blank": 5,
        "labels": labels[0].tolist(),
        "spans": spans,
        "starts": starts.tolist(),
        "ends": ends.tolist(),
        "anchors": anchors,
        "placed": placed,
    }
    reference = {"cases": cases, "decode": decode, "prompts": prompts, "clips": clips, "primitives": primitives}
    (HERE / "reference.json").write_text(json.dumps(reference, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
