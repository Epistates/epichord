//! Word timestamps, as `CohereAsrV2Processor.align_word_timestamps` computes them: force-align
//! each word's CTC labels on the word timestamp head's frames (80 ms), then refine every start and
//! end on the spectrogram frames (10 ms) with the word boundary head and a dynamic program.

use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use super::tokenizer::{Tokenizer, WORD_START};
use crate::types::Word;

/// Languages written without spaces, timed token by token.
const NO_SPACE: [&str; 2] = ["ja", "zh"];
const UNREACHABLE: f64 = -1e18;

/// What the aligner needs besides the logits.
pub(crate) struct Aligner {
    /// The CTC label tokenizer (`alignment_tokenizer/tokenizer.json`).
    pub labels: Tokenizer,
    /// The CTC blank: the label tokenizer's word-start piece, after the classes.
    pub blank: i32,
    /// Spectrogram frames per head frame.
    pub subsampling: usize,
    /// Seconds per spectrogram frame.
    pub hop: f64,
    pub window: f64,
    pub penalty: f64,
    pub min_duration: usize,
}

/// Whether most letters are Chinese characters or kana.
pub(crate) fn chinese_or_japanese(text: &str) -> bool {
    static LETTER: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let letter = LETTER.get_or_init(|| Regex::new(r"^\p{L}$").expect("letter class"));
    let cj = |c: char| {
        matches!(c as u32,
            0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F | 0x3040..=0x30FF | 0x31F0..=0x31FF
            | 0xFF66..=0xFF9F)
    };
    let letters: Vec<char> = text.chars().filter(|c| letter.is_match(c.encode_utf8(&mut [0; 4]))).collect();
    2 * letters.iter().filter(|&&c| cj(c)).count() > letters.len()
}

/// Python's `str.casefold` for the characters where it differs from per-character lowercase.
fn casefold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            'ſ' => out.push('s'),
            'ϐ' => out.push('β'),
            'ϑ' => out.push('θ'),
            'ϕ' => out.push('φ'),
            'ϖ' => out.push('π'),
            'ϰ' => out.push('κ'),
            'ϱ' => out.push('ρ'),
            'ϵ' => out.push('ε'),
            'ẛ' => out.push('ṡ'),
            'ŉ' => out.push_str("ʼn"),
            'ﬅ' | 'ﬆ' => out.push_str("st"),
            c => out.extend(c.to_lowercase()),
        }
    }
    out
}

/// Whether to time `text` token by token.
pub(crate) fn no_space(text: &str, language: Option<&str>) -> bool {
    match language {
        Some(language) => NO_SPACE.contains(&language),
        None => chinese_or_japanese(text),
    }
}

/// The words of `text` to time.
pub(crate) fn split_words(tokenizer: &Tokenizer, text: &str, no_space: bool) -> Vec<String> {
    let pieces = if no_space {
        tokenizer.tokenize(text)
    } else {
        // A `Metaspace` split: every word-start marker begins a new word.
        let mut pieces = vec![String::new()];
        for c in tokenizer.normalize(text).replace(' ', "▁").chars() {
            if c == WORD_START && pieces.last().is_some_and(|p| !p.is_empty()) {
                pieces.push(String::new());
            }
            pieces.last_mut().expect("one piece").push(c);
        }
        pieces.retain(|p| !p.is_empty());
        pieces
    };
    pieces.iter().map(|piece| Tokenizer::piece_text(piece)).collect()
}

/// `torchaudio.functional.forced_align`: the label of every frame on the best monotonic CTC path
/// through all `targets`, or `None` if they do not fit.
pub(crate) fn forced_align(log_probs: &[Vec<f64>], targets: &[i32], blank: i32) -> Option<Vec<i32>> {
    let frames = log_probs.len();
    if frames == 0 || targets.is_empty() {
        return Some(vec![blank; frames]);
    }
    let mut states = vec![blank; 2 * targets.len() + 1];
    for (i, &t) in targets.iter().enumerate() {
        states[2 * i + 1] = t;
    }
    let skip: Vec<bool> =
        (0..states.len()).map(|s| s >= 2 && states[s] != blank && states[s] != states[s - 2]).collect();
    let emit = |t: usize, s: usize| log_probs[t][states[s] as usize];
    let mut previous = vec![f64::NEG_INFINITY; states.len()];
    previous[0] = emit(0, 0);
    previous[1] = emit(0, 1);
    let mut back = vec![vec![0u8; states.len()]; frames];
    for (t, back) in back.iter_mut().enumerate().skip(1) {
        let mut current = vec![f64::NEG_INFINITY; states.len()];
        for s in 0..states.len() {
            let mut options = [previous[s], f64::NEG_INFINITY, f64::NEG_INFINITY];
            if s >= 1 {
                options[1] = previous[s - 1];
            }
            if skip[s] {
                options[2] = previous[s - 2];
            }
            let (step, best) = options.iter().enumerate().fold((0, f64::NEG_INFINITY), |acc, (i, &v)| {
                if v > acc.1 || (i == 0 && v == acc.1) { (i, v) } else { acc }
            });
            back[s] = step as u8;
            current[s] = best + emit(t, s);
        }
        previous = current;
    }
    let last = states.len() - 1;
    let mut state = if previous[last - 1] > previous[last] { last - 1 } else { last };
    if !previous[state].is_finite() {
        return None;
    }
    let mut labels = vec![blank; frames];
    for t in (0..frames).rev() {
        labels[t] = states[state];
        state -= back[t][state] as usize;
    }
    Some(labels)
}

/// `torchaudio.functional.merge_tokens`: `(start, end)` frames of each run of a non-blank label.
pub(crate) fn merge_tokens(labels: &[i32], blank: i32) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0;
    for (i, &label) in labels.iter().enumerate() {
        if label == blank {
            continue;
        }
        if i == 0 || labels[i - 1] != label {
            start = i;
        }
        if labels.get(i + 1) != Some(&label) {
            spans.push((start, i + 1));
        }
    }
    spans
}

/// Place each word's start and end within `window` frames of its anchors, in order, every word at
/// least `min_duration` frames long, maximizing the boundary scores minus `penalty` per frame away
/// from the anchors. `None` if no placement satisfies the constraints.
pub(crate) fn place_word_boundaries(
    starts: &[f64],
    ends: &[f64],
    anchors: &[(f64, f64)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let n = starts.len() as i64;
    let (mut previous_start, mut previous_values) = (0i64, Vec::<f64>::new());
    let (mut previous_best, mut previous_index) = (Vec::<f64>::new(), Vec::<usize>::new());
    let mut back: Vec<(i64, Vec<usize>)> = Vec::new();
    for boundary in 0..2 * anchors.len() {
        let anchor = if boundary % 2 == 0 { anchors[boundary / 2].0 } else { anchors[boundary / 2].1 };
        let low = (anchor - window).floor().max(0.0) as i64;
        let high = ((anchor + window).ceil() as i64).min(n - 1);
        if low > high {
            return None;
        }
        let source = if boundary % 2 == 0 { starts } else { ends };
        let scores = (low..=high).map(|p| source[p as usize] - penalty * (p as f64 - anchor).abs());
        let mut values = Vec::with_capacity((high - low + 1) as usize);
        let mut pointers = Vec::with_capacity(values.capacity());
        if boundary == 0 {
            values.extend(scores);
        } else {
            let gap = if boundary % 2 == 1 { min_duration as i64 } else { 0 };
            for (p, score) in (low..=high).zip(scores) {
                let latest = (p - gap).min(previous_start + previous_values.len() as i64 - 1) - previous_start;
                let best = if latest >= 0 { previous_best[latest as usize] } else { UNREACHABLE };
                values.push(if best > UNREACHABLE / 2.0 { score + best } else { UNREACHABLE });
                pointers.push(if latest >= 0 { previous_index[latest as usize] } else { 0 });
            }
        }
        back.push((previous_start, pointers));
        if values.iter().copied().fold(f64::NEG_INFINITY, f64::max) < UNREACHABLE / 2.0 {
            return None;
        }
        previous_best.clear();
        previous_index.clear();
        let (mut best, mut index) = (f64::NEG_INFINITY, 0);
        for (i, &v) in values.iter().enumerate() {
            best = best.max(v);
            if v >= best {
                index = index.max(i);
            }
            previous_best.push(best);
            previous_index.push(index);
        }
        previous_start = low;
        previous_values = values;
    }
    let argmax = previous_values.iter().enumerate().fold(0, |b, (i, &v)| if v > previous_values[b] { i } else { b });
    let mut position = previous_start + argmax as i64;
    let mut path = vec![position];
    let mut window_start = previous_start;
    for boundary in (1..2 * anchors.len()).rev() {
        let (start, pointers) = &back[boundary];
        position = start + pointers[(position - window_start) as usize] as i64;
        window_start = *start;
        path.push(position);
    }
    path.reverse();
    Some(path.chunks(2).map(|pair| (pair[0] as usize, pair[1] as usize)).collect())
}

fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let total: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
    row.iter().map(|&v| v as f64 - max - total.ln()).collect()
}

fn log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 { -(-x).exp().ln_1p() } else { x - x.exp().ln_1p() }
}

impl Aligner {
    /// Each word of `text` with its CTC labels (none for punctuation only).
    pub(crate) fn targets(&self, tokenizer: &Tokenizer, text: &str, language: Option<&str>) -> Vec<(String, Vec<i32>)> {
        split_words(tokenizer, text, no_space(text, language))
            .into_iter()
            .map(|word| {
                let folded = casefold(&word.nfkc().collect::<String>());
                let labels = self.labels.encode(&folded).into_iter().filter(|&l| l != self.blank).collect();
                (word, labels)
            })
            .collect()
    }

    /// Time the words of `text` from the CTC logits `[frames, vocabulary]` and the boundary
    /// logits `[length, 2]` of `length` spectrogram frames. Returns the timed words and, when the
    /// refinement or the alignment failed, why.
    pub(crate) fn align(
        &self,
        tokenizer: &Tokenizer,
        text: &str,
        language: Option<&str>,
        ctc: &[f32],
        boundary: Option<&[f32]>,
        length: usize,
    ) -> (Vec<Word>, Option<String>) {
        let words = self.targets(tokenizer, text, language);
        let labels: Vec<i32> = words.iter().flat_map(|(_, l)| l.iter().copied()).collect();
        if labels.is_empty() || length == 0 {
            return (Vec::new(), None);
        }
        let vocabulary = (self.blank + 1) as usize;
        let frames = length.div_ceil(self.subsampling).min(ctc.len() / vocabulary);
        let repeats = labels.windows(2).filter(|pair| pair[0] == pair[1]).count();
        let Some(split) = [1, 2].into_iter().find(|&parts| frames * parts >= labels.len() + repeats) else {
            return (Vec::new(), Some(format!("{frames} frames are too few for {} CTC labels", labels.len())));
        };
        let mut log_probs = Vec::with_capacity(frames * split);
        for row in ctc.chunks_exact(vocabulary).take(frames) {
            let row = log_softmax(row);
            for _ in 1..split {
                log_probs.push(row.clone());
            }
            log_probs.push(row);
        }
        let spans = match forced_align(&log_probs, &labels, self.blank) {
            Some(path) => merge_tokens(&path, self.blank),
            None => Vec::new(),
        };
        if spans.len() != labels.len() {
            return (Vec::new(), Some("the CTC alignment did not place every label".into()));
        }
        let step = self.subsampling / split;
        let mut spans = spans.into_iter().map(|(a, b)| (a * step, b * step));
        let mut timed = Vec::new();
        for (word, labels) in &words {
            let mut first = None;
            let mut last = 0;
            for span in spans.by_ref().take(labels.len()) {
                first.get_or_insert(span.0);
                last = span.1;
            }
            if let Some(first) = first {
                timed.push((word.clone(), first, last));
            }
        }
        let hop = self.hop;
        let ctc_times = || {
            timed
                .iter()
                .map(|(w, s, e)| Word { text: w.clone(), start: *s as f64 * hop, end: (*e).min(length) as f64 * hop })
                .collect::<Vec<_>>()
        };
        let Some(boundary) = boundary.filter(|b| b.len() >= 2 * length) else { return (ctc_times(), None) };
        let pairs = boundary[..2 * length].as_chunks::<2>().0;
        let mut starts: Vec<f64> = pairs.iter().map(|p| log_sigmoid(p[0] as f64)).collect();
        let mut ends: Vec<f64> = pairs.iter().map(|p| log_sigmoid(p[1] as f64)).collect();
        starts.push(starts[length - 1]);
        ends.push(ends[length - 1]);
        let anchors: Vec<(f64, f64)> = timed.iter().map(|&(_, s, e)| (s as f64, e as f64)).collect();
        match place_word_boundaries(&starts, &ends, &anchors, self.window, self.penalty, self.min_duration) {
            Some(placed) => {
                let words = timed
                    .iter()
                    .zip(placed)
                    .map(|((w, _, _), (s, e))| Word { text: w.clone(), start: s as f64 * hop, end: e as f64 * hop })
                    .collect();
                (words, None)
            }
            None => (ctc_times(), Some("infeasible word boundary placement; kept the CTC times".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    fn reference() -> Value {
        serde_json::from_str(include_str!("../../../tests/fixtures/cohere/reference.json")).unwrap()
    }

    #[test]
    fn primitives_match_the_reference() {
        let reference = reference();
        let p = &reference["primitives"];
        let rows: Vec<Vec<f64>> = serde_json::from_value(p["log_probs"].clone()).unwrap();
        let targets: Vec<i32> = serde_json::from_value(p["targets"].clone()).unwrap();
        let blank = p["blank"].as_i64().unwrap() as i32;
        let labels = forced_align(&rows, &targets, blank).unwrap();
        assert_eq!(serde_json::to_value(&labels).unwrap(), p["labels"]);
        let spans: Vec<[usize; 2]> = merge_tokens(&labels, blank).into_iter().map(|(a, b)| [a, b]).collect();
        assert_eq!(serde_json::to_value(spans).unwrap(), p["spans"]);
        let scores = |key: &str| -> Vec<f64> {
            serde_json::from_value::<Vec<f64>>(p[key].clone()).unwrap().into_iter().map(log_sigmoid).collect()
        };
        let anchors: Vec<(f64, f64)> = serde_json::from_value(p["anchors"].clone()).unwrap();
        let placed = place_word_boundaries(&scores("starts"), &scores("ends"), &anchors, 6.0, 0.05, 3).unwrap();
        let placed: Vec<[usize; 2]> = placed.into_iter().map(|(a, b)| [a, b]).collect();
        assert_eq!(serde_json::to_value(placed).unwrap(), p["placed"]);
    }

    #[test]
    fn boundaries_need_room() {
        let flat = vec![0.0; 10];
        assert_eq!(place_word_boundaries(&flat, &flat, &[], 4.0, 0.05, 6), Some(vec![]));
        assert_eq!(place_word_boundaries(&flat, &flat, &[(1.0, 2.0), (3.0, 4.0)], 1.0, 0.05, 6), None);
    }

    #[test]
    fn repeated_labels_need_a_blank_between() {
        let rows = vec![vec![0.0, -10.0]; 2];
        assert_eq!(forced_align(&rows, &[0, 0], 1), None);
        let rows = vec![vec![0.0, -10.0]; 3];
        assert_eq!(forced_align(&rows, &[0, 0], 1), Some(vec![0, 1, 0]));
    }

    #[test]
    fn detects_script_and_folds_case() {
        assert!(chinese_or_japanese("東京は日本の首都です。"));
        assert!(!chinese_or_japanese("Tokyo 東"));
        assert_eq!(casefold("Straße ΣΊΣΥΦΟΣ"), "strasse σίσυφοσ");
    }
}
