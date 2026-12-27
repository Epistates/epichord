//! Voice activity detection: where the speech is, where it pauses, and where a
//! long clip can be cut into pieces a model accepts.
//!
//! [`EnergyVad`] decides from frame loudness relative to the clip's own noise
//! floor. A neural detector can implement [`VoiceActivity`] the same way: score
//! frames, then pass the per-frame decisions through [`regions_from_frames`] so
//! that the minimum durations and padding of [`VadParams`] apply equally.

use std::ops::Range;

use super::Samples;
use crate::error::Result;

/// Finds the stretches of a clip that contain speech.
pub trait VoiceActivity {
    /// Speech regions as sample index ranges into `samples`: sorted, disjoint
    /// and non-adjacent.
    fn regions(&mut self, samples: &Samples) -> Result<Vec<Range<usize>>>;
}

/// How to decide what is speech.
///
/// The timing fields (`frame_seconds` and below) apply to any detector; the
/// level fields are used by the energy detector only.
#[derive(Clone, Debug, PartialEq)]
pub struct VadParams {
    /// Analysis frame length (and hop) in seconds.
    pub frame_seconds: f64,
    /// Frames quieter than this (dBFS, RMS) are never speech.
    pub floor_db: f32,
    /// How far above the clip's noise floor (its 10th-percentile frame level) a
    /// frame must rise to start speech, in dB.
    pub margin_db: f32,
    /// Once speech has started it continues while frames stay within this many
    /// dB below the start threshold.
    pub hysteresis_db: f32,
    /// Speech shorter than this is dropped as a click or breath.
    pub min_speech_seconds: f64,
    /// Pauses shorter than this do not end speech.
    pub min_silence_seconds: f64,
    /// Extend every region by this much on each side, to keep soft onsets and releases.
    pub padding_seconds: f64,
}

impl Default for VadParams {
    fn default() -> Self {
        Self {
            frame_seconds: 0.02,
            floor_db: -50.0,
            margin_db: 12.0,
            hysteresis_db: 6.0,
            min_speech_seconds: 0.08,
            min_silence_seconds: 0.25,
            padding_seconds: 0.1,
        }
    }
}

impl VadParams {
    fn frame_len(&self, rate: u32) -> usize {
        ((self.frame_seconds * f64::from(rate)).round() as usize).max(1)
    }
}

/// The energy detector as a [`VoiceActivity`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnergyVad {
    /// Detection settings.
    pub params: VadParams,
}

impl VoiceActivity for EnergyVad {
    fn regions(&mut self, samples: &Samples) -> Result<Vec<Range<usize>>> {
        Ok(speech_regions(samples, &self.params))
    }
}

/// RMS level in dBFS of consecutive `frame`-sample frames (the last may be short).
fn frame_levels(values: &[f32], frame: usize) -> Vec<f32> {
    values
        .chunks(frame)
        .map(|chunk| {
            let power = chunk.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / chunk.len() as f64;
            (10.0 * power.max(1e-12).log10()) as f32
        })
        .collect()
}

/// Per-frame decisions with hysteresis, and the estimated noise floor.
fn active_frames(levels: &[f32], params: &VadParams) -> (Vec<bool>, f32) {
    if levels.is_empty() {
        return (Vec::new(), f32::NEG_INFINITY);
    }
    let mut ordered = levels.to_vec();
    let (_, &mut noise, upper) = ordered.select_nth_unstable_by(levels.len() / 10, f32::total_cmp);
    let peak = upper.iter().copied().fold(noise, f32::max);
    // Never demand more than halfway from the noise floor to the peak, so a
    // clip that is speech throughout is not mistaken for noise.
    let start = (noise + params.margin_db).min((noise + peak) / 2.0).max(params.floor_db);
    let keep = (start - params.hysteresis_db).max(params.floor_db);
    let mut speaking = false;
    let active = levels
        .iter()
        .map(|&level| {
            speaking = if speaking { level > keep } else { level > start };
            speaking
        })
        .collect();
    (active, noise)
}

/// Turn per-frame decisions into sample ranges: drop speech shorter than
/// `min_speech_seconds`, bridge pauses shorter than `min_silence_seconds`, pad
/// by `padding_seconds`, and merge what then touches. `frame` is the hop in
/// samples and `len` the clip length. For use by any [`VoiceActivity`].
pub fn regions_from_frames(
    active: &[bool],
    frame: usize,
    len: usize,
    rate: u32,
    params: &VadParams,
) -> Vec<Range<usize>> {
    collect_regions(active, frame, len, rate, params, |run| run)
}

fn collect_regions(
    active: &[bool],
    frame: usize,
    len: usize,
    rate: u32,
    params: &VadParams,
    refine: impl Fn(Range<usize>) -> Range<usize>,
) -> Vec<Range<usize>> {
    let samples = |seconds: f64| (seconds.max(0.0) * f64::from(rate)).round() as usize;
    let frame = frame.max(1);
    let min_silence = samples(params.min_silence_seconds);
    let min_speech = samples(params.min_speech_seconds).max(1);
    let padding = samples(params.padding_seconds);
    let mut regions: Vec<Range<usize>> = Vec::new();
    let mut emit = |run: Range<usize>| {
        if run.len() < min_speech {
            return;
        }
        let refined = refine(run.clone());
        let run = if refined.len() >= min_speech { refined } else { run };
        let padded = run.start.saturating_sub(padding)..run.end.saturating_add(padding).min(len);
        match regions.last_mut() {
            Some(last) if padded.start <= last.end => last.end = padded.end,
            _ => regions.push(padded),
        }
    };

    // Bridge short pauses before testing duration. Only the latest run
    // can still grow, so earlier runs can go straight into the output.
    let mut pending: Option<Range<usize>> = None;
    let mut index = 0;
    while index < active.len() {
        if !active[index] {
            index += 1;
            continue;
        }
        let begin = index;
        while index < active.len() && active[index] {
            index += 1;
        }
        let run = begin.saturating_mul(frame).min(len)..index.saturating_mul(frame).min(len);
        if let Some(last) = &mut pending
            && run.start - last.end < min_silence
        {
            last.end = run.end;
        } else if let Some(done) = pending.replace(run) {
            emit(done);
        }
    }
    if let Some(last) = pending {
        emit(last);
    }
    regions
}

// Keep the original boundary for gradual attacks and releases. Only trim
// silence when the signal rises sharply within the 2 ms safety margin.
fn quiet_edge(mut samples: impl Iterator<Item = f32>, floor: f32, margin: usize) -> usize {
    let Some(quiet) = samples.position(|x| x.abs() >= floor) else { return 0 };
    if quiet > margin && samples.take(margin).any(|x| x.abs() >= 4.0 * floor) { quiet - margin } else { 0 }
}

/// Speech regions of a clip found by frame energy, as sample index ranges.
///
/// The threshold adapts to the clip: a frame starts speech when it is
/// `margin_db` above the clip's noise floor (but never needs more than half
/// the way to the loudest frame, and never less than `floor_db`). When padding
/// covers less than a frame, retain adjacent low-level speech and trim quiet
/// edges at sharp transitions, preserving a 2 ms margin and minimum duration.
pub fn speech_regions(samples: &Samples, params: &VadParams) -> Vec<Range<usize>> {
    let frame = params.frame_len(samples.rate);
    let levels = frame_levels(&samples.values, frame);
    let (active, noise) = active_frames(&levels, params);
    let padding = (params.padding_seconds * f64::from(samples.rate)).round() as usize;
    if padding >= frame {
        return regions_from_frames(&active, frame, samples.len(), samples.rate, params);
    }
    // Retain one frame of context for a weak transition clearly above the
    // background. Count any explicitly requested padding toward that context.
    let edge = (noise + params.margin_db).max(params.floor_db - params.hysteresis_db);
    let extension = frame - padding;
    // A loud onset can activate a whole frame. Trim only consecutive samples
    // below the absolute floor at detected transitions, before adding padding.
    let floor = 10_f32.powf(params.floor_db / 20.);
    // Leave a small margin for soft consonants and waveform zero crossings.
    let margin = (0.002 * f64::from(samples.rate)).ceil() as usize;
    collect_regions(&active, frame, samples.len(), samples.rate, params, |mut run| {
        let values = &samples.values[run.clone()];
        if run.start > 0 && levels[run.start / frame - 1] > edge {
            run.start = run.start.saturating_sub(extension);
        } else if run.start > 0 {
            run.start += quiet_edge(values.iter().take(frame).copied(), floor, margin);
        }
        if run.end < samples.len() && levels[run.end / frame] > edge {
            run.end = (run.end.saturating_add(extension)).min(samples.len());
        } else if run.end < samples.len() {
            run.end -= quiet_edge(values.iter().rev().take(frame).copied(), floor, margin);
        }
        run
    })
}

/// Seconds of silence at the end of the clip: the whole clip when it holds no
/// speech. Useful for end-of-turn detection on a growing recording.
pub fn trailing_silence(samples: &Samples, params: &VadParams) -> f64 {
    let unpadded = VadParams { padding_seconds: 0.0, ..params.clone() };
    let end = speech_regions(samples, &unpadded).last().map_or(0, |region| region.end);
    if samples.rate == 0 { 0.0 } else { (samples.len() - end) as f64 / f64::from(samples.rate) }
}

/// Shortest pause that is preferred as a cut point over a longer chunk.
const GOOD_PAUSE_SECONDS: f64 = 0.3;
/// Frame length used to find cut points.
const SPLIT_FRAME_SECONDS: f64 = 0.01;

/// Cut a clip into pieces of at most `max_seconds` for a model with a limited
/// context, as sample index ranges.
///
/// The ranges are in order and cover the whole clip, silence included. Cuts
/// fall in pauses whenever a window has one: the latest pause of at least
/// 0.3 s in the second half of the window, else the longest pause there, cut
/// at its quietest point, and the pieces abut. Only when a window holds no
/// pause at all is it cut at the quietest 10 ms within its last fifth, and the
/// next piece then starts `overlap_seconds` earlier (at most a quarter of
/// `max_seconds`) so a word straddling the cut is heard whole in at least one
/// piece. An empty clip gives no ranges. Deterministic.
pub fn split_for_model(samples: &Samples, max_seconds: f64, overlap_seconds: f64) -> Vec<Range<usize>> {
    split(&samples.values, samples.rate, max_seconds, overlap_seconds)
}

/// Use the same amount of context for each decision regardless of the
/// microphone's block size. Leave room for the last word on either side.
pub(crate) fn first_cut(values: &[f32], rate: u32, seconds: f64) -> usize {
    split(values, rate, seconds, 0.0)[0].end
}

/// Keep context on both sides of a digital mute. Only skip whole frames
/// containing exactly zero, even when the estimated noise floor is high.
pub(crate) fn split_recording(samples: &Samples, max_seconds: f64) -> Vec<Range<usize>> {
    let rate = samples.rate as usize;
    let frame = (rate / 100).max(1);
    let gap = 2 * rate;
    let padding = rate / 5;
    let mut pieces = Vec::new();
    let mut emit = |start, end| {
        for range in split(&samples.values[start..end], samples.rate, max_seconds, 0.0) {
            pieces.push(start + range.start..start + range.end);
        }
    };
    let mut start = 0;
    let mut end = 0;
    for (i, block) in samples.values.chunks(frame).enumerate() {
        if block.iter().any(|&v| v != 0.0) {
            let at = i * frame;
            if at - end >= gap {
                if end > 0 {
                    emit(start, end + padding);
                }
                start = at - padding;
            }
            end = at + block.len();
        }
    }
    if end > 0 {
        emit(start, if samples.len() - end >= gap { end + padding } else { samples.len() });
    }
    pieces
}

#[allow(clippy::single_range_in_vec_init)]
fn split(values: &[f32], sample_rate: u32, max_seconds: f64, overlap_seconds: f64) -> Vec<Range<usize>> {
    let len = values.len();
    let rate = f64::from(sample_rate);
    let max = ((max_seconds * rate).floor() as usize).max(1);
    if len == 0 {
        return Vec::new();
    }
    if len <= max {
        return vec![0..len];
    }
    let overlap = ((overlap_seconds.max(0.0) * rate).round() as usize).min(max / 4);
    let frame = ((SPLIT_FRAME_SECONDS * rate).round() as usize).max(1);
    let levels = frame_levels(values, frame);
    let params = VadParams { padding_seconds: 0.0, min_silence_seconds: 0.1, ..VadParams::default() };
    let hop = params.frame_len(sample_rate);
    let (active, _) = active_frames(&frame_levels(values, hop), &params);
    let speech = regions_from_frames(&active, hop, len, sample_rate, &params);
    // Per split frame: whether any of it is speech.
    let mut voiced = vec![false; levels.len()];
    for region in &speech {
        for flag in &mut voiced[region.start / frame..region.end.div_ceil(frame).min(levels.len())] {
            *flag = true;
        }
    }
    let good_pause = ((GOOD_PAUSE_SECONDS * rate / frame as f64).round() as usize).max(1);

    let mut pieces = Vec::new();
    let mut start = 0;
    while len - start > max {
        // Leave context for the last word. A midpoint cut in the last
        // frame could otherwise leave less than one 10 ms feature frame.
        let tail = (rate as usize).min(max / 4);
        let limit = (start + max).min(len - tail);
        // Whole frames inside [start + max/2, limit].
        let first = (start + max / 2).div_ceil(frame);
        let last = limit / frame; // exclusive
        let cut = if first < last {
            choose_cut(&levels[first..last], &voiced[first..last], good_pause).map(|(index, paused)| {
                let at = ((first + index) * frame + frame / 2).clamp(start + 1, limit);
                (at, paused)
            })
        } else {
            None
        };
        let (at, paused) = cut.unwrap_or((limit, false));
        pieces.push(start..at);
        start = if paused { at } else { at - overlap.min(at - start - 1) };
    }
    pieces.push(start..len);
    pieces
}

/// Where to cut within a window of frames: `(frame index, whether in a pause)`.
fn choose_cut(levels: &[f32], voiced: &[bool], good_pause: usize) -> Option<(usize, bool)> {
    let quietest = |range: Range<usize>| {
        // The quietest frame; ties go to the latest, keeping pieces long.
        range.rev().min_by(|&a, &b| levels[a].total_cmp(&levels[b]))
    };
    let mut pauses: Vec<Range<usize>> = Vec::new();
    let mut index = 0;
    while index < voiced.len() {
        if voiced[index] {
            index += 1;
            continue;
        }
        let begin = index;
        while index < voiced.len() && !voiced[index] {
            index += 1;
        }
        pauses.push(begin..index);
    }
    let chosen = pauses
        .iter()
        .rev()
        .find(|pause| pause.len() >= good_pause)
        // Among equally long pauses `max_by_key` keeps the last, i.e. the latest.
        .or_else(|| pauses.iter().max_by_key(|pause| pause.len()));
    if let Some(pause) = chosen {
        return quietest(pause.clone()).map(|i| (i, true));
    }
    // No pause: a hard cut at the quietest frame in the last fifth.
    let tail = levels.len() - (levels.len() / 5).max(1);
    quietest(tail..levels.len()).map(|i| (i, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 16_000;

    /// A deterministic "voice": a 180 Hz tone with harmonics and a syllable-rate
    /// amplitude wobble, at roughly -15 dBFS.
    fn voice(seconds: f64) -> Vec<f32> {
        let n = (seconds * f64::from(RATE)) as usize;
        (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(RATE);
                let tone = (2.0 * std::f64::consts::PI * 180.0 * t).sin()
                    + 0.5 * (2.0 * std::f64::consts::PI * 360.0 * t).sin();
                let wobble = 0.6 + 0.4 * (2.0 * std::f64::consts::PI * 4.0 * t).sin().abs();
                (0.2 * tone * wobble) as f32
            })
            .collect()
    }

    /// Low-level deterministic noise at about -60 dBFS.
    fn hiss(seconds: f64) -> Vec<f32> {
        let n = (seconds * f64::from(RATE)) as usize;
        let mut state = 0x2545_f491u32;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f32 / u32::MAX as f32 - 0.5) * 0.002
            })
            .collect()
    }

    fn clip(parts: &[(bool, f64)]) -> Samples {
        let mut values = Vec::new();
        for &(speech, seconds) in parts {
            values.extend(if speech { voice(seconds) } else { hiss(seconds) });
        }
        Samples::new(values, RATE)
    }

    fn at(seconds: f64) -> usize {
        (seconds * f64::from(RATE)) as usize
    }

    fn near(actual: usize, expected: usize, tolerance_seconds: f64) -> bool {
        actual.abs_diff(expected) <= at(tolerance_seconds)
    }

    #[test]
    fn finds_speech_between_pauses() {
        let audio = clip(&[(false, 1.0), (true, 1.5), (false, 1.0), (true, 0.8), (false, 0.5)]);
        let unpadded = VadParams { padding_seconds: 0.0, ..VadParams::default() };
        let regions = speech_regions(&audio, &unpadded);
        assert_eq!(regions.len(), 2, "{regions:?}");
        assert!(near(regions[0].start, at(1.0), 0.03) && near(regions[0].end, at(2.5), 0.03), "{regions:?}");
        assert!(near(regions[1].start, at(3.5), 0.03) && near(regions[1].end, at(4.3), 0.03), "{regions:?}");
        let padded = speech_regions(&audio, &VadParams::default());
        assert!(near(padded[0].start, at(0.9), 0.03) && near(padded[1].end, at(4.4), 0.03), "{padded:?}");
        assert_eq!(EnergyVad::default().regions(&audio).unwrap(), padded);
    }

    #[test]
    fn sharp_edges_are_refined_only_when_padding_is_short() {
        let mut values = vec![0.; RATE as usize];
        values[at(0.211)..at(0.609)].fill(0.1);
        let audio = Samples::new(values, RATE);
        let mut params = VadParams { padding_seconds: 0., ..Default::default() };
        assert_eq!(speech_regions(&audio, &params), vec![at(0.209)..at(0.611)]);
        assert!((trailing_silence(&audio, &params) - 0.389).abs() < 1e-6);
        params.padding_seconds = 0.1;
        assert_eq!(speech_regions(&audio, &params), vec![at(0.1)..at(0.72)]);
    }

    #[test]
    fn quiet_context_is_retained_once() {
        let mut values = vec![0.; RATE as usize];
        values[at(0.18)..at(0.62)].fill(0.002);
        values[at(0.2)..at(0.6)].fill(0.1);
        let audio = Samples::new(values, RATE);
        for padding_seconds in [0., 0.01, 0.02] {
            let params = VadParams { padding_seconds, ..Default::default() };
            assert_eq!(speech_regions(&audio, &params), vec![at(0.18)..at(0.62)]);
        }
    }

    #[test]
    fn soft_edges_keep_the_full_frame() {
        let mut values = vec![0.; RATE as usize];
        values[at(0.211)..at(0.609)].fill(0.008);
        values[at(0.25)..at(0.57)].fill(0.1);
        let audio = Samples::new(values, RATE);
        let params = VadParams { padding_seconds: 0., ..Default::default() };
        assert_eq!(speech_regions(&audio, &params), vec![at(0.2)..at(0.62)]);
    }

    #[test]
    fn edge_trimming_preserves_minimum_duration() {
        let mut values = vec![0.; RATE as usize];
        values[at(0.211)..at(0.271)].fill(0.1);
        let audio = Samples::new(values, RATE);
        let params = VadParams { padding_seconds: 0., ..Default::default() };
        assert_eq!(speech_regions(&audio, &params), vec![at(0.2)..at(0.28)]);
    }

    #[test]
    fn silence_and_constant_speech() {
        assert!(speech_regions(&Samples::new(vec![0.0; 32_000], RATE), &VadParams::default()).is_empty());
        assert!(speech_regions(&Samples::new(hiss(2.0), RATE), &VadParams::default()).is_empty());
        assert!(speech_regions(&Samples::new(vec![], RATE), &VadParams::default()).is_empty());
        let talking = Samples::new(voice(3.0), RATE);
        assert_eq!(speech_regions(&talking, &VadParams::default()), vec![0..talking.len()]);
    }

    #[test]
    fn short_bursts_and_short_pauses() {
        // A 40 ms click is dropped; a 100 ms gap inside speech is bridged.
        let audio =
            clip(&[(false, 1.0), (true, 0.04), (false, 1.0), (true, 0.5), (false, 0.1), (true, 0.5), (false, 1.0)]);
        let unpadded = VadParams { padding_seconds: 0.0, ..VadParams::default() };
        let regions = speech_regions(&audio, &unpadded);
        assert_eq!(regions.len(), 1, "{regions:?}");
        assert!(near(regions[0].start, at(2.04), 0.03) && near(regions[0].end, at(2.04 + 1.1), 0.03), "{regions:?}");
    }

    #[test]
    fn regions_from_frames_applies_timing() {
        let params = VadParams {
            min_speech_seconds: 0.0,
            min_silence_seconds: 0.0,
            padding_seconds: 0.0,
            ..VadParams::default()
        };
        let frames = [false, true, true, false, true];
        assert_eq!(regions_from_frames(&frames, 10, 45, 100, &params), vec![10..30, 40..45]);
        let bridged = VadParams { min_silence_seconds: 0.2, ..params.clone() };
        assert_eq!(regions_from_frames(&frames, 10, 45, 100, &bridged), vec![10..45]);
        let padded = VadParams { padding_seconds: 0.05, ..params };
        assert_eq!(regions_from_frames(&frames, 10, 50, 100, &padded), vec![5..50]);
    }

    #[test]
    fn extreme_padding_and_frame_lengths_clamp_to_the_clip() {
        let mut params = VadParams {
            padding_seconds: f64::MAX,
            min_speech_seconds: 0.0,
            min_silence_seconds: 0.0,
            ..VadParams::default()
        };
        assert_eq!(regions_from_frames(&[false, true], 10, 20, 100, &params), vec![0..20]);

        params.padding_seconds = 0.0;
        let frame = usize::MAX / 2 + 1;
        assert_eq!(regions_from_frames(&[true, true], frame, 20, 100, &params), vec![0..20]);
        assert!(regions_from_frames(&[false, false, true], frame, 20, 100, &params).is_empty());
    }

    #[test]
    fn bridge_before_filtering_and_flush_the_short_final_frame() {
        let params = VadParams {
            min_speech_seconds: 0.25,
            min_silence_seconds: 0.2,
            padding_seconds: 0.0,
            ..VadParams::default()
        };
        // A single silent frame joins two short bursts. Two silent frames
        // meet the pause threshold exactly and must separate the next run.
        let frames = [true, false, true, false, false, true, true, true];
        assert_eq!(regions_from_frames(&frames, 10, 75, 100, &params), vec![0..30, 50..75]);
        assert_eq!(regions_from_frames(&frames, 10, 74, 100, &params), vec![0..30]);
    }

    #[test]
    fn trailing_silence_measures_the_end() {
        let audio = clip(&[(true, 1.0), (false, 0.7)]);
        assert!((trailing_silence(&audio, &VadParams::default()) - 0.7).abs() < 0.03);
        assert!((trailing_silence(&Samples::new(hiss(1.0), RATE), &VadParams::default()) - 1.0).abs() < 1e-9);
    }

    fn check_cover(pieces: &[Range<usize>], len: usize, max: usize, overlap: usize) {
        assert_eq!(pieces.first().unwrap().start, 0);
        assert_eq!(pieces.last().unwrap().end, len);
        for piece in pieces {
            assert!(!piece.is_empty() && piece.len() <= max, "{piece:?} longer than {max}");
        }
        for pair in pieces.windows(2) {
            assert!(pair[1].start <= pair[0].end && pair[0].end - pair[1].start <= overlap, "{pair:?}");
            assert!(pair[1].start > pair[0].start);
        }
    }

    #[test]
    fn short_clips_are_one_piece() {
        let audio = clip(&[(true, 2.0)]);
        assert_eq!(split_for_model(&audio, 30.0, 1.0), vec![0..audio.len()]);
        assert!(split_for_model(&Samples::new(vec![], RATE), 30.0, 1.0).is_empty());
    }

    #[test]
    fn cuts_in_pauses_not_words() {
        // Sentences of 4 s separated by 0.5 s pauses; at most 10 s per piece.
        let mut parts = Vec::new();
        for _ in 0..6 {
            parts.push((true, 4.0));
            parts.push((false, 0.5));
        }
        let audio = clip(&parts);
        let pieces = split_for_model(&audio, 10.0, 1.0);
        check_cover(&pieces, audio.len(), at(10.0), 0);
        let pauses: Vec<Range<usize>> = (0..6).map(|k| at(4.0 + 4.5 * k as f64)..at(4.5 + 4.5 * k as f64)).collect();
        for piece in &pieces[..pieces.len() - 1] {
            assert!(
                pauses.iter().any(|p| p.contains(&piece.end)),
                "cut at {} s is not in a pause",
                piece.end as f64 / 16e3
            );
        }
        // Two sentences fit in each piece.
        assert_eq!(pieces.len(), 3, "{pieces:?}");
        assert_eq!(pieces, split_for_model(&audio, 10.0, 1.0), "deterministic");
    }

    #[test]
    fn short_pauses_still_beat_hard_cuts() {
        // 0.15 s pauses only: shorter than a good pause but still a pause.
        let mut parts = Vec::new();
        for _ in 0..8 {
            parts.push((true, 2.35));
            parts.push((false, 0.15));
        }
        let audio = clip(&parts);
        let pieces = split_for_model(&audio, 6.0, 0.5);
        check_cover(&pieces, audio.len(), at(6.0), 0);
        for piece in &pieces[..pieces.len() - 1] {
            let offset = piece.end % at(2.5);
            assert!(offset >= at(2.35) - at(0.02), "cut at {} s is mid-word", piece.end as f64 / 16e3);
        }
    }

    #[test]
    fn continuous_speech_gets_hard_cuts_with_overlap() {
        let audio = clip(&[(true, 25.0)]);
        let pieces = split_for_model(&audio, 10.0, 1.0);
        check_cover(&pieces, audio.len(), at(10.0), at(1.0));
        for pair in pieces.windows(2) {
            assert_eq!(pair[0].end - pair[1].start, at(1.0));
            assert!(pair[0].len() >= at(8.0));
        }
        // Overlap is capped at a quarter of the piece.
        let capped = split_for_model(&audio, 2.0, 5.0);
        check_cover(&capped, audio.len(), at(2.0), at(0.5));
    }

    #[test]
    fn a_window_plus_one_sample_leaves_context_for_the_last_piece() {
        for rate in [16_000, 24_000, 44_100, 48_000] {
            let max = rate as usize * 20;
            let audio = Samples::new(vec![0.1; max + 1], rate);
            let pieces = split_for_model(&audio, 20.0, 0.0);
            check_cover(&pieces, max + 1, max, 0);
            assert_eq!(pieces.len(), 2);
            assert!(pieces[1].len() >= rate as usize);
        }
    }

    #[test]
    fn skips_only_long_digital_mutes_and_keeps_padding() {
        let mut audio = Samples::new(vec![0.0; at(40.0)], RATE);
        assert!(split_recording(&audio, 20.0).is_empty());
        audio.values[at(5.0)..at(6.0)].fill(1e-9);
        audio.values[at(7.0)..at(8.0)].fill(-1e-9);
        audio.values[at(35.0)..at(36.0)].fill(0.5);
        assert_eq!(split_recording(&audio, 20.0), vec![at(4.8)..at(8.2), at(34.8)..at(36.2)]);
        audio.values[0] = 0.1;
        *audio.values.last_mut().unwrap() = 0.2;
        let pieces = split_recording(&audio, 20.0);
        assert_eq!(pieces.len(), 4);
        assert_eq!(pieces[0].start, 0);
        assert_eq!(pieces[3].end, audio.len());
        assert!(pieces.iter().all(|piece| piece.len() >= at(0.2)));
    }

    #[test]
    fn silence_is_cut_into_full_pieces() {
        let audio = Samples::new(vec![0.0; at(25.0)], RATE);
        let pieces = split_for_model(&audio, 10.0, 1.0);
        check_cover(&pieces, audio.len(), at(10.0), 0);
        assert!(pieces[0].len() >= at(9.9), "{pieces:?}");
        // Degenerate limits still terminate and cover.
        let tiny = split_for_model(&Samples::new(vec![0.0; 100], RATE), 0.0, 0.0);
        check_cover(&tiny, 100, 1, 0);
    }
}
