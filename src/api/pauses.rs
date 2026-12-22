//! Optional sentence and paragraph timing shared by all synthesis backends.
use std::sync::LazyLock;

use regex::Regex;
use unicode_segmentation::UnicodeSegmentation;

use crate::{Error, Result, Samples, SpeakOptions};

const LIMIT: u32 = 60_000;
static BREAK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"^<break\s+time\s*=\s*(?:"([^"]+)"|'([^']+)')\s*/>"#).unwrap());

fn duration(value: &str) -> Result<u32> {
    let invalid = || Error::invalid("break time must be 0–60000ms or 0–60s with millisecond precision");
    let number = |s: &str| {
        if !s.bytes().all(|c| c.is_ascii_digit()) {
            return Err(invalid());
        }
        s.parse::<u32>().map_err(|_| invalid())
    };
    let ms = if let Some(ms) = value.strip_suffix("ms") {
        number(ms)?
    } else {
        let seconds = value.strip_suffix('s').ok_or_else(invalid)?;
        let (whole, fraction) = match seconds.split_once('.') {
            Some((w, f)) if (1..=3).contains(&f.len()) => (w, number(f)? * 10u32.pow(3 - f.len() as u32)),
            Some(_) => return Err(invalid()),
            None => (seconds, 0),
        };
        number(whole)?.saturating_mul(1000).saturating_add(fraction)
    };
    if ms > LIMIT {
        return Err(invalid());
    }
    Ok(ms)
}

fn tag(text: &str) -> Result<(usize, u32)> {
    let m = BREAK.captures(text).ok_or_else(|| Error::invalid(r#"expected <break time="500ms"/>"#))?;
    let value = m.get(1).or_else(|| m.get(2)).unwrap().as_str();
    Ok((m[0].len(), duration(value)?))
}

pub(super) fn validate(text: &str, options: &SpeakOptions) -> Result<()> {
    if options.sentence_pause_ms.into_iter().chain(options.paragraph_pause_ms).any(|ms| ms > LIMIT) {
        return Err(Error::invalid("sentence and paragraph pauses must be at most 60000 ms"));
    }
    if options.ssml_breaks {
        let mut rest = text;
        while let Some(start) = rest.find('<') {
            let (len, _) = tag(&rest[start..])?;
            rest = &rest[start + len..];
        }
    }
    Ok(())
}

pub(super) struct Part<'a> {
    pub text: &'a str,
    pub before: Option<u32>,
}

/// Split only at configured boundaries. An explicit break replaces an
/// automatic gap, and consecutive explicit breaks add together.
pub(super) fn plan<'a>(text: &'a str, options: &SpeakOptions) -> Result<(Vec<Part<'a>>, Option<u32>)> {
    let mut parts = Vec::new();
    let mut rest = text;
    let mut pending = None;
    loop {
        let boundary = if options.ssml_breaks { rest.find('<') } else { None };
        let section = &rest[..boundary.unwrap_or(rest.len())];
        let mut last = 0;
        let mut start = 0;
        let mut before = pending;
        for (offset, sentence) in section.split_sentence_bound_indices() {
            let words = sentence.trim();
            if !words.chars().any(char::is_alphanumeric) {
                continue;
            }
            let first = offset + sentence.len() - sentence.trim_start().len();
            if last > 0 {
                let gap = &section[last..first];
                let paragraph =
                    gap.contains('\u{2029}') || gap.matches('\n').count() >= 2 || gap.matches('\r').count() >= 2;
                let pause = if paragraph {
                    options.paragraph_pause_ms.or(options.sentence_pause_ms)
                } else {
                    options.sentence_pause_ms
                };
                if pause.is_some() {
                    parts.push(Part { text: section[start..first].trim(), before });
                    start = first;
                    before = pause;
                }
            }
            last = first + words.len();
        }
        if last > 0 {
            parts.push(Part { text: section[start..].trim(), before });
            pending = None;
        }
        let Some(i) = boundary else { break };
        let (size, ms) = tag(&rest[i..])?;
        let total = pending.unwrap_or(0) + ms;
        if total > LIMIT {
            return Err(Error::invalid("consecutive breaks exceed 60000 ms"));
        }
        pending = Some(total);
        rest = &rest[i + size..];
    }
    if parts.is_empty() {
        return Err(Error::UnsupportedText("there is nothing to say".into()));
    }
    Ok((parts, pending))
}

fn samples(rate: u32, ms: u32) -> usize {
    ((u64::from(rate) * u64::from(ms) + 500) / 1000) as usize
}

// Only adjust the edges adjacent to an explicit timing request. Preserve
// quiet internal syllables and all unconfigured phrase boundaries.
pub(super) fn leading(clip: &mut Samples, ms: u32) {
    let skip = clip.values.iter().position(|v| v.abs() > crate::audio::KOKORO_FLOOR).unwrap_or(0);
    let n = samples(clip.rate, ms);
    let len = clip.values.len();
    if n > skip {
        clip.values.resize(len + n - skip, 0.);
    }
    clip.values.copy_within(skip..len, n);
    clip.values.truncate(len + n - skip);
    clip.values[..n].fill(0.);
}

pub(super) fn trailing(clip: &mut Samples, ms: u32) {
    if let Some(last) = clip.values.iter().rposition(|v| v.abs() > crate::audio::KOKORO_FLOOR) {
        clip.values.truncate(last + 1);
    }
    clip.values.resize(clip.values.len() + samples(clip.rate, ms), 0.);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::testing::{self, FakeTts};

    #[test]
    fn paragraphs_and_tags_override_sentences() {
        let options = SpeakOptions::new().sentence_pause_ms(100).paragraph_pause_ms(250).ssml_breaks(true);
        let (parts, tail) = plan("One. Two.\r\n \r\nThree. <break time='0.35s'/> Four!\nFive.", &options).unwrap();
        assert_eq!(
            parts.iter().map(|p| (p.text, p.before)).collect::<Vec<_>>(),
            [("One.", None), ("Two.", Some(100)), ("Three.", Some(250)), ("Four!", Some(350)), ("Five.", Some(100))]
        );
        assert_eq!(tail, None);
        let (parts, _) = plan("One. Two.\n\nThree.", &SpeakOptions::new().paragraph_pause_ms(0)).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].text, "One. Two.");
        assert_eq!(parts[1].before, Some(0));
    }

    #[test]
    fn timed_edges_are_sample_exact_in_streams_and_clips() {
        let model = FakeTts(Box::new(|text, _, _, sink| {
            assert!(!text.contains('<'));
            sink(Samples::new(vec![0., 0.1, 0., 0.2, 0.], 24000))
        }));
        let engine = testing::engine(None, Some(model));
        let text = r#"<break time="1ms"/>One. Two! <break time="0s"/> Three.<break time="2ms"/><break time="0.001s"/>"#;
        let options = SpeakOptions::new().sentence_pause_ms(2).ssml_breaks(true).max_buffered_phrases(1);
        let clip = engine.speak(text, options.clone()).wait().unwrap();
        let mut expected = vec![0.; 24];
        for ms in [2, 0, 3] {
            expected.extend([0.1, 0., 0.2]);
            expected.extend(std::iter::repeat_n(0., ms * 24));
        }
        assert_eq!(clip.values, expected);
        let stream: Vec<_> = engine.speak_stream(text, options).map(|s| s.unwrap()).collect();
        assert_eq!(stream.len(), 3);
        assert_eq!(stream.into_iter().flat_map(|s| s.values).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn only_boundary_phrases_are_trimmed() {
        let model = FakeTts(Box::new(|_, _, _, sink| {
            for _ in 0..2 {
                sink(Samples::new(vec![0., 0.2, 0.], 24000))?;
            }
            Ok(())
        }));
        let engine = testing::engine(None, Some(model));
        let clip = engine.speak("One. Two.", SpeakOptions::new().sentence_pause_ms(0)).wait().unwrap();
        assert_eq!(clip.values, [0., 0.2, 0., 0., 0.2, 0.2, 0., 0., 0.2, 0.]);
    }

    #[test]
    fn rejects_bad_timing_before_synthesis() {
        let engine = testing::engine(None, Some(testing::sentence_tts()));
        for text in [
            "<speak>hello</speak>",
            "<break/>",
            "A <break time='-2ms'/> B",
            "<break time='0.0001s'/>",
            "<break time='60001ms'/>",
        ] {
            assert!(engine.try_speak_stream(text, SpeakOptions::new().ssml_breaks(true)).is_err());
        }
        assert!(engine.try_speak_stream("Hello.", SpeakOptions::new().sentence_pause_ms(60001)).is_err());
        assert_eq!(duration("60.000s").unwrap(), 60000);
        assert_eq!(duration("1.2s").unwrap(), 1200);
    }
}
