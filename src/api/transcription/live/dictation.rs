use super::LiveTranscription;

impl LiveTranscription {
    pub(super) fn cut_dictation(&mut self) {
        let cut = quiet_cut(&self.session.audio, self.frame);
        let tail = self.session.audio.split_off(cut);
        // The preview may include words beyond the cut.
        self.session.reset_draft();
        let continuing = self.voiced >= self.frames.onset;
        self.commit(false);
        if tail.iter().any(|&v| v != 0.0) {
            self.session.audio = tail;
            self.overlap.reference = self.playback.clone();
            if continuing {
                self.voiced = self.frames.onset;
            }
        }
    }
}

// Mirror VoiceGate.continuousCut. Leave a second for the next decode,
// scaled down for short custom caps. Prefer the latest substantial pause,
// then the longest short pause, then the quietest frame near the end.
fn quiet_cut(audio: &[f32], frame: usize) -> usize {
    let frames = audio.len() / frame;
    let limit = frames - 100.min(frames / 4);
    let mut run = 0;
    let mut best = 0;
    let mut cut = 0;
    let mut lowest = f64::INFINITY;
    let mut fallback = limit * frame;
    for i in frames / 2..limit {
        let block = &audio[i * frame..(i + 1) * frame];
        let power = block.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / frame as f64;
        if i + 200 >= limit && power <= lowest {
            lowest = power;
            fallback = i * frame + frame / 2;
        }
        if power <= f64::from(0.002_f32).powi(2) {
            run += 1;
            if run >= 30 || run >= best {
                best = run;
                cut = (i + 1 - run) * frame + run * frame / 2;
            }
        } else {
            run = 0;
        }
    }
    if best >= 10 { cut } else { fallback }
}
