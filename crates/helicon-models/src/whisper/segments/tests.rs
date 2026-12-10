use super::*;

/// Tiny's first timestamp: 99 languages.
const T0: u32 = 50_364;

/// A vocabulary of tiny's size with every token scored `base`.
fn flat(base: f32) -> Vec<f32> {
    vec![base; 51_865]
}

#[test]
fn the_special_tokens_follow_the_languages() {
    assert_eq!(first_timestamp(99), T0);
    assert_eq!(no_speech_token(99), 50_362);
    // Large-v3 knows Cantonese too, which moves them one later.
    assert_eq!(first_timestamp(100), 50_365);
    assert_eq!(no_speech_token(100), 50_363);
}

#[test]
fn the_first_token_is_a_timestamp_within_the_first_second() {
    let mut scores = flat(0.0);
    scores[440] = 30.0; // a text token, far ahead
    scores[(T0 + 200) as usize] = 20.0; // 4 seconds in
    scores[(T0 + 10) as usize] = 5.0;
    let (token, _) = next_token(&scores, &[], T0);
    assert_eq!(token, T0 + 10);
}

#[test]
fn timestamps_come_in_pairs_and_never_go_back() {
    // After the opening timestamp, text (or the end), not another timestamp.
    let mut scores = flat(0.0);
    scores[(T0 + 5) as usize] = 30.0;
    scores[440] = 1.0;
    assert_eq!(next_token(&scores, &[T0], T0).0, 440);
    // After text then one timestamp, no text: another timestamp or the end.
    let mut scores = flat(0.0);
    scores[440] = 30.0;
    scores[(T0 + 50) as usize] = 2.0;
    assert_eq!(next_token(&scores, &[T0, 440, T0 + 50], T0).0, T0 + 50);
    // Two timestamps in a row: text next.
    let mut scores = flat(0.0);
    scores[(T0 + 60) as usize] = 30.0;
    scores[441] = 1.0;
    assert_eq!(next_token(&scores, &[T0, 440, T0 + 50, T0 + 50], T0).0, 441);
    // After text, a timestamp earlier than the last one isn't allowed.
    let mut scores = flat(-10.0);
    scores[(T0 + 20) as usize] = 30.0;
    scores[(T0 + 70) as usize] = 29.0;
    let (token, _) = next_token(&scores, &[T0, 440, T0 + 50, T0 + 50, 441], T0);
    assert_eq!(token, T0 + 70);
}

#[test]
fn a_timestamp_is_taken_when_all_together_are_more_likely_than_any_text() {
    // No one timestamp beats the best text token, but all of them together do.
    let mut scores = flat(f32::NEG_INFINITY);
    scores[440] = 5.0;
    scores[END as usize] = 0.0;
    for t in T0 + 11..T0 + 200 {
        scores[t as usize] = 1.0;
    }
    scores[(T0 + 30) as usize] = 1.5;
    let (token, log) = next_token(&scores, &[T0, 440], T0);
    assert_eq!(token, T0 + 30);
    assert!(log < 0.0, "{log}");
    // Without them, the text token.
    let mut scores = flat(f32::NEG_INFINITY);
    scores[440] = 5.0;
    scores[(T0 + 30) as usize] = 1.5;
    assert_eq!(next_token(&scores, &[T0, 440], T0).0, 440);
}

#[test]
fn non_speech_and_task_tokens_are_never_written() {
    let mut scores = flat(-10.0);
    scores[NON_SPEECH[0] as usize] = 50.0;
    scores[50_359] = 50.0; // transcribe
    scores[50_362] = 50.0; // no speech
    scores[441] = 1.0;
    assert_eq!(next_token(&scores, &[T0, 440], T0).0, 441);
}

#[test]
fn a_window_is_cut_at_its_timestamp_pairs_and_the_next_starts_at_the_last_close() {
    // [0.00] a b [1.00][1.00] c [2.40][2.40] d   (the last segment unfinished)
    let tokens = [T0, 10, 11, T0 + 50, T0 + 50, 12, T0 + 120, T0 + 120, 13];
    let (segments, advance) = cut(&tokens, T0, 30.0, 3_000);
    assert_eq!(
        segments,
        vec![
            Segment {
                start: 30.0,
                end: 31.0,
                tokens: vec![10, 11]
            },
            Segment {
                start: 31.0,
                end: 32.4,
                tokens: vec![12]
            },
        ]
    );
    // 2.40 s is 120 steps, 240 frames.
    assert_eq!(advance, 240);
}

#[test]
fn a_window_ending_in_one_timestamp_is_read_to_its_end() {
    // [0.00] a [1.00][1.00] b [2.00]   then silence to the window's end
    let tokens = [T0, 10, T0 + 50, T0 + 50, 11, T0 + 100];
    let (segments, advance) = cut(&tokens, T0, 0.0, 3_000);
    assert_eq!(segments.len(), 2);
    assert_eq!(
        segments[1],
        Segment {
            start: 1.0,
            end: 2.0,
            tokens: vec![11]
        }
    );
    assert_eq!(advance, 3_000);
}

#[test]
fn a_window_with_no_pair_is_one_segment_to_its_last_timestamp() {
    let (segments, advance) = cut(&[T0, 10, 11, T0 + 75], T0, 60.0, 1_200);
    assert_eq!(
        segments,
        vec![Segment {
            start: 60.0,
            end: 61.5,
            tokens: vec![10, 11]
        }]
    );
    assert_eq!(advance, 1_200);
    // No timestamp after the first: to the window's end.
    let (segments, _) = cut(&[T0, 10], T0, 0.0, 1_200);
    assert_eq!(segments[0].end, 12.0);
    // Nothing said: no segment.
    assert!(cut(&[T0], T0, 0.0, 1_200).0.is_empty());
}

#[test]
fn timestamps_past_the_audio_end_with_it() {
    // The last window, 15 seconds at 60 s: [2.00] a [10.00][10.00] b [20.00]
    let tokens = [T0 + 100, 10, T0 + 500, T0 + 500, 11, T0 + 1_000];
    let (segments, _) = cut(&tokens, T0, 60.0, 1_500);
    assert_eq!(
        segments,
        vec![
            Segment {
                start: 62.0,
                end: 70.0,
                tokens: vec![10]
            },
            Segment {
                start: 70.0,
                end: 75.0,
                tokens: vec![11]
            },
        ]
    );
    // A whole pair past it: [0.00] a [16.00][16.00] b [18.00][18.00]
    let tokens = [T0, 10, T0 + 800, T0 + 800, 12, T0 + 900, T0 + 900];
    let (segments, _) = cut(&tokens, T0, 60.0, 1_500);
    let times: Vec<(f32, f32)> = segments.iter().map(|s| (s.start, s.end)).collect();
    assert_eq!(times, [(60.0, 75.0), (75.0, 75.0)]);
    // A window with no pair.
    let (segments, _) = cut(&[T0, 13, T0 + 1_000], T0, 60.0, 1_500);
    assert_eq!((segments[0].start, segments[0].end), (60.0, 75.0));
}

#[test]
fn a_long_recording_is_read_window_by_window() {
    let device = Device::flex();
    let model = crate::WhisperConfig {
        mel_bands: 80,
        width: 16,
        heads: 2,
        encoder_layers: 1,
        decoder_layers: 1,
        feed_forward: 32,
        vocab_size: 51_865,
        audio_positions: 1500,
        text_positions: 16,
        approximate_gelu: false,
    }
    .init(&device);
    // 75 seconds: at least three windows, whatever a random model writes.
    let samples: Vec<f32> = (0..75 * 16_000)
        .map(|i| 0.2 * (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin())
        .collect();
    let segments = model.segments(&samples, Some(0), &device).unwrap();
    for pair in segments.windows(2) {
        assert!(pair[0].start <= pair[1].start, "{segments:?}");
    }
    for segment in &segments {
        assert!(
            segment.start <= segment.end && segment.end <= 75.0 + 1e-3,
            "{segment:?}"
        );
        assert!(!segment.tokens.is_empty());
        assert!(segment.tokens.iter().all(|t| *t < END), "{segment:?}");
    }
}
