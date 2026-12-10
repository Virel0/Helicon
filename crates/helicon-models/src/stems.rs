//! Music split into its stems (drums, bass, other and vocals) by HT-Demucs, the hybrid
//! transformer Demucs (Rouard, Massa and Défossez, 2023; code and weights under the MIT
//! licence). The model reads a stereo segment two ways at once, as its spectrogram and as the
//! sound itself; [`spectrum`] makes that spectrogram and turns the model's back into sound.

pub mod spectrum;

/// Samples a second the separator reads.
pub const SAMPLE_RATE: u32 = 44_100;

#[cfg(test)]
mod tests;
