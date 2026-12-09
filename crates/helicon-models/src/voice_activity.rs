//! Voice activity: how likely each 32 ms of a 16 kHz recording is to be speech, from 0 to 1.
//!
//! The layers are Silero VAD v5's (MIT), so its published weights load as they are. Each chunk
//! of [`CHUNK`] samples is read with the [`CONTEXT`] samples before it: an STFT done as a
//! convolution (its right edge padded by reflection) gives each frame's magnitudes, four
//! convolutions with ReLU narrow them to one vector, an LSTM cell carries a state from chunk to
//! chunk, and a ReLU, a 1×1 convolution and a sigmoid give the probability. A recording starts
//! with zeros for its context and state, as the publisher's own wrapper does.

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig1d};
use burn::tensor::activation::{relu, sigmoid, tanh};
use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleSnapshot};

use crate::{Error, NoParamIds};

/// Samples a second the model reads.
pub const SAMPLE_RATE: u32 = 16_000;

/// Samples in one chunk: each gets one probability (32 ms).
pub const CHUNK: usize = 512;

/// Samples before a chunk that are read with it.
pub const CONTEXT: usize = 64;

/// The width of the LSTM state.
const STATE: usize = 128;

/// The STFT's frequency bins: half its 256-sample window, plus one.
const BINS: usize = 129;

/// Samples added past the window's end by reflection before the STFT.
const REFLECTED: usize = 64;

/// Silero VAD v5 at 16 kHz.
#[derive(Module, Debug)]
pub struct VoiceActivity {
    /// The STFT as a convolution: each bin's real part, then each one's imaginary part.
    stft: Conv1d,
    conv1: Conv1d,
    conv2: Conv1d,
    conv3: Conv1d,
    conv4: Conv1d,
    /// The LSTM cell's step from its input, gates in PyTorch's order (input, forget, cell,
    /// output).
    lstm_input: Linear,
    /// The LSTM cell's step from its state, gates in the same order.
    lstm_hidden: Linear,
    final_conv: Conv1d,
}

impl VoiceActivity {
    /// The model with random weights, to load published weights into.
    pub fn init(device: &Device) -> Self {
        let conv = |from, to, stride| {
            Conv1dConfig::new(from, to, 3)
                .with_stride(stride)
                .with_padding(PaddingConfig1d::Explicit(1, 1))
                .init(device)
        };
        Self {
            stft: Conv1dConfig::new(1, 2 * BINS, 256)
                .with_stride(128)
                .with_bias(false)
                .init(device),
            conv1: conv(BINS, 128, 1),
            conv2: conv(128, 64, 2),
            conv3: conv(64, 64, 2),
            conv4: conv(64, STATE, 1),
            lstm_input: LinearConfig::new(STATE, 4 * STATE).init(device),
            lstm_hidden: LinearConfig::new(STATE, 4 * STATE).init(device),
            final_conv: Conv1dConfig::new(STATE, 1, 1).init(device),
        }
    }

    /// The model from a Burnpack, as Helicon publishes it.
    ///
    /// # Errors
    ///
    /// The file can't be read, or a weight is missing, unknown or the wrong shape.
    pub fn load(burnpack: Vec<u8>, device: &Device) -> Result<Self, Error> {
        let mut model = Self::init(device);
        let mut store = BurnpackStore::from_bytes(Some(Bytes::from_bytes_vec(burnpack)))
            .with_from_adapter(FloatCastAdapter::to(DType::F32));
        let applied = model
            .load_from(&mut store)
            .map_err(|e| Error::Weights(e.to_string()))?;
        if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
            return Err(Error::Weights(applied.to_string()));
        }
        Ok(model)
    }

    /// Writes the model as a Burnpack at full precision: it's small, and 16 bits would move
    /// its probabilities more than it saves.
    ///
    /// # Errors
    ///
    /// The file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(NoParamIds);
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }

    /// One probability of speech for each [`CHUNK`] of `samples` (16 kHz, from -1 to 1); a
    /// last chunk that's short is filled out with silence.
    ///
    /// # Errors
    ///
    /// The probabilities can't be read back from the device.
    pub fn probabilities(&self, samples: &[f32], device: &Device) -> Result<Vec<f32>, Error> {
        let mut state = Tensor::<3>::zeros([2, 1, STATE], device);
        let mut context = vec![0.0_f32; CONTEXT];
        let mut found = Vec::with_capacity(samples.len().div_ceil(CHUNK));
        for chunk in samples.chunks(CHUNK) {
            let mut window = context.clone();
            window.extend_from_slice(chunk);
            window.resize(CONTEXT + CHUNK, 0.0);
            context = window.iter().skip(CHUNK).copied().collect();
            let input =
                Tensor::<2>::from_data(TensorData::new(window, [1, CONTEXT + CHUNK]), device);
            let (probability, next) = self.step(input, state);
            state = next;
            let value = probability
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Output(format!("{e:?}")))?;
            found.extend(value);
        }
        Ok(found)
    }

    /// One step for a batch of recordings: `windows` is each one's chunk with its context
    /// before it (`[batch, CONTEXT + CHUNK]`), `state` the LSTM state after the chunk before
    /// (`[2, batch, 128]`, zeros at the start). Gives each one's probability and the new state.
    pub fn step(&self, windows: Tensor<2>, state: Tensor<3>) -> (Tensor<1>, Tensor<3>) {
        let [batch, samples] = windows.dims();
        let reflected = windows
            .clone()
            .narrow(1, samples - REFLECTED - 1, REFLECTED)
            .flip([1]);
        let padded = Tensor::cat(vec![windows, reflected], 1).unsqueeze_dim::<3>(1);
        let spectrum = self.stft.forward(padded);
        let real = spectrum.clone().narrow(1, 0, BINS);
        let imaginary = spectrum.narrow(1, BINS, BINS);
        let magnitude = (real.powi_scalar(2) + imaginary.powi_scalar(2)).sqrt();

        let x = relu(self.conv1.forward(magnitude));
        let x = relu(self.conv2.forward(x));
        let x = relu(self.conv3.forward(x));
        let x = relu(self.conv4.forward(x));
        let x = x.narrow(2, 0, 1).reshape([batch, STATE]);

        let hidden = state.clone().narrow(0, 0, 1).reshape([batch, STATE]);
        let cell = state.narrow(0, 1, 1).reshape([batch, STATE]);
        let gates = self.lstm_input.forward(x) + self.lstm_hidden.forward(hidden);
        let gate = |at: usize| gates.clone().narrow(1, at * STATE, STATE);
        let (input, forget, candidate, output) = (gate(0), gate(1), gate(2), gate(3));
        let cell = sigmoid(forget) * cell + sigmoid(input) * tanh(candidate);
        let hidden = sigmoid(output) * tanh(cell.clone());
        let next = Tensor::stack::<3>(vec![hidden.clone(), cell], 0);

        let out = sigmoid(self.final_conv.forward(relu(hidden).unsqueeze_dim::<3>(2)));
        let probability = out.mean_dim(2).reshape([batch]);
        (probability, next)
    }
}

#[cfg(test)]
mod tests;
