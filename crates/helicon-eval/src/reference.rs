//! The reference: Hugging Face's Rust implementation of the same models (candle), loaded from
//! the publisher's files as they are, one text at a time so no padding is involved.

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{bert, xlm_roberta};
use helicon_models::{Pooling, Positions, TextEncoderConfig};

/// The reference model, either layout.
enum Model {
    Bert(bert::BertModel),
    Roberta(xlm_roberta::XLMRobertaModel),
}

/// One unit vector per text, pooled as `config` says.
pub fn encode(
    config: &TextEncoderConfig,
    source: &Path,
    texts: &[Vec<u32>],
) -> Result<Vec<Vec<f32>>, String> {
    let fail = |e: candle_core::Error| format!("the reference failed: {e}");
    let device = Device::Cpu;
    let json = std::fs::read(source.join("config.json")).map_err(|e| e.to_string())?;
    let weights =
        candle_core::safetensors::load(source.join("model.safetensors"), &device).map_err(fail)?;
    let vb = VarBuilder::from_tensors(weights, DType::F32, &device);
    let model = match config.positions {
        Positions::Bert => {
            let cfg: bert::Config = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
            Model::Bert(bert::BertModel::load(vb, &cfg).map_err(fail)?)
        }
        Positions::Roberta => {
            let cfg: xlm_roberta::Config =
                serde_json::from_slice(&json).map_err(|e| e.to_string())?;
            Model::Roberta(xlm_roberta::XLMRobertaModel::new(&cfg, vb).map_err(fail)?)
        }
    };
    texts
        .iter()
        .map(|ids| one(&model, config.pooling, ids, &device).map_err(fail))
        .collect()
}

/// The vector of one text.
fn one(
    model: &Model,
    pooling: Pooling,
    ids: &[u32],
    device: &Device,
) -> candle_core::Result<Vec<f32>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let ids = Tensor::new(ids, device)?.unsqueeze(0)?;
    let types = ids.zeros_like()?;
    let mask = ids.ones_like()?;
    let hidden = match model {
        Model::Bert(m) => m.forward(&ids, &types, Some(&mask))?,
        Model::Roberta(m) => m.forward(&ids, &mask, &types, None, None, None)?,
    };
    let pooled = match pooling {
        Pooling::Cls => hidden.get(0)?.get(0)?,
        Pooling::Mean => hidden.get(0)?.mean(0)?,
    };
    let length = pooled.sqr()?.sum_all()?.sqrt()?;
    pooled.broadcast_div(&length)?.to_vec1::<f32>()
}
