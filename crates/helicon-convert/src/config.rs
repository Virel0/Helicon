//! The publisher's `config.json`, checked against a preset, so weights are never converted
//! into a model of another shape.

use helicon_models::{Positions, TextEncoderConfig};
use serde_json::Value;

/// Whether the published `config.json` describes the model `preset` is.
///
/// # Errors
///
/// Every field that differs, or the file not being a config.
pub fn matches(preset: &TextEncoderConfig, config_json: &[u8]) -> Result<(), String> {
    let config: Value =
        serde_json::from_slice(config_json).map_err(|e| format!("config.json: {e}"))?;
    let model_type = match preset.positions {
        Positions::Bert => "bert",
        Positions::Roberta => "xlm-roberta",
    };
    let wanted: [(&str, Value); 11] = [
        ("model_type", model_type.into()),
        ("vocab_size", preset.vocab_size.into()),
        ("hidden_size", preset.hidden_size.into()),
        ("num_hidden_layers", preset.layers.into()),
        ("num_attention_heads", preset.heads.into()),
        ("intermediate_size", preset.intermediate_size.into()),
        ("max_position_embeddings", preset.max_positions.into()),
        ("type_vocab_size", preset.type_vocab_size.into()),
        ("layer_norm_eps", preset.layer_norm_eps.into()),
        ("pad_token_id", preset.padding_id.into()),
        ("hidden_act", "gelu".into()),
    ];
    let differ: Vec<String> = wanted
        .iter()
        .filter(|(key, value)| config.get(key) != Some(value))
        .map(|(key, value)| {
            let found = config
                .get(key)
                .map_or("nothing".to_owned(), Value::to_string);
            format!("{key} is {found}, not {value}")
        })
        .collect();
    let absolute = config
        .get("position_embedding_type")
        .is_none_or(|v| v == "absolute");
    match (differ.is_empty(), absolute) {
        (true, true) => Ok(()),
        (_, false) => Err("config.json: positions aren't absolute".to_owned()),
        (false, true) => Err(format!("config.json: {}", differ.join("; "))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRANITE: &str = r#"{"model_type": "xlm-roberta", "vocab_size": 250002,
        "hidden_size": 384, "num_hidden_layers": 6, "num_attention_heads": 12,
        "intermediate_size": 1536, "max_position_embeddings": 514, "type_vocab_size": 2,
        "layer_norm_eps": 1e-12, "pad_token_id": 1, "hidden_act": "gelu",
        "position_embedding_type": "absolute"}"#;

    #[test]
    fn the_published_config_fits_its_preset() {
        let granite = TextEncoderConfig::granite_107m_multilingual();
        assert_eq!(matches(&granite, GRANITE.as_bytes()), Ok(()));
    }

    #[test]
    fn another_shape_is_refused_naming_what_differs() {
        let e5 = TextEncoderConfig::e5_small_multilingual();
        let why = matches(&e5, GRANITE.as_bytes()).unwrap_err();
        assert!(why.contains("model_type"), "{why}");
        assert!(why.contains("num_hidden_layers is 6, not 12"), "{why}");
        let relative = GRANITE.replace("\"absolute\"", "\"relative_key\"");
        let granite = TextEncoderConfig::granite_107m_multilingual();
        assert!(matches(&granite, relative.as_bytes()).is_err());
        assert!(matches(&granite, b"{").is_err());
    }
}
