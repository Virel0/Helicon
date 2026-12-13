//! The publisher's `config.json`, checked against a preset, so weights are never converted
//! into a model of another shape.

use helicon_models::speech::{CodecConfig, SpeakerConfig};
use helicon_models::{
    LanguageModelConfig, Positions, SpeechConfig, TextEncoderConfig, TranslatorConfig,
    WhisperConfig,
};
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
    let differ = differing(&config, &wanted);
    let absolute = config
        .get("position_embedding_type")
        .is_none_or(|v| v == "absolute");
    match (differ.is_empty(), absolute) {
        (true, true) => Ok(()),
        (_, false) => Err("config.json: positions aren't absolute".to_owned()),
        (false, true) => Err(format!("config.json: {}", differ.join("; "))),
    }
}

/// Whether the published `config.json` describes the Whisper model `preset` is.
///
/// # Errors
///
/// Every field that differs, or the file not being a config.
pub fn whisper_matches(preset: &WhisperConfig, config_json: &[u8]) -> Result<(), String> {
    let config: Value =
        serde_json::from_slice(config_json).map_err(|e| format!("config.json: {e}"))?;
    let wanted: [(&str, Value); 13] = [
        ("model_type", "whisper".into()),
        ("num_mel_bins", preset.mel_bands.into()),
        ("d_model", preset.width.into()),
        ("encoder_attention_heads", preset.heads.into()),
        ("decoder_attention_heads", preset.heads.into()),
        ("encoder_layers", preset.encoder_layers.into()),
        ("decoder_layers", preset.decoder_layers.into()),
        ("encoder_ffn_dim", preset.feed_forward.into()),
        ("decoder_ffn_dim", preset.feed_forward.into()),
        ("vocab_size", preset.vocab_size.into()),
        ("max_source_positions", preset.audio_positions.into()),
        ("max_target_positions", preset.text_positions.into()),
        ("activation_function", "gelu".into()),
    ];
    let differ = differing(&config, &wanted);
    if config.get("scale_embedding") == Some(&Value::Bool(true)) {
        return Err("config.json: embeddings are scaled".to_owned());
    }
    if differ.is_empty() {
        Ok(())
    } else {
        Err(format!("config.json: {}", differ.join("; ")))
    }
}

/// The OPUS-MT model the published `config.json` describes, its vocabulary's size read from
/// it, when it's one Helicon's [`TranslatorConfig::opus_mt`] can load.
///
/// # Errors
///
/// Every field that differs, or the file not being a config.
pub fn opus_mt(config_json: &[u8]) -> Result<TranslatorConfig, String> {
    let config: Value =
        serde_json::from_slice(config_json).map_err(|e| format!("config.json: {e}"))?;
    let vocab_size = config
        .get("vocab_size")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("config.json: no vocab_size")?;
    let preset = TranslatorConfig::opus_mt(vocab_size);
    let wanted: [(&str, Value); 21] = [
        ("model_type", "marian".into()),
        ("d_model", preset.width.into()),
        ("encoder_attention_heads", preset.heads.into()),
        ("decoder_attention_heads", preset.heads.into()),
        ("encoder_layers", preset.encoder_layers.into()),
        ("decoder_layers", preset.decoder_layers.into()),
        ("encoder_ffn_dim", preset.feed_forward.into()),
        ("decoder_ffn_dim", preset.feed_forward.into()),
        ("decoder_vocab_size", preset.vocab_size.into()),
        ("max_position_embeddings", preset.positions.into()),
        ("pad_token_id", preset.pad.into()),
        ("decoder_start_token_id", preset.pad.into()),
        ("eos_token_id", preset.end.into()),
        ("activation_function", "swish".into()),
        ("scale_embedding", true.into()),
        ("normalize_before", false.into()),
        ("normalize_embedding", false.into()),
        ("static_position_embeddings", true.into()),
        ("share_encoder_decoder_embeddings", true.into()),
        ("add_final_layer_norm", false.into()),
        ("add_bias_logits", false.into()),
    ];
    let differ = differing(&config, &wanted);
    if differ.is_empty() {
        Ok(preset)
    } else {
        Err(format!("config.json: {}", differ.join("; ")))
    }
}

/// m2m100 418M's preset, if the published `config.json` describes the same model.
///
/// # Errors
///
/// Every field that differs, or the file not being a config.
pub fn m2m100_418m(config_json: &[u8]) -> Result<TranslatorConfig, String> {
    let config: Value =
        serde_json::from_slice(config_json).map_err(|e| format!("config.json: {e}"))?;
    let preset = TranslatorConfig::m2m100_418m();
    let wanted: [(&str, Value); 16] = [
        ("model_type", "m2m_100".into()),
        ("d_model", preset.width.into()),
        ("encoder_attention_heads", preset.heads.into()),
        ("decoder_attention_heads", preset.heads.into()),
        ("encoder_layers", preset.encoder_layers.into()),
        ("decoder_layers", preset.decoder_layers.into()),
        ("encoder_ffn_dim", preset.feed_forward.into()),
        ("decoder_ffn_dim", preset.feed_forward.into()),
        ("vocab_size", preset.vocab_size.into()),
        ("max_position_embeddings", preset.positions.into()),
        ("pad_token_id", preset.pad.into()),
        ("decoder_start_token_id", preset.end.into()),
        ("eos_token_id", preset.end.into()),
        ("activation_function", "relu".into()),
        ("scale_embedding", true.into()),
        ("is_encoder_decoder", true.into()),
    ];
    let differ = differing(&config, &wanted);
    if differ.is_empty() {
        Ok(preset)
    } else {
        Err(format!("config.json: {}", differ.join("; ")))
    }
}

/// Qwen3 0.6B's preset, if the published `config.json` describes the same model.
///
/// # Errors
///
/// Every field that differs, or the file not being a config.
pub fn qwen3_0_6b(config_json: &[u8]) -> Result<LanguageModelConfig, String> {
    let config: Value =
        serde_json::from_slice(config_json).map_err(|e| format!("config.json: {e}"))?;
    let preset = LanguageModelConfig::qwen3_0_6b();
    let wanted: [(&str, Value); 17] = [
        ("model_type", "qwen3".into()),
        ("vocab_size", preset.vocab_size.into()),
        ("hidden_size", preset.width.into()),
        ("num_hidden_layers", preset.layers.into()),
        ("num_attention_heads", preset.heads.into()),
        ("num_key_value_heads", preset.kv_heads.into()),
        ("head_dim", preset.head_width.into()),
        ("intermediate_size", preset.feed_forward.into()),
        ("rope_theta", 1_000_000.into()),
        ("rms_norm_eps", preset.norm_epsilon.into()),
        ("max_position_embeddings", preset.positions.into()),
        ("hidden_act", "silu".into()),
        ("attention_bias", false.into()),
        ("tie_word_embeddings", true.into()),
        ("use_sliding_window", false.into()),
        ("rope_scaling", Value::Null),
        ("torch_dtype", "bfloat16".into()),
    ];
    let differ = differing(&config, &wanted);
    if differ.is_empty() {
        Ok(preset)
    } else {
        Err(format!("config.json: {}", differ.join("; ")))
    }
}

/// Whether the published `config.json` describes Qwen3-TTS 12 Hz 1.7B Base: the talker, the
/// code predictor and the ids around a line, as Helicon's preset has them. The talker's
/// rotary positions are published as three interleaved sections (`mrope`); text and codec
/// tokens give all three the same position, which turns them into the plain rotary positions
/// Helicon uses, so the sections are checked as published.
///
/// # Errors
///
/// Every field that differs, or the file not being a config.
pub fn qwen3_tts_1_7b(config_json: &[u8]) -> Result<SpeechConfig, String> {
    let config: Value =
        serde_json::from_slice(config_json).map_err(|e| format!("config.json: {e}"))?;
    let preset = SpeechConfig::qwen3_tts_1_7b();
    let s = &preset.specials;
    let top: [(&str, Value); 6] = [
        ("model_type", "qwen3_tts".into()),
        ("tts_model_type", "base".into()),
        ("tts_model_size", "1b7".into()),
        ("tts_pad_token_id", s.text_pad.into()),
        ("tts_bos_token_id", s.text_start.into()),
        ("tts_eos_token_id", s.text_end.into()),
    ];
    let t = &preset.talker;
    let talker: [(&str, Value); 23] = [
        ("hidden_size", t.width.into()),
        ("num_hidden_layers", t.layers.into()),
        ("num_attention_heads", t.heads.into()),
        ("num_key_value_heads", t.kv_heads.into()),
        ("head_dim", t.head_width.into()),
        ("intermediate_size", t.feed_forward.into()),
        ("vocab_size", preset.codec_vocab.into()),
        ("text_vocab_size", preset.text_vocab.into()),
        ("text_hidden_size", preset.text_width.into()),
        ("num_code_groups", helicon_models::speech::GROUPS.into()),
        ("rope_theta", 1_000_000.into()),
        ("rms_norm_eps", preset.norm_epsilon.into()),
        ("hidden_act", "silu".into()),
        ("attention_bias", false.into()),
        ("use_sliding_window", false.into()),
        (
            "rope_scaling",
            serde_json::json!({"interleaved": true, "mrope_section": [24, 20, 20],
                "rope_type": "default", "type": "default"}),
        ),
        ("codec_pad_id", s.codec_pad.into()),
        ("codec_bos_id", s.codec_start.into()),
        ("codec_eos_token_id", s.codec_end.into()),
        ("codec_nothink_id", s.no_thinking.into()),
        ("codec_think_bos_id", s.thinking_start.into()),
        ("codec_think_eos_id", s.thinking_end.into()),
        ("spk_id", serde_json::json!({})),
    ];
    let p = &preset.predictor;
    let predictor: [(&str, Value); 12] = [
        ("hidden_size", p.width.into()),
        ("num_hidden_layers", p.layers.into()),
        ("num_attention_heads", p.heads.into()),
        ("num_key_value_heads", p.kv_heads.into()),
        ("head_dim", p.head_width.into()),
        ("intermediate_size", p.feed_forward.into()),
        ("vocab_size", preset.code_vocab.into()),
        ("num_code_groups", helicon_models::speech::GROUPS.into()),
        ("rope_theta", 1_000_000.into()),
        ("rms_norm_eps", preset.norm_epsilon.into()),
        ("hidden_act", "silu".into()),
        ("rope_scaling", Value::Null),
    ];
    let empty = Value::Null;
    let talker_config = config.get("talker_config").unwrap_or(&empty);
    let predictor_config = talker_config.get("code_predictor_config").unwrap_or(&empty);
    let mut differ = differing(&config, &top);
    differ.extend(
        differing(talker_config, &talker)
            .into_iter()
            .map(|d| format!("talker_config.{d}")),
    );
    differ.extend(
        differing(predictor_config, &predictor)
            .into_iter()
            .map(|d| format!("code_predictor_config.{d}")),
    );
    if differ.is_empty() {
        Ok(preset)
    } else {
        Err(format!("config.json: {}", differ.join("; ")))
    }
}

/// The speaker encoder of the published Qwen3-TTS 12 Hz 1.7B Base, from its `config.json`.
/// The publisher's config gives only the vector's width and the sample rate; every other
/// field it may give must be the publisher's code's default, which the preset is.
///
/// # Errors
///
/// Every field that differs, or the file not being a config.
pub fn qwen3_tts_speaker_encoder(config_json: &[u8]) -> Result<SpeakerConfig, String> {
    let config: Value =
        serde_json::from_slice(config_json).map_err(|e| format!("config.json: {e}"))?;
    let preset = SpeakerConfig::qwen3_tts_1_7b();
    let given: [(&str, Value); 2] = [
        ("enc_dim", preset.width.into()),
        ("sample_rate", 24_000.into()),
    ];
    let mut kernels = vec![preset.first_kernel];
    let mut dilations = vec![1];
    for &(kernel, dilation) in &preset.blocks {
        kernels.push(kernel);
        dilations.push(dilation);
    }
    kernels.push(1);
    dilations.push(1);
    let mut channels = vec![preset.channels; preset.blocks.len() + 1];
    channels.push(preset.channels * preset.blocks.len());
    let defaults: [(&str, Value); 7] = [
        ("mel_dim", preset.bands.into()),
        ("enc_channels", channels.into()),
        ("enc_kernel_sizes", kernels.into()),
        ("enc_dilations", dilations.into()),
        ("enc_attention_channels", preset.attention.into()),
        ("enc_res2net_scale", preset.scale.into()),
        ("enc_se_channels", preset.squeeze.into()),
    ];
    let empty = Value::Null;
    let encoder = config.get("speaker_encoder_config").unwrap_or(&empty);
    let mut differ = differing(encoder, &given);
    let present: Vec<(&str, Value)> = defaults
        .into_iter()
        .filter(|(key, _)| encoder.get(key).is_some())
        .collect();
    differ.extend(differing(encoder, &present));
    if differ.is_empty() {
        Ok(preset)
    } else {
        Err(format!(
            "config.json: speaker_encoder_config.{}",
            differ.join("; speaker_encoder_config.")
        ))
    }
}

/// Whether the published `generation_config.json` gives each of `languages` the token Helicon
/// expects: `first` for the first, one more for each after it.
///
/// # Errors
///
/// Every language whose token differs, or the file not being a config.
pub fn languages_match(
    generation_json: &[u8],
    languages: &[&str],
    first: u32,
) -> Result<(), String> {
    let config: Value = serde_json::from_slice(generation_json)
        .map_err(|e| format!("generation_config.json: {e}"))?;
    let published = config
        .get("lang_to_id")
        .and_then(Value::as_object)
        .ok_or("generation_config.json: no lang_to_id")?;
    let differ: Vec<String> = languages
        .iter()
        .zip(u64::from(first)..)
        .filter(|(code, id)| {
            published
                .get(&format!("<|{code}|>"))
                .and_then(Value::as_u64)
                != Some(*id)
        })
        .map(|(code, id)| format!("{code} isn't token {id}"))
        .collect();
    if published.len() != languages.len() {
        return Err(format!(
            "generation_config.json: {} languages, not {}",
            published.len(),
            languages.len()
        ));
    }
    if differ.is_empty() {
        Ok(())
    } else {
        Err(format!("generation_config.json: {}", differ.join("; ")))
    }
}

/// Each of `wanted` that `config` gives otherwise, said as it differs.
/// Whether the published `generation_config.json` leaves out the same text tokens as
/// `non_speech`: those below `end`, as every special token from `end` on is left out anyway.
///
/// # Errors
///
/// The tokens that differ, or the file not being a config.
pub fn non_speech_match(
    generation_json: &[u8],
    non_speech: &[u32],
    end: u32,
) -> Result<(), String> {
    let config: Value = serde_json::from_slice(generation_json)
        .map_err(|e| format!("generation_config.json: {e}"))?;
    let published: Vec<u64> = config
        .get("suppress_tokens")
        .and_then(Value::as_array)
        .ok_or("generation_config.json: no suppress_tokens")?
        .iter()
        .filter_map(Value::as_u64)
        .filter(|&t| t < u64::from(end))
        .collect();
    let ours: Vec<u64> = non_speech
        .iter()
        .map(|&t| u64::from(t))
        .filter(|&t| t < u64::from(end))
        .collect();
    if published == ours {
        Ok(())
    } else {
        Err(format!(
            "generation_config.json: suppress_tokens below {end} aren't Helicon's non-speech tokens"
        ))
    }
}

/// Whether the published speech tokenizer's `config.json` describes Qwen3-TTS 12 Hz's codec,
/// with the talker reading its first sixteen codebooks.
///
/// # Errors
///
/// Every field that differs, or the file not being a config.
pub fn qwen3_tts_codec_encoder(config_json: &[u8]) -> Result<CodecConfig, String> {
    let config: Value =
        serde_json::from_slice(config_json).map_err(|e| format!("config.json: {e}"))?;
    let preset = CodecConfig::qwen3_tts_12hz();
    let ratios: Vec<usize> = preset.strides.iter().rev().copied().collect();
    let top: [(&str, Value); 3] = [
        ("encoder_valid_num_quantizers", preset.codebooks.into()),
        ("input_sample_rate", 24_000.into()),
        ("encode_downsample_rate", preset.hop().into()),
    ];
    let wanted: [(&str, Value); 25] = [
        ("audio_channels", 1.into()),
        ("sampling_rate", 24_000.into()),
        ("num_filters", preset.filters.into()),
        ("kernel_size", preset.kernel.into()),
        ("upsampling_ratios", ratios.into()),
        ("num_residual_layers", 1.into()),
        ("residual_kernel_size", preset.residual_kernel.into()),
        ("compress", preset.compress.into()),
        ("use_conv_shortcut", false.into()),
        ("last_kernel_size", preset.last_kernel.into()),
        ("use_causal_conv", true.into()),
        ("pad_mode", "constant".into()),
        ("hidden_size", preset.width.into()),
        ("num_hidden_layers", preset.layers.into()),
        ("num_attention_heads", preset.heads.into()),
        ("num_key_value_heads", preset.heads.into()),
        ("head_dim", (preset.width / preset.heads).into()),
        ("intermediate_size", preset.feed_forward.into()),
        ("hidden_act", "gelu".into()),
        ("attention_bias", false.into()),
        ("rope_theta", preset.rope_theta.into()),
        ("norm_eps", preset.norm_epsilon.into()),
        ("codebook_size", preset.entries.into()),
        ("codebook_dim", preset.entry_width.into()),
        ("num_semantic_quantizers", 1.into()),
    ];
    let empty = Value::Null;
    let encoder = config.get("encoder_config").unwrap_or(&empty);
    let mut differ = differing(&config, &top);
    differ.extend(
        differing(encoder, &wanted)
            .into_iter()
            .map(|d| format!("encoder_config.{d}")),
    );
    // At least the codebooks the talker reads, at the width they're projected to.
    let quantizers = encoder.get("num_quantizers").and_then(Value::as_u64);
    if quantizers.is_none_or(|q| q < preset.codebooks as u64) {
        differ.push(format!(
            "encoder_config.num_quantizers is {quantizers:?}, fewer than {}",
            preset.codebooks
        ));
    }
    if encoder.get("vector_quantization_hidden_dimension") != Some(&preset.entry_width.into()) {
        differ.push(format!(
            "encoder_config.vector_quantization_hidden_dimension isn't {}",
            preset.entry_width
        ));
    }
    if differ.is_empty() {
        Ok(preset)
    } else {
        Err(format!("config.json: {}", differ.join("; ")))
    }
}

fn differing(config: &Value, wanted: &[(&str, Value)]) -> Vec<String> {
    wanted
        .iter()
        .filter(|(key, value)| config.get(key) != Some(value))
        .map(|(key, value)| {
            let found = config
                .get(key)
                .map_or("nothing".to_owned(), Value::to_string);
            format!("{key} is {found}, not {value}")
        })
        .collect()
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
    fn whisper_tinys_config_fits_and_another_doesnt() {
        let tiny = WhisperConfig::tiny();
        let published = r#"{"model_type": "whisper", "num_mel_bins": 80, "d_model": 384,
            "encoder_attention_heads": 6, "decoder_attention_heads": 6, "encoder_layers": 4,
            "decoder_layers": 4, "encoder_ffn_dim": 1536, "decoder_ffn_dim": 1536,
            "vocab_size": 51865, "max_source_positions": 1500, "max_target_positions": 448,
            "activation_function": "gelu", "scale_embedding": false}"#;
        assert_eq!(whisper_matches(&tiny, published.as_bytes()), Ok(()));
        let base = published.replace("\"d_model\": 384", "\"d_model\": 512");
        let why = whisper_matches(&tiny, base.as_bytes()).unwrap_err();
        assert!(why.contains("d_model is 512, not 384"), "{why}");
        let scaled = published.replace("false", "true");
        assert!(whisper_matches(&tiny, scaled.as_bytes()).is_err());
    }

    #[test]
    fn qwen3s_config_fits_and_another_doesnt() {
        let published = r#"{"model_type": "qwen3", "vocab_size": 151936, "hidden_size": 1024,
            "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8,
            "head_dim": 128, "intermediate_size": 3072, "rope_theta": 1000000,
            "rms_norm_eps": 1e-06, "max_position_embeddings": 40960, "hidden_act": "silu",
            "attention_bias": false, "tie_word_embeddings": true, "use_sliding_window": false,
            "rope_scaling": null, "torch_dtype": "bfloat16"}"#;
        assert_eq!(
            qwen3_0_6b(published.as_bytes()),
            Ok(LanguageModelConfig::qwen3_0_6b())
        );
        let larger = published.replace("\"num_hidden_layers\": 28", "\"num_hidden_layers\": 36");
        assert!(qwen3_0_6b(larger.as_bytes()).is_err());
        let scaled = published.replace(
            "\"rope_scaling\": null",
            "\"rope_scaling\": {\"type\": \"yarn\"}",
        );
        assert!(qwen3_0_6b(scaled.as_bytes()).is_err());
    }

    #[test]
    fn language_tokens_must_be_the_ones_expected() {
        let good = r#"{"lang_to_id": {"<|en|>": 50259, "<|zh|>": 50260}}"#;
        assert_eq!(
            languages_match(good.as_bytes(), &["en", "zh"], 50_259),
            Ok(())
        );
        let swapped = r#"{"lang_to_id": {"<|en|>": 50260, "<|zh|>": 50259}}"#;
        let why = languages_match(swapped.as_bytes(), &["en", "zh"], 50_259).unwrap_err();
        assert!(why.contains("en isn't token 50259"), "{why}");
        let more = r#"{"lang_to_id": {"<|en|>": 50259, "<|zh|>": 50260, "<|de|>": 50261}}"#;
        assert!(languages_match(more.as_bytes(), &["en", "zh"], 50_259).is_err());
        assert!(languages_match(b"{}", &["en"], 50_259).is_err());
    }

    #[test]
    fn non_speech_tokens_must_be_the_ones_expected_below_the_end() {
        // Special tokens from the end on may differ: large-v3's task tokens sit one later.
        let good = r#"{"suppress_tokens": [1, 2, 50258, 50359]}"#;
        assert_eq!(
            non_speech_match(good.as_bytes(), &[1, 2, 50358], 50_257),
            Ok(())
        );
        let other = r#"{"suppress_tokens": [1, 3, 50258]}"#;
        assert!(non_speech_match(other.as_bytes(), &[1, 2], 50_257).is_err());
        let fewer = r#"{"suppress_tokens": [1]}"#;
        assert!(non_speech_match(fewer.as_bytes(), &[1, 2], 50_257).is_err());
        assert!(non_speech_match(b"{}", &[1], 50_257).is_err());
    }

    #[test]
    fn an_opus_mt_config_gives_its_vocabulary_and_others_are_refused() {
        let good = r#"{"model_type": "marian", "d_model": 512, "encoder_attention_heads": 8,
            "decoder_attention_heads": 8, "encoder_layers": 6, "decoder_layers": 6,
            "encoder_ffn_dim": 2048, "decoder_ffn_dim": 2048, "vocab_size": 100,
            "decoder_vocab_size": 100, "max_position_embeddings": 512, "pad_token_id": 99,
            "decoder_start_token_id": 99, "eos_token_id": 0, "activation_function": "swish",
            "scale_embedding": true, "normalize_before": false, "normalize_embedding": false,
            "static_position_embeddings": true, "share_encoder_decoder_embeddings": true,
            "add_final_layer_norm": false, "add_bias_logits": false}"#;
        assert_eq!(opus_mt(good.as_bytes()), Ok(TranslatorConfig::opus_mt(100)));
        let big = good.replace("\"d_model\": 512", "\"d_model\": 1024");
        let why = opus_mt(big.as_bytes()).unwrap_err();
        assert!(why.contains("d_model is 1024, not 512"), "{why}");
        let pre_norm = good.replace("\"normalize_before\": false", "\"normalize_before\": true");
        assert!(opus_mt(pre_norm.as_bytes()).is_err());
        let other_pad = good.replace("\"pad_token_id\": 99", "\"pad_token_id\": 98");
        assert!(opus_mt(other_pad.as_bytes()).is_err());
        assert!(opus_mt(b"{}").is_err());
    }

    /// The fields Helicon checks in Qwen3-TTS 12 Hz 1.7B Base's `config.json`, as published.
    const QWEN3_TTS: &str = r#"{"model_type": "qwen3_tts", "tts_model_type": "base",
        "tts_model_size": "1b7", "tts_pad_token_id": 151671, "tts_bos_token_id": 151672,
        "tts_eos_token_id": 151673, "talker_config": {"hidden_size": 2048,
        "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8,
        "head_dim": 128, "intermediate_size": 6144, "vocab_size": 3072,
        "text_vocab_size": 151936, "text_hidden_size": 2048, "num_code_groups": 16,
        "rope_theta": 1000000, "rms_norm_eps": 1e-06, "hidden_act": "silu",
        "attention_bias": false, "use_sliding_window": false, "rope_scaling":
        {"interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default",
        "type": "default"}, "codec_pad_id": 2148, "codec_bos_id": 2149,
        "codec_eos_token_id": 2150, "codec_nothink_id": 2155, "codec_think_bos_id": 2156,
        "codec_think_eos_id": 2157, "spk_id": {}, "code_predictor_config": {
        "hidden_size": 1024, "num_hidden_layers": 5, "num_attention_heads": 16,
        "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 3072,
        "vocab_size": 2048, "num_code_groups": 16, "rope_theta": 1000000,
        "rms_norm_eps": 1e-06, "hidden_act": "silu", "rope_scaling": null}}}"#;

    #[test]
    fn qwen3_tts_fits_and_a_trained_voice_or_another_size_doesnt() {
        assert_eq!(
            qwen3_tts_1_7b(QWEN3_TTS.as_bytes()),
            Ok(SpeechConfig::qwen3_tts_1_7b())
        );
        let voice = QWEN3_TTS.replace("\"base\"", "\"custom_voice\"");
        let why = qwen3_tts_1_7b(voice.as_bytes()).unwrap_err();
        assert!(why.contains("tts_model_type"), "{why}");
        let small = QWEN3_TTS.replace("\"hidden_size\": 2048", "\"hidden_size\": 1024");
        let why = qwen3_tts_1_7b(small.as_bytes()).unwrap_err();
        assert!(why.contains("talker_config.hidden_size"), "{why}");
        let deep = QWEN3_TTS.replace("\"num_hidden_layers\": 5", "\"num_hidden_layers\": 6");
        let why = qwen3_tts_1_7b(deep.as_bytes()).unwrap_err();
        assert!(
            why.contains("code_predictor_config.num_hidden_layers"),
            "{why}"
        );
        let plain = QWEN3_TTS.replace("\"interleaved\": true", "\"interleaved\": false");
        assert!(qwen3_tts_1_7b(plain.as_bytes()).is_err());
        assert!(qwen3_tts_1_7b(b"{}").is_err());
    }

    /// The speech tokenizer's config as published, without its decoder's.
    const CODEC: &str = r#"{"encoder_valid_num_quantizers": 16, "input_sample_rate": 24000,
        "encode_downsample_rate": 1920, "encoder_config": {"audio_channels": 1,
        "sampling_rate": 24000, "num_filters": 64, "kernel_size": 7,
        "upsampling_ratios": [8, 6, 5, 4], "num_residual_layers": 1,
        "residual_kernel_size": 3, "compress": 2, "use_conv_shortcut": false,
        "last_kernel_size": 3, "use_causal_conv": true, "pad_mode": "constant",
        "hidden_size": 512, "num_hidden_layers": 8, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 64, "intermediate_size": 2048,
        "hidden_act": "gelu", "attention_bias": false, "rope_theta": 10000.0,
        "norm_eps": 1e-05, "codebook_size": 2048, "codebook_dim": 256,
        "num_semantic_quantizers": 1, "num_quantizers": 32,
        "vector_quantization_hidden_dimension": 256}}"#;

    #[test]
    fn the_codec_encoder_fits_and_another_shape_doesnt() {
        let published = CODEC.to_owned();
        assert!(qwen3_tts_codec_encoder(published.as_bytes()).is_ok());
        let narrow = published.replace("\"hidden_size\": 512", "\"hidden_size\": 256");
        let why = qwen3_tts_codec_encoder(narrow.as_bytes()).unwrap_err();
        assert!(why.contains("encoder_config.hidden_size"), "{why}");
        let fewer = published.replace(
            "\"encoder_valid_num_quantizers\": 16",
            "\"encoder_valid_num_quantizers\": 8",
        );
        let why = qwen3_tts_codec_encoder(fewer.as_bytes()).unwrap_err();
        assert!(why.contains("encoder_valid_num_quantizers"), "{why}");
        assert!(qwen3_tts_codec_encoder(b"{}").is_err());
    }

    #[test]
    fn the_speaker_encoder_fits_and_another_shape_doesnt() {
        let published = r#"{"speaker_encoder_config": {"enc_dim": 2048, "sample_rate": 24000}}"#;
        assert_eq!(
            qwen3_tts_speaker_encoder(published.as_bytes()),
            Ok(SpeakerConfig::qwen3_tts_1_7b())
        );
        let spelled = r#"{"speaker_encoder_config": {"enc_dim": 2048, "sample_rate": 24000,
            "mel_dim": 128, "enc_channels": [512, 512, 512, 512, 1536],
            "enc_kernel_sizes": [5, 3, 3, 3, 1], "enc_dilations": [1, 2, 3, 4, 1],
            "enc_attention_channels": 128, "enc_res2net_scale": 8, "enc_se_channels": 128}}"#;
        assert!(qwen3_tts_speaker_encoder(spelled.as_bytes()).is_ok());
        let narrow = published.replace("2048", "1024");
        let why = qwen3_tts_speaker_encoder(narrow.as_bytes()).unwrap_err();
        assert!(why.contains("speaker_encoder_config.enc_dim"), "{why}");
        let other = spelled.replace("[1, 2, 3, 4, 1]", "[1, 2, 2, 2, 1]");
        let why = qwen3_tts_speaker_encoder(other.as_bytes()).unwrap_err();
        assert!(why.contains("enc_dilations"), "{why}");
        assert!(qwen3_tts_speaker_encoder(b"{}").is_err());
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
