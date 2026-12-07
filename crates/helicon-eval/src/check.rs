//! Helicon's encoder against the reference implementation, text by text.

use std::path::Path;

use burn::tensor::Device;
use helicon_models::Tokens;

use crate::{cosine, preset, reference};

/// The least a vector may agree with the reference's. Weights stored at 16-bit precision move
/// a vector by about 1e-4; a wrong weight, position or pooling moves it by far more.
const AGREEMENT: f32 = 0.999;

/// Texts of every length and several scripts, as titles and descriptions come.
const TEXTS: [&str; 12] = [
    "Alien",
    "A crew of thieves plans one last job aboard a starship carrying the empire's gold.",
    "Une famille de boulangers à Lyon essaie de sauver la boutique de la grand-mère.",
    "Ein Detektiv kehrt in sein Heimatdorf zurück, als im See eine Leiche gefunden wird.",
    "Una chica descubre que puede hablar con los gatos del barrio y resuelve un misterio.",
    "高校生の主人公が、時間を巻き戻す力に気づき、友人を救おうとする。",
    "Мальчик и его собака отправляются через тайгу, чтобы найти пропавшего отца.",
    "season 2 episode 7",
    "a cozy cooking show where nobody is mean",
    "funny space robots",
    "Documentary following a small orchestra through a year of rehearsals, tours and \
     arguments, with interviews of each player about why they still play together after \
     thirty years and what they would change if they started over today.",
    "",
];

/// Checks `file` against the published weights in `source`, printing each text's agreement.
pub fn run(preset_name: &str, source: &Path, file: &Path) -> Result<(), String> {
    let config = preset(preset_name)?;
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let tokens = Tokens::from_bytes(&read(&source.join("tokenizer.json"))?, config.longest())
        .map_err(|e| e.to_string())?;
    let ids = TEXTS
        .iter()
        .map(|text| tokens.ids(&format!("{}{text}", config.passage_prefix)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;

    let device = Device::flex();
    let ours = config
        .load(read(file)?, &device)
        .map_err(|e| e.to_string())?
        .encode(&ids, &device)
        .map_err(|e| e.to_string())?;
    let theirs = reference::encode(&config, source, &ids)?;

    let mut worst = f32::INFINITY;
    for ((text, a), b) in TEXTS.iter().zip(&ours).zip(&theirs) {
        let agreement = cosine(a, b);
        worst = worst.min(agreement);
        let shown: String = text.chars().take(48).collect();
        println!("{agreement:.6}  {shown}");
    }
    if ours.len() != TEXTS.len() || theirs.len() != TEXTS.len() {
        return Err("a text got no vector".to_owned());
    }
    if worst < AGREEMENT {
        return Err(format!(
            "{preset_name}: the worst agreement is {worst:.6}, under {AGREEMENT}"
        ));
    }
    println!("{preset_name}: every vector agrees with the reference to at least {worst:.6}");
    Ok(())
}
