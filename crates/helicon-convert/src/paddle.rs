//! PaddlePaddle's inference files: the graph, `inference.json` (PaddlePaddle's PIR program as
//! JSON), and the weights, `inference.pdiparams`. The weights file holds every parameter one
//! after another in the order of their names, without the names; the graph names them, gives
//! their shapes, and says where each is first used. Helicon's model declares its weights in the
//! order the graph first uses them, so they're matched one to one in that order, and every
//! shape must agree.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use burn::tensor::TensorData;
use burn_store::ModuleSnapshot;
use serde_json::Value;

/// PaddlePaddle's number for 32-bit floats in a tensor's description.
const FLOAT32: u64 = 5;

/// A model's parameters as the graph first uses them.
pub struct Weights {
    /// Each parameter's name, shape and values, in the order the graph first uses them.
    pub parameters: Vec<(String, Vec<usize>, Vec<f32>)>,
}

/// Reads `inference.json` and `inference.pdiparams` from `source`.
///
/// # Errors
///
/// A file can't be read, isn't what PaddlePaddle writes, or holds other parameters than the
/// graph names.
pub fn read(source: &Path) -> Result<Weights, String> {
    let graph_path = source.join("inference.json");
    let graph = std::fs::read(&graph_path)
        .map_err(|e| format!("{} can't be read: {e}", graph_path.display()))?;
    let graph: Value =
        serde_json::from_slice(&graph).map_err(|e| format!("{}: {e}", graph_path.display()))?;
    let (shapes, order) = first_uses(&graph)?;
    let weights_path = source.join("inference.pdiparams");
    let bytes = std::fs::read(&weights_path)
        .map_err(|e| format!("{} can't be read: {e}", weights_path.display()))?;
    let mut sorted: Vec<&String> = shapes.keys().collect();
    sorted.sort();
    let mut reader = Reader {
        bytes: &bytes,
        at: 0,
    };
    let mut values = HashMap::new();
    for name in sorted {
        let (shape, data) = reader
            .tensor()
            .map_err(|e| format!("{}: {name}: {e}", weights_path.display()))?;
        if shapes.get(name) != Some(&shape) {
            return Err(format!(
                "{}: {name} is {shape:?} in the weights but {:?} in the graph",
                weights_path.display(),
                shapes.get(name)
            ));
        }
        values.insert(name.clone(), (shape, data));
    }
    if reader.at != bytes.len() {
        return Err(format!(
            "{}: {} bytes are left over after the graph's parameters",
            weights_path.display(),
            bytes.len() - reader.at
        ));
    }
    let parameters = order
        .into_iter()
        .filter_map(|name| {
            values
                .remove(&name)
                .map(|(shape, data)| (name, shape, data))
        })
        .collect::<Vec<_>>();
    if !values.is_empty() {
        let mut unused: Vec<String> = values.into_keys().collect();
        unused.sort();
        return Err(format!("the graph never uses {unused:?}"));
    }
    Ok(Weights { parameters })
}

/// Each parameter's shape, by name.
type Shapes = HashMap<String, Vec<usize>>;

/// The shape of every parameter the graph declares, and their names in the order the graph
/// first uses them: a parameter only reshaped (a bias, made ready to add) counts as used where
/// the reshaped tensor is, and a batch norm's are taken in the order Burn keeps them.
fn first_uses(graph: &Value) -> Result<(Shapes, Vec<String>), String> {
    let ops = graph
        .pointer("/program/regions/0/blocks/0/ops")
        .and_then(Value::as_array)
        .ok_or("inference.json isn't a PaddlePaddle program")?;
    let mut shapes = HashMap::new();
    // The values that are a parameter, or a parameter reshaped.
    let mut parameter_of: HashMap<u64, String> = HashMap::new();
    let mut seen = HashSet::new();
    let mut order = Vec::new();
    for op in ops {
        let kind = op.get("#").and_then(Value::as_str).unwrap_or_default();
        let outputs = values_of(op.get("O"));
        if kind == "p" {
            let name = op
                .pointer("/A/3")
                .and_then(Value::as_str)
                .ok_or("a parameter has no name")?;
            let shape = op
                .pointer("/O/TT/D/1")
                .and_then(Value::as_array)
                .ok_or(format!("{name} has no shape"))?
                .iter()
                .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
                .collect::<Option<Vec<usize>>>()
                .ok_or(format!("{name}'s shape isn't fixed"))?;
            let id = outputs
                .first()
                .copied()
                .ok_or(format!("{name} has no value"))?;
            shapes.insert(name.to_owned(), shape);
            parameter_of.insert(id, name.to_owned());
            continue;
        }
        let inputs = values_of(op.get("I"));
        if kind.ends_with(".reshape")
            && let (Some(input), Some(output)) = (inputs.first(), outputs.first())
            && let Some(name) = parameter_of.get(input).cloned()
        {
            parameter_of.insert(*output, name);
            continue;
        }
        // A batch norm reads its mean, variance, scale and bias; Burn's keeps its scale, bias,
        // mean and variance, in that order.
        let inputs = match inputs.as_slice() {
            [x, mean, variance, scale, bias] if kind.ends_with(".batch_norm_") => {
                vec![*x, *scale, *bias, *mean, *variance]
            }
            _ => inputs,
        };
        for input in inputs {
            if let Some(name) = parameter_of.get(&input)
                && seen.insert(name.clone())
            {
                order.push(name.clone());
            }
        }
    }
    Ok((shapes, order))
}

/// The value ids an op's inputs or outputs name: one object or a list of them.
fn values_of(field: Option<&Value>) -> Vec<u64> {
    let id = |v: &Value| v.get("%").and_then(Value::as_u64);
    match field {
        Some(Value::Array(items)) => items.iter().filter_map(id).collect(),
        Some(item @ Value::Object(_)) => id(item).into_iter().collect(),
        _ => Vec::new(),
    }
}

/// Reads tensors one after another from a `.pdiparams` file.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    /// The next `n` bytes.
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let bytes = self
            .bytes
            .get(self.at..self.at + n)
            .ok_or("the file ends too soon")?;
        self.at += n;
        Ok(bytes)
    }

    /// The next little-endian number of `N` bytes.
    fn number<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.take(N)?
            .try_into()
            .map_err(|_| "the file ends too soon".to_owned())
    }

    /// The next tensor: its version, its levels of detail (none, for weights), its version
    /// again, the length and protobuf of its description (data type and dimensions), and its
    /// values.
    fn tensor(&mut self) -> Result<(Vec<usize>, Vec<f32>), String> {
        let _version = u32::from_le_bytes(self.number()?);
        let levels = u64::from_le_bytes(self.number()?);
        if levels != 0 {
            return Err(format!("has {levels} levels of detail; weights have none"));
        }
        let _version = u32::from_le_bytes(self.number()?);
        let length = i32::from_le_bytes(self.number()?);
        let length = usize::try_from(length).map_err(|_| "a negative description length")?;
        let (data_type, shape) = description(self.take(length)?)?;
        if data_type != FLOAT32 {
            return Err(format!("data type {data_type} isn't 32-bit float"));
        }
        let count: usize = shape.iter().product();
        let values = self
            .take(count * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        Ok((shape, values))
    }
}

/// A tensor description's data type (field 1) and dimensions (field 2, packed or not).
fn description(bytes: &[u8]) -> Result<(u64, Vec<usize>), String> {
    let mut at = 0;
    let mut data_type = None;
    let mut shape = Vec::new();
    while at < bytes.len() {
        let key = varint(bytes, &mut at)?;
        match (key >> 3, key & 7) {
            (1, 0) => data_type = Some(varint(bytes, &mut at)?),
            (2, 0) => shape.push(dimension(varint(bytes, &mut at)?)?),
            (2, 2) => {
                let length = usize::try_from(varint(bytes, &mut at)?)
                    .map_err(|_| "a description too long")?;
                let end = at + length;
                while at < end {
                    shape.push(dimension(varint(bytes, &mut at)?)?);
                }
            }
            (field, wire) => {
                return Err(format!("unexpected field {field} (wire type {wire})"));
            }
        }
    }
    Ok((data_type.ok_or("no data type")?, shape))
}

/// A dimension as a size.
fn dimension(value: u64) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("dimension {value} is too large"))
}

/// A protobuf varint at `at`, moving `at` past it.
fn varint(bytes: &[u8], at: &mut usize) -> Result<u64, String> {
    let mut value = 0_u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*at).ok_or("a description ends too soon")?;
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Ok(value);
        }
    }
    Err("a varint is too long".to_owned())
}

/// Loads the parameters into `model`, one to one in order: the model's weights, as Burn visits
/// them, must be the graph's in the order it first uses them, each the same shape.
///
/// # Errors
///
/// The counts or a shape differ, or Burn can't apply them.
pub fn load<M: ModuleSnapshot>(
    model: &mut M,
    weights: Weights,
    preset: &str,
) -> Result<usize, String> {
    let targets = model.collect(None, None, false);
    if targets.len() != weights.parameters.len() {
        return Err(format!(
            "{preset} has {} weights but the graph {}",
            targets.len(),
            weights.parameters.len()
        ));
    }
    let mut tensors = Vec::with_capacity(targets.len());
    for (target, (name, shape, values)) in targets.iter().zip(weights.parameters) {
        if target.shape.as_slice() != shape.as_slice() {
            return Err(format!(
                "{preset}'s {} is {:?} but the graph's {name} is {shape:?}",
                target.name,
                target.shape.as_slice()
            ));
        }
        tensors.push(burn_store::bridge::from_data(
            TensorData::new(values, shape),
            target.name.clone(),
            None,
        ));
    }
    let applied = model.apply(tensors, None, None, false);
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
        return Err(format!("the weights don't fit {preset}: {applied}"));
    }
    Ok(applied.applied.len())
}

/// The recogniser's dictionary from its `inference.yml`: the list under `PostProcess`'s
/// `character_dict`, one character an entry, each either plain or in single quotes (with a
/// quote doubled inside), as the publisher writes it.
///
/// # Errors
///
/// The list is missing, or an entry isn't one character.
pub fn dictionary(yml: &str) -> Result<Vec<String>, String> {
    let mut lines = yml.lines().skip_while(|l| l.trim_end() != "PostProcess:");
    if lines.next().is_none() {
        return Err("inference.yml has no PostProcess".to_owned());
    }
    let mut lines = lines.skip_while(|l| l.trim_end() != "  character_dict:");
    if lines.next().is_none() {
        return Err("inference.yml has no character_dict".to_owned());
    }
    let mut characters = Vec::new();
    for line in lines {
        let Some(entry) = line.strip_prefix("  - ") else {
            break;
        };
        let character = match entry.strip_prefix('\'').and_then(|e| e.strip_suffix('\'')) {
            Some(quoted) => quoted.replace("''", "'"),
            None => entry.to_owned(),
        };
        if character.chars().count() != 1 || character == "\n" {
            return Err(format!("dictionary entry {entry:?} isn't one character"));
        }
        characters.push(character);
    }
    if characters.is_empty() {
        return Err("inference.yml's character_dict is empty".to_owned());
    }
    Ok(characters)
}
