//! Catalog-derived layout for the R3 affine low-bit conversion.
use resut_contracts::{Count, DType, Message, Quantization, QuantizedBits, Tensor};
use sha2::{Digest, Sha256 as Hasher};

use crate::catalog::{Asset, Bundle, Catalog, TensorSpec};

pub fn format(bits: QuantizedBits) -> &'static str {
    match bits {
        QuantizedBits::Int4 => "mlx-affine-q4",
        QuantizedBits::Int8 => "mlx-affine-q8",
    }
}
pub const REVISION: u64 = 1;

pub type Packer = fn(
    QuantizedBits,
    &[u8],
    [i32; 2],
) -> Result<[Vec<u8>; 3], Box<dyn std::error::Error + Send + Sync>>;

pub fn selected(bundle: &Bundle, tensor: &Tensor) -> bool {
    let prefixes: &[&str] = if bundle.pipeline == "flux2-klein-4b" {
        &["transformer_blocks.", "single_transformer_blocks."]
    } else {
        &["noise_refiner.", "context_refiner.", "layers."]
    };
    matches!(tensor.shape.as_slice(), [_, width] if width.get().is_multiple_of(64))
        && tensor.name.as_str().ends_with(".weight")
        && prefixes
            .iter()
            .any(|prefix| tensor.name.as_str().starts_with(prefix))
}

pub fn parts(bits: QuantizedBits, name: &str, rows: u64, width: u64) -> [Tensor; 3] {
    [
        ("codes", width / (32 / bits.bits() as u64), DType::U32),
        ("scales", width / 64, DType::Bf16),
        ("offsets", width / 64, DType::Bf16),
    ]
    .map(|(suffix, cols, dtype)| Tensor {
        name: Message::new(format!("{name}.{}_{suffix}", bits.tag())).unwrap(),
        shape: [rows, cols].map(|n| Count::new(n).unwrap()).into(),
        dtype,
    })
}

pub fn layout(bits: QuantizedBits, bundle: &Bundle, asset: &Asset) -> Option<Asset> {
    use resut_contracts::ComponentRole::Transformer;

    if asset.role != Transformer {
        return None;
    }
    let mut output = asset.clone();
    for spec in asset
        .tensors
        .values()
        .filter(|spec| spec.active && selected(bundle, &spec.tensor))
    {
        let name = spec.tensor.name.as_str();
        output.tensors.remove(name);
        let shape = &spec.tensor.shape;
        for tensor in parts(bits, name, shape[0].get(), shape[1].get()) {
            output.tensors.insert(
                tensor.name.as_str().to_owned(),
                TensorSpec {
                    tensor,
                    active: true,
                    cast_to_bf16: false,
                },
            );
        }
    }
    Some(output)
}

pub fn manifest(bits: QuantizedBits, catalog: &Catalog) -> Quantization {
    use resut_contracts::{ComponentRole::Transformer, Identifier, Positive};

    // Bind the recipe to every pinned input file. Portable original paths and
    // ASCII SHA-256 digests are separated by a space and terminated with LF.
    let mut source = Hasher::new();
    let mut assets: Vec<_> = catalog.assets.iter().collect();
    assets.sort_by_key(|asset| &asset.path);
    let mut exceptions = Vec::new();
    for asset in assets {
        source.update(format!("{} {}\n", asset.path, asset.sha256.as_str()));
        for spec in asset.tensors.values().filter(|spec| spec.active) {
            if asset.role != Transformer || !selected(catalog.bundle, &spec.tensor) {
                exceptions.push(spec.tensor.name.clone());
            }
        }
    }
    let source_sha256 = crate::safetensors::finish_hash(source);
    let id = |text: &str| Identifier::new(text.into()).unwrap();
    Quantization::Grouped {
        bits,
        group_size: Positive::new(64).unwrap(),
        algorithm: id("mlx_affine_bf16"),
        algorithm_revision: Positive::new(1).unwrap(),
        scale_dtype: DType::Bf16,
        zero_point: id("bf16_additive_offset"),
        packing: id("u32_lsb_first_row_major"),
        exceptions,
        source_sha256,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::BUNDLES;

    #[test]
    fn pinned_profiles_match_r3_matrix_and_payload_totals() {
        for (bundle, matrices, weights) in [
            (BUNDLES[0], 100, 3_680_501_760),
            (BUNDLES[1], 270, 6_142_033_920),
        ] {
            let catalog = Catalog::pinned(bundle);
            let selected: Vec<_> = catalog
                .assets
                .iter()
                .filter(|asset| asset.role == resut_contracts::ComponentRole::Transformer)
                .flat_map(|asset| asset.tensors.values())
                .filter(|spec| spec.active && super::selected(bundle, &spec.tensor))
                .collect();
            assert_eq!(selected.len(), matrices);
            let count: u64 = selected
                .iter()
                .map(|spec| spec.tensor.shape.iter().map(|n| n.get()).product::<u64>())
                .sum();
            assert_eq!(count, weights);
        }
    }
}
