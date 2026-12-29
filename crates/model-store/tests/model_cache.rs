#[path = "../../../tests/support/model_cache.rs"]
mod model_cache;

use std::path::Path;

use resut_model_store::{FLUX, FLUX3, Z_IMAGE};

#[test]
#[ignore = "CPU check requiring the complete local FLUX.2, Z-Image and FLUX 3 snapshots"]
fn pinned_bf16_snapshots() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let temp = model_cache::private_root(&repo);
    for (bundle, weight_bytes) in [
        (&FLUX, 14_078_506_566),
        (&Z_IMAGE, 20_251_977_862),
        (&FLUX3, 17_192_461_452),
    ] {
        let store = temp.path();
        let info = model_cache::verify(store, &store.join("receipts"), bundle);
        assert_eq!(info.weight_bytes, weight_bytes, "{}", bundle.model);
        let weights = model_cache::weights(store, bundle);
        let tokenizer = model_cache::snapshot(bundle).join(bundle.tokenizer);
        assert_eq!(
            model_cache::require(bundle, std::fs::read(tokenizer)),
            weights.tokenizer
        );
        println!("verified {} at {}", bundle.model, bundle.revision);
    }
}
