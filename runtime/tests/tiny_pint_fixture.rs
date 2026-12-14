//! Cross-language fixture test: tests/fixtures/tiny.pint is produced by the
//! Python exporter (scripts/make_tiny_pint.py) and consumed by this Rust reader.
use pintoss_runtime::format::PintFile;
use pintoss_runtime::kv::KvQuant;
use pintoss_runtime::model::{argmax, Engine};
use std::path::PathBuf;

#[test]
fn python_exported_fixture_loads_and_runs() {
    let path: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/tiny.pint");
    assert!(
        path.is_file(),
        "missing fixture {}; regenerate: python scripts/make_tiny_pint.py",
        path.display()
    );
    let model = PintFile::open(&path).expect("open python-exported tiny.pint");
    assert_eq!(model.config.hidden, 32);
    assert_eq!(model.config.n_layer, 2);
    assert!(model.tok_len > 0, "fixture must embed TOK1 tokenizer");
    let mut engine = Engine::new(&model, KvQuant::Q4, 32768);
    let logits = engine.prefill(&[3, 5, 9]).expect("prefill fixture");
    assert_eq!(logits.len(), 20);
    assert!(logits.iter().all(|v| v.is_finite()));
    let next = argmax(&logits);
    let logits2 = engine.step(next).expect("decode fixture");
    assert!(logits2.iter().all(|v| v.is_finite()));
}
