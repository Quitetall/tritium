//! Local CPU hidden vectors for choosing conservative screen candidates.
//! Stores no table weights. Never substitute this probe for greedy GPU parity.
use std::io::Write;
use tritium_cpu as _;
use tritium_nn::{ForwardDump, ModelRunner};

fn main() {
    let mut args = std::env::args_os().skip(1);
    let bytes = std::fs::read(args.next().expect("local GGUF")).unwrap();
    let path = args.next().expect("new local output file");
    assert!(args.next().is_none());
    let model = tritium_format::read_gguf(&bytes).unwrap();
    let table = model
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .unwrap();
    assert_eq!(table.ggml_type, 1);
    assert_eq!(table.dims, [2560, 128256]);
    let mut runner = ModelRunner::load_cpu(&bytes).unwrap();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("../../tools/reference/bitnet_accept.json")).unwrap();
    let mut tokens: Vec<u32> = serde_json::from_value(reference["token_ids"].clone()).unwrap();
    let continuation: Vec<u32> = serde_json::from_value(reference["greedy_ids"].clone()).unwrap();
    let first = tokens.len();
    tokens.extend(continuation.into_iter().take(255));
    let mut out = std::fs::File::create_new(path).unwrap();
    for (chunk, input) in tokens.chunks(16).enumerate() {
        let start = chunk * 16;
        let index: Vec<_> = (start..start + input.len()).collect();
        let mut dump = ForwardDump::default();
        runner.forward_dump(input, &index, &mut dump).unwrap();
        assert_eq!(dump.final_norm.len(), input.len() * 2560);
        for &v in &dump.final_norm {
            assert!(v.is_finite());
            out.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    println!(
        "{}",
        serde_json::json!({"offset":model.tensor_data_offset+table.offset,"rows":table.dims[1],"width":table.dims[0],"prompt":first,"tokens":tokens.len()})
    );
}
