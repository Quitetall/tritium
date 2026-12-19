//! Offline P2 + Q8 routed expert prepack and integrity benchmark (ADR 0197).
use std::{path::PathBuf, time::Instant};
use tritium_nn::Qwen4TernaryCheckpoint;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let action = args.next().ok_or("expected build, verify or compare")?;
    let model = PathBuf::from(args.next().ok_or("expected checkpoint directory")?);
    let path = PathBuf::from(
        args.next()
            .ok_or("expected existing cache root or pinned image")?,
    );
    if args.next().is_some() {
        return Err("unexpected arguments".into());
    }
    let start = Instant::now();
    let c = Qwen4TernaryCheckpoint::open(&model, None)?;
    if action == "compare" {
        let (plain, cached) = c.compare_prepacked_experts(&path)?;
        println!(
            "{}",
            serde_json::json!({"checkpoint":model,"image":path,"tensors":80,
            "source_read_pack_s":plain,"verified_image_read_s":cached,"elapsed_s":start.elapsed().as_secs_f64()})
        );
        return Ok(());
    }
    let result = if action == "build" {
        c.prepack_experts(&path)?
    } else if action == "verify" {
        c.verify_prepacked_experts(&path)?;
        path
    } else {
        return Err("expected build, verify or compare".into());
    };
    println!(
        "{}",
        serde_json::json!({"action":action.to_string_lossy(),"checkpoint":model,
        "image":result,"seconds":start.elapsed().as_secs_f64(),"tensors":80,
        "bytes":result.join("experts.b3").metadata()?.len()})
    );
    Ok(())
}
