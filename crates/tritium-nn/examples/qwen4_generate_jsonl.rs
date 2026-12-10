//! Greedy batch generation with the resident Qwen4 ternary executor, for the task
//! benchmark (`scripts/qwen4-task-bench.py`).
//!
//! Reads JSONL `{id, prompt_ids, max_new_tokens, stop_ids}` and appends JSONL
//! `{id, output_ids, finish, prompt_tokens, seconds}` (one line per request, flushed
//! as it completes). Ids already present in the output file are skipped, so an
//! interrupted run resumes. Tokenization and detokenization happen in Python.
//!
//! ```text
//! cargo run --release -p tritium-nn --features cuda --example qwen4_generate_jsonl -- \
//!   --checkpoint /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq \
//!   --input requests.jsonl --output outputs.jsonl \
//!   --max-context 4096 --ple exact
//! ```
//!
//! `--ple exact` reads the bf16 PLE table from the source checkpoint (slow, exact);
//! `--ple iq4nl --ple-gguf DIR_OR_SPLITS` holds the Q8_0 GGUF's IQ4_NL table in RAM
//! (`DIR_OR_SPLITS` is a directory of split files, or `:`-separated paths);
//! `--ple int8 --ple-int8 DIR` reads the per-row int8 table written by
//! `scripts/qwen4-ple-int8.py` with one `pread` per row (pageable, no 20 GB resident copy;
//! `--ple-int8-memory` loads it into RAM instead).
//!
//! Without `--qsa` the executor runs dense attention and caps the context at the
//! indexer budget (2048 tokens); `--qsa` loads it with each attention layer's QSA
//! indexer, so `--max-context` may exceed the budget.
//!
//! `finish` is `stop` (a stop id was generated; it is the last output id), `length`
//! (the token budget ran out, also when it was clamped to the context) or `error`.
mod app {
    use std::collections::HashSet;
    use std::fs::OpenOptions;
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use serde_json::{Value, json};
    use tritium_nn::{
        Qwen4PleInt8Residency, Qwen4PleInt8Table, Qwen4ResidentLoadOptions, Qwen4TernaryCheckpoint,
        Qwen4TernaryResident, qwen4_gguf_ple_table_in_memory,
    };

    type Error = Box<dyn std::error::Error>;

    #[derive(Debug)]
    pub(crate) struct Args {
        pub(crate) checkpoint: PathBuf,
        pub(crate) input: PathBuf,
        pub(crate) output: PathBuf,
        pub(crate) max_context: usize,
        pub(crate) ple: PleChoice,
        pub(crate) ple_gguf: Option<String>,
        pub(crate) ple_int8: Option<PathBuf>,
        pub(crate) ple_int8_memory: bool,
        pub(crate) qsa: bool,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(crate) enum PleChoice {
        Exact,
        Iq4Nl,
        Int8,
    }

    const USAGE: &str = "usage: qwen4_generate_jsonl --checkpoint DIR --input REQUESTS.jsonl \
        --output OUTPUTS.jsonl [--max-context N] [--ple exact|iq4nl|int8] [--ple-gguf DIR_OR_SPLITS] \
        [--ple-int8 DIR] [--ple-int8-memory] [--qsa]";

    pub(crate) fn parse_args(mut raw: impl Iterator<Item = String>) -> Result<Args, Error> {
        let (mut checkpoint, mut input, mut output) = (None, None, None);
        let mut max_context = 4096usize;
        let mut ple = PleChoice::Exact;
        let mut ple_gguf = None;
        let mut ple_int8 = None;
        let mut ple_int8_memory = false;
        let mut qsa = false;
        while let Some(flag) = raw.next() {
            let mut value = || raw.next().ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--checkpoint" => checkpoint = Some(PathBuf::from(value()?)),
                "--input" => input = Some(PathBuf::from(value()?)),
                "--output" => output = Some(PathBuf::from(value()?)),
                "--max-context" => max_context = value()?.parse()?,
                "--ple-gguf" => ple_gguf = Some(value()?),
                "--ple-int8" => ple_int8 = Some(PathBuf::from(value()?)),
                "--ple-int8-memory" => ple_int8_memory = true,
                "--qsa" => qsa = true,
                "--ple" => {
                    ple = match value()?.as_str() {
                        "exact" => PleChoice::Exact,
                        "iq4nl" => PleChoice::Iq4Nl,
                        "int8" => PleChoice::Int8,
                        other => {
                            return Err(
                                format!("--ple must be exact, iq4nl or int8, got {other}").into()
                            );
                        }
                    }
                }
                "-h" | "--help" => return Err(USAGE.into()),
                other => return Err(format!("unknown argument {other}\n{USAGE}").into()),
            }
        }
        if ple == PleChoice::Iq4Nl && ple_gguf.is_none() {
            return Err("--ple iq4nl needs --ple-gguf".into());
        }
        if ple == PleChoice::Int8 && ple_int8.is_none() {
            return Err("--ple int8 needs --ple-int8".into());
        }
        Ok(Args {
            checkpoint: checkpoint.ok_or(USAGE)?,
            input: input.ok_or(USAGE)?,
            output: output.ok_or(USAGE)?,
            max_context,
            ple,
            ple_gguf,
            ple_int8,
            ple_int8_memory,
            qsa,
        })
    }

    /// GGUF split files from a directory (sorted, the `mtp-` draft model excluded) or a
    /// `:`-separated list of paths.
    pub(crate) fn gguf_splits(spec: &str) -> Result<Vec<PathBuf>, Error> {
        let path = Path::new(spec);
        if path.is_dir() {
            let mut files: Vec<PathBuf> = std::fs::read_dir(path)?
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|file| {
                    let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    name.ends_with(".gguf") && !name.starts_with("mtp-")
                })
                .collect();
            files.sort();
            if files.is_empty() {
                return Err(format!("no .gguf files in {spec}").into());
            }
            Ok(files)
        } else {
            Ok(std::env::split_paths(spec).collect())
        }
    }

    /// Ids of the lines already in `path` (a torn last line is ignored).
    pub(crate) fn done_ids(path: &Path) -> HashSet<String> {
        let Ok(file) = std::fs::File::open(path) else {
            return HashSet::new();
        };
        BufReader::new(file)
            .lines()
            .map_while(Result::ok)
            .filter_map(|line| serde_json::from_str::<Value>(&line).ok())
            .filter_map(|value| value.get("id").map(Value::to_string))
            .collect()
    }

    pub(crate) struct Request {
        pub(crate) id: Value,
        pub(crate) prompt: Vec<u32>,
        pub(crate) max_new: usize,
        pub(crate) stop: HashSet<u32>,
    }

    fn id_list(value: Option<&Value>, what: &str) -> Result<Vec<u32>, Error> {
        match value {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(Value::Array(items)) => items
                .iter()
                .map(|item| {
                    item.as_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or_else(|| format!("{what}: not a token id: {item}").into())
                })
                .collect(),
            Some(other) => Err(format!("{what} must be an array, got {other}").into()),
        }
    }

    pub(crate) fn parse_request(line: &str) -> Result<Request, Error> {
        let value: Value = serde_json::from_str(line)?;
        let id = value.get("id").cloned().ok_or("request without id")?;
        Ok(Request {
            id,
            prompt: id_list(value.get("prompt_ids"), "prompt_ids")?,
            max_new: value
                .get("max_new_tokens")
                .and_then(Value::as_u64)
                .ok_or("request without max_new_tokens")? as usize,
            stop: id_list(value.get("stop_ids"), "stop_ids")?
                .into_iter()
                .collect(),
        })
    }

    /// Greedy decode; returns the output ids and the finish reason.
    fn generate(
        model: &mut Qwen4TernaryResident,
        request: &Request,
        max_context: usize,
    ) -> Result<(Vec<u32>, &'static str), Error> {
        if request.prompt.is_empty() {
            return Err("empty prompt".into());
        }
        if request.prompt.len() >= max_context {
            return Err(format!(
                "prompt of {} tokens does not fit the context of {max_context}",
                request.prompt.len()
            )
            .into());
        }
        // The last generated token is never fed back, so `prompt + budget - 1` positions.
        let budget = request.max_new.min(max_context - request.prompt.len() + 1);
        model.reset()?;
        let mut output = Vec::with_capacity(budget);
        if budget == 0 {
            return Ok((output, "length"));
        }
        let mut next = model.prefill(&request.prompt)?;
        loop {
            output.push(next);
            if request.stop.contains(&next) {
                return Ok((output, "stop"));
            }
            if output.len() >= budget {
                return Ok((output, "length"));
            }
            next = model.step(next)?;
        }
    }

    pub(crate) fn run() -> Result<(), Error> {
        let args = parse_args(std::env::args().skip(1))?;
        let done = done_ids(&args.output);
        let mut pending = Vec::new();
        for line in BufReader::new(std::fs::File::open(&args.input)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let request = parse_request(&line)?;
            if !done.contains(&request.id.to_string()) {
                pending.push(request);
            }
        }
        eprintln!(
            "{} requests pending, {} already done",
            pending.len(),
            done.len()
        );
        if pending.is_empty() {
            return Ok(());
        }

        let checkpoint = Qwen4TernaryCheckpoint::open(&args.checkpoint, None)?;
        let cuda = tritium_cuda::CudaBackend::new(0)?;
        let started = Instant::now();
        let options = Qwen4ResidentLoadOptions {
            max_context: args.max_context,
            capture_layers: false,
            layers: None,
        };
        let mut model = if args.qsa {
            Qwen4TernaryResident::load_qsa(&checkpoint, &cuda, None, &options)?
        } else {
            Qwen4TernaryResident::load(&checkpoint, &cuda, None, &options)?
        };
        eprintln!("load: {:.1} s", started.elapsed().as_secs_f64());
        if args.ple == PleChoice::Iq4Nl {
            let splits = gguf_splits(args.ple_gguf.as_deref().unwrap_or_default())?;
            let config = std::fs::read_to_string(checkpoint.source().join("config.json"))?;
            let started = Instant::now();
            model.set_ple_table(qwen4_gguf_ple_table_in_memory(&splits, &config)?)?;
            eprintln!("IQ4_NL PLE table: {:.1} s", started.elapsed().as_secs_f64());
        }
        if args.ple == PleChoice::Int8 {
            let residency = if args.ple_int8_memory {
                Qwen4PleInt8Residency::InMemory
            } else {
                Qwen4PleInt8Residency::File
            };
            let started = Instant::now();
            let table = Qwen4PleInt8Table::open(
                args.ple_int8.as_deref().unwrap_or(Path::new("")),
                residency,
            )?;
            model.set_ple_table(Box::new(table))?;
            eprintln!(
                "int8 PLE table ({residency:?}): {:.1} s",
                started.elapsed().as_secs_f64()
            );
        }

        let mut out = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&args.output)?;
        let total = pending.len();
        for (index, request) in pending.iter().enumerate() {
            let started = Instant::now();
            let (output_ids, finish, error) = match generate(&mut model, request, args.max_context)
            {
                Ok((ids, finish)) => (ids, finish, None),
                Err(error) => (Vec::new(), "error", Some(error.to_string())),
            };
            let mut record = json!({
                "id": request.id,
                "output_ids": output_ids,
                "finish": finish,
                "prompt_tokens": request.prompt.len(),
                "seconds": started.elapsed().as_secs_f64(),
            });
            if let Some(error) = error {
                record["error"] = Value::String(error);
            }
            writeln!(out, "{record}")?;
            out.flush()?;
            eprintln!(
                "[{}/{}] {} prompt {} -> {} tokens ({finish}) {:.1} s",
                index + 1,
                total,
                request.id,
                request.prompt.len(),
                output_ids.len(),
                started.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn parses_a_request_and_args() {
            let request = parse_request(
                r#"{"id":"a/1","prompt_ids":[1,2,3],"max_new_tokens":5,"stop_ids":[9]}"#,
            )
            .unwrap();
            assert_eq!(request.prompt, vec![1, 2, 3]);
            assert_eq!(request.max_new, 5);
            assert!(request.stop.contains(&9));
            assert!(parse_request(r#"{"id":1,"prompt_ids":[-1],"max_new_tokens":1}"#).is_err());
            let args = parse_args(
                [
                    "--checkpoint",
                    "c",
                    "--input",
                    "i",
                    "--output",
                    "o",
                    "--ple",
                    "iq4nl",
                    "--ple-gguf",
                    "g",
                ]
                .into_iter()
                .map(String::from),
            )
            .unwrap();
            assert_eq!(args.ple, PleChoice::Iq4Nl);
            let args = parse_args(
                [
                    "--checkpoint",
                    "c",
                    "--input",
                    "i",
                    "--output",
                    "o",
                    "--ple",
                    "int8",
                    "--ple-int8",
                    "d",
                ]
                .into_iter()
                .map(String::from),
            )
            .unwrap();
            assert_eq!((args.ple, args.ple_int8_memory), (PleChoice::Int8, false));
            assert!(
                parse_args(
                    [
                        "--checkpoint",
                        "c",
                        "--input",
                        "i",
                        "--output",
                        "o",
                        "--ple",
                        "int8"
                    ]
                    .into_iter()
                    .map(String::from)
                )
                .is_err()
            );
            assert!(parse_args(["--checkpoint", "c"].into_iter().map(String::from)).is_err());
        }

        #[test]
        fn resume_skips_done_ids_and_a_torn_line() {
            let path = std::env::temp_dir().join(format!("qwen4-gen-{}.jsonl", std::process::id()));
            std::fs::write(
                &path,
                "{\"id\":\"x\",\"output_ids\":[]}\n{\"id\":\"y\",\"outp",
            )
            .unwrap();
            let done = done_ids(&path);
            std::fs::remove_file(&path).ok();
            assert!(done.contains("\"x\"") && !done.contains("\"y\""));
        }
    }
}

fn main() {
    if let Err(error) = app::run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
