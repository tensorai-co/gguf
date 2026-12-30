//! Inspects a GGUF model: `cargo run --example inspect -- <path>`.
//!
//! The path can be a single `.gguf` file, any shard of a split model, or a
//! directory. Add `--reference` to accept files accepted by `gguf.cpp`, and
//! `--skip-arrays` to skip large metadata arrays.

use std::process::ExitCode;

use gguf::{Checkpoint, Conformance, ReadOptions};

fn main() -> ExitCode {
    let mut options = ReadOptions::new();
    let mut path = None;
    for argument in std::env::args_os().skip(1) {
        if argument == "--reference" {
            options = options.conformance(Conformance::Reference);
        } else if argument == "--skip-arrays" {
            options = options.skip_arrays_over(64);
        } else {
            path = Some(argument);
        }
    }
    let Some(path) = path else {
        eprintln!("usage: inspect [--reference] [--skip-arrays] <path>");
        return ExitCode::from(2);
    };
    let model = match Checkpoint::open_with(path, options) {
        Ok(model) => model,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };

    let header = model.header();
    let meta = model.metadata();
    println!(
        "gguf v{}, alignment={}, shards={}, metadata={} keys",
        header.version(),
        header.alignment(),
        model.files().len(),
        meta.len(),
    );
    if let Some(arch) = meta.arch() {
        println!("architecture: {arch}");
    }
    if let Some(name) = meta.str("general.name") {
        println!("name:         {name}");
    }
    println!();

    let mut count = 0_usize;
    let mut bytes = 0_u64;
    for (name, info) in model.tensors() {
        println!(
            "{:<10} {:>12} B  {name} {:?}",
            info.dtype,
            info.byte_len(),
            info.dimensions
        );
        count += 1;
        bytes += info.byte_len();
    }
    println!(
        "\n{count} tensors, {bytes} bytes, {} file(s)",
        model.files().len()
    );
    ExitCode::SUCCESS
}
