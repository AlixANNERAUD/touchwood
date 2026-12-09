//! Run one int8 `.tflite` part with the portable nanoglia kernels on the host.
//!
//! Usage: `nanoglia-check MODEL.tflite INPUT.bin OUTPUT.bin [OPS_DIR]`
//!
//! `INPUT.bin` holds one or more whole input tensors one after another, as raw little-endian
//! bytes (int8 for the exported parts). `OUTPUT.bin` receives the raw bytes of the output
//! tensors in the same order. The first stdout line is one JSON object with the memory the
//! part needs: the graph block, the arena of one execution context (the tensor arena) and
//! the total buffer that holds both. The remaining stdout lines list the kernel of each
//! operator, in execution order.
//!
//! With `OPS_DIR`, the output tensor of every operator of the first run is written to
//! `OPS_DIR/op-<index>-<kernel>-out<output>.bin`, to compare the operators one by one with
//! another runtime.

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{Encoding, Graph, Observer, OpInfo, Target};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Writes the output tensors of every operator of the first run to a directory.
struct Dumper<'a> {
    directory: &'a Path,
}

impl Observer for Dumper<'_> {
    fn after(&mut self, op: &OpInfo<'_>, result: &nanoglia::Result<()>) {
        if result.is_err() {
            return;
        }
        for output in 0..op.output_count() {
            match op.output(output) {
                Ok(tensor) => {
                    let kernel = op.kernel_name().replace('/', "_");
                    let name = format!("op-{:02}-{kernel}-out{output}.bin", op.index());
                    let _ = std::fs::write(self.directory.join(name), tensor.bytes());
                }
                Err(error) => eprintln!("op {} output {output} view failed: {error}", op.index()),
            }
        }
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    if arguments.len() != 4 && arguments.len() != 5 {
        eprintln!("usage: {} MODEL.tflite INPUT.bin OUTPUT.bin [OPS_DIR]", arguments[0]);
        return ExitCode::from(2);
    }
    let ops_directory = if arguments.len() == 5 {
        let directory = PathBuf::from(&arguments[4]);
        std::fs::create_dir_all(&directory).expect("create the operator dump directory");
        Some(directory)
    } else {
        None
    };
    let model = std::fs::read(&arguments[1]).expect("read the model file");
    let input = std::fs::read(&arguments[2]).expect("read the input file");

    // Target::Auto picks the first backend that supports each operator: CMSIS-NN (int8
    // kernels, portable C paths on this host) then the pure-Rust kernels (RESHAPE).
    let graph = match Graph::load_in(&[&model], Encoding::Autodetect, Target::Auto, Global) {
        Ok(graph) => graph,
        Err(error) => {
            eprintln!("load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let requirements = graph.memory_requirements();
    let mut context = match graph.init_execution_context_in(Global) {
        Ok(context) => context,
        Err(error) => {
            eprintln!("context failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if graph.input_count() != 1 || graph.output_count() != 1 {
        eprintln!("the exported parts have exactly one input and one output");
        return ExitCode::FAILURE;
    }
    let input_len = graph.input(0).expect("input 0").byte_len().expect("sized input");
    let output_len = graph.output(0).expect("output 0").byte_len().expect("sized output");
    if input_len == 0 || input.is_empty() || input.len() % input_len != 0 {
        eprintln!("the input file must hold whole input tensors of {input_len} bytes");
        return ExitCode::FAILURE;
    }
    let runs = input.len() / input_len;
    let mut output = Vec::with_capacity(runs * output_len);
    for (run, chunk) in input.chunks(input_len).enumerate() {
        if let Err(error) = context.set_input(0, chunk) {
            eprintln!("set input failed: {error}");
            return ExitCode::FAILURE;
        }
        let result = match &ops_directory {
            Some(directory) if run == 0 => {
                let mut dumper = Dumper { directory };
                context.compute_with(&mut dumper)
            }
            _ => context.compute(),
        };
        if let Err(error) = result {
            eprintln!("inference failed: {error}");
            return ExitCode::FAILURE;
        }
        output.extend_from_slice(context.output(0).expect("output 0").bytes());
    }
    std::fs::write(&arguments[3], &output).expect("write the output file");

    let kernels: Vec<&str> = (0..graph.operator_count())
        .map(|index| graph.kernel_name(index).unwrap_or("unknown"))
        .collect();
    println!(
        "{{\"graph_bytes\":{},\"context_bytes\":{},\"arena_bytes\":{},\"input_bytes\":{},\"output_bytes\":{},\"runs\":{},\"operators\":{}}}",
        requirements.graph_bytes,
        requirements.context_bytes,
        requirements.arena_bytes(1),
        input_len,
        output_len,
        runs,
        serde_json_less(&kernels),
    );
    for kernel in kernels {
        println!("op {kernel}");
    }
    ExitCode::SUCCESS
}

/// Format a list of strings as a JSON array without pulling in serde.
fn serde_json_less(values: &[&str]) -> String {
    let items: Vec<String> = values.iter().map(|value| format!("\"{value}\"")).collect();
    format!("[{}]", items.join(","))
}
