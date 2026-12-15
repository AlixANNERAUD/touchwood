//! Write the portable kernel outputs in the order that the emulator checks them.

mod parity;
#[allow(dead_code)]
#[path = "../../benchmark/src/parts.rs"]
mod parts;

use std::io::Write;

fn main() {
    let mut output = std::io::stdout().lock();
    parity::run(&mut [0; 65536], |bytes| output.write_all(bytes).unwrap());
}
