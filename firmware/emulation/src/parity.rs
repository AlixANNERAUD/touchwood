//! Compare every first-layer byte before the next operator reuses its buffer.

use crate::parts::{fill_input, PARTS};
use nanoglia::{Arena, Encoding, Graph, Observer, OpInfo, Target};

struct FirstLayer<F>(F);

impl<F: FnMut(&[u8])> Observer for FirstLayer<F> {
    fn after(&mut self, op: &OpInfo<'_>, result: &nanoglia::Result<()>) {
        if op.index() == 0 && result.is_ok() {
            (self.0)(op.output(0).unwrap().bytes());
        }
    }
}

pub fn run(memory: &mut [u8], mut consume: impl FnMut(&[u8])) {
    for part in &PARTS {
        let arena = Arena::new(memory);
        let graph =
            Graph::load_in(&[&part.model.0], Encoding::Autodetect, Target::Auto, &arena).unwrap();
        let mut context = graph.init_execution_context_in(&arena).unwrap();
        let zero_point = graph.input(0).unwrap().quant.zero_point();
        for seed in 1..=16 {
            let input = &mut context.input_mut(0).unwrap();
            fill_input(input.bytes_mut(), part.seed ^ seed, 4, zero_point);
            if part.name == "audio_encoder" {
                context.compute_with(&mut FirstLayer(&mut consume)).unwrap();
            } else {
                context.compute().unwrap();
            }
            consume(context.output(0).unwrap().bytes());
        }
    }
}
