//! Hardware timestamps for the synchronisation of several boards with the USB start-of-frame
//! (SOF) packets.
//!
//! All full-speed devices on one host controller receive the same SOF packet every millisecond.
//! Each packet carries an 11-bit frame number. This module records, with the hardware only, when
//! each board sees a SOF packet and when each audio block ends. The host program compares the
//! two sets of times (`host/src/touchwood/sync.py`).
//!
//! - `TIMER3` runs freely at 16 MHz (32 bit, it wraps after 268 s). It starts at boot and never
//!   stops, so the ticks of one boot are on one scale.
//! - PPI channel 1 connects the event `USBD.EVENTS_SOF` to `TIMER3.TASKS_CAPTURE[0]`. The
//!   register `CC[0]` always holds the time of the latest SOF packet.
//! - PPI channel 0 connects the event `PDM.EVENTS_END` to `TIMER3.TASKS_CAPTURE[1]` and, through
//!   the fork endpoint, to `TIMER4.TASKS_COUNT`. The register `CC[1]` always holds the time of
//!   the latest end of a PDM buffer. `TIMER4` counts these events, to detect a missed block.
//!
//! The PDM driver of `embassy-nrf` does not use the PPI. The USB driver of `embassy-nrf` does
//! not clear `EVENTS_SOF` and does not enable the SOF interrupt, so the PPI path is independent
//! from both drivers. Do not enable the SOF interrupt: the USB interrupt handler does not clear
//! this event, so the interrupt would fire again at once, forever.
//!
//! Two end events can occur before the PDM driver polls (the callback runs 16 ms late). The
//! driver then calls the callback once, and the PDM overwrites the previous buffer. One block
//! of audio is lost, and the sequence number of the next block does not show it. `TIMER4`
//! counts all end events, so the firmware knows the hardware index of each block. It sends this
//! index in the sync frame, and the host finds the lost block from it.
use core::ptr::NonNull;

use embassy_nrf::peripherals::{PPI_CH0, PPI_CH1, TIMER3, TIMER4};
use embassy_nrf::ppi::{Event, Ppi};
use embassy_nrf::timer::{Frequency, Timer};
use embassy_nrf::{pac, Peri};

/// Timer ticks in one USB frame (1 ms).
const TICKS_PER_FRAME: u32 = 16_000;
/// A SOF packet newer than this many timer ticks (10 us) may not be in `FRAMECNTR` yet.
/// ASSUMPTION: the data sheet does not give the delay between `EVENTS_SOF` and the update of
/// `FRAMECNTR`, nor their order. The value is a margin that nobody measured on a board.
const MIN_SOF_AGE: u32 = 160;
/// A SOF packet older than this is too close to the next one: the next packet may arrive between
/// the two reads, with the same unknown order. The firmware waits for the next packet instead.
const MAX_SOF_AGE: u32 = TICKS_PER_FRAME - MIN_SOF_AGE;
/// Attempts to read a SOF packet and its frame number without a new SOF packet in between.
/// Without any SOF packet (bus suspended), all attempts fail and the block has no sync frame.
const SOF_ATTEMPTS: usize = 6;
/// Processor cycles of the wait before a new attempt (about 10 us at 64 MHz).
const RETRY_CYCLES: u32 = 640;

/// Times that belong to one audio block.
#[derive(Clone, Copy)]
pub struct SyncPoint {
    /// Index of the block counted by the hardware: the number of end events before this one.
    /// It equals the block sequence number, plus the blocks that an overrun lost.
    pub block: u32,
    /// Timer ticks when the PDM finished the buffer of the block.
    pub end_ticks: u32,
    /// USB frame number (11 bit) of the latest SOF packet.
    pub frame: u16,
    /// Timer ticks of the same SOF packet.
    pub sof_ticks: u32,
}

pub struct SyncClock {
    /// `CC[0]`: latest SOF packet. `CC[1]`: latest end of a PDM buffer. `CC[2]`: software capture.
    timer: Timer<'static>,
    /// Counts the ends of a PDM buffer. `CC[0]` receives the software capture of the count.
    counter: Timer<'static>,
    _end: Ppi<'static, PPI_CH0, 1, 2>,
    _sof: Ppi<'static, PPI_CH1, 1, 1>,
    /// Ends of a PDM buffer that the audio callback did not see, because it ran too late.
    missed: u32,
}

impl SyncClock {
    /// Start the timers and connect the PPI channels. Call it before the PDM starts, so that
    /// the end of the first buffer is counted.
    pub fn new(
        timer: Peri<'static, TIMER3>,
        counter: Peri<'static, TIMER4>,
        end_channel: Peri<'static, PPI_CH0>,
        sof_channel: Peri<'static, PPI_CH1>,
    ) -> Self {
        let timer = Timer::new(timer);
        timer.set_frequency(Frequency::F16MHz);
        let counter = Timer::new_counter(counter);

        // SAFETY: both pointers come from the register blocks of the peripherals.
        let sof_event = unsafe { Event::new_unchecked(NonNull::new_unchecked(pac::USBD.events_sof().as_ptr())) };
        let end_event = unsafe { Event::new_unchecked(NonNull::new_unchecked(pac::PDM.events_end().as_ptr())) };

        let mut end = Ppi::new_one_to_two(
            end_channel,
            end_event,
            timer.cc(1).task_capture(),
            counter.task_count(),
        );
        let mut sof = Ppi::new_one_to_one(sof_channel, sof_event, timer.cc(0).task_capture());
        end.enable();
        sof.enable();
        counter.start();
        timer.start();
        Self {
            timer,
            counter,
            _end: end,
            _sof: sof,
            missed: 0,
        }
    }

    /// Times of the audio block `seq`, if they are reliable. Call it once per block, from the PDM
    /// callback. It returns `None` when the callback ran after a second end of buffer (the
    /// capture register then holds the time of the newer buffer, so the end time of this block
    /// is not known; its audio data is intact), or when no SOF packet was found.
    pub fn block(&mut self, seq: u32) -> Option<SyncPoint> {
        let before = self.counter.cc(0).capture();
        let end_ticks = self.timer.cc(1).read();
        let after = self.counter.cc(0).capture();
        let expected = seq.wrapping_add(1).wrapping_add(self.missed);
        if before != expected || after != expected {
            // Take the count again as reference: the next block is reliable again.
            self.missed = after.wrapping_sub(seq.wrapping_add(1));
            return None;
        }
        let (frame, sof_ticks) = self.sof()?;
        Some(SyncPoint {
            block: seq.wrapping_add(self.missed),
            end_ticks,
            frame,
            sof_ticks,
        })
    }

    /// Frame number and capture time of the latest SOF packet.
    ///
    /// `FRAMECNTR` and `CC[0]` are two separate reads. They belong together if no SOF packet
    /// arrived between the two reads of `FRAMECNTR`, and if the SOF packet is older than the
    /// delay between the SOF event and the update of `FRAMECNTR` (not documented: see
    /// `MIN_SOF_AGE`) and younger than one frame minus that delay.
    fn sof(&self) -> Option<(u16, u32)> {
        for _ in 0..SOF_ATTEMPTS {
            let first = pac::USBD.framecntr().read().framecntr();
            let ticks = self.timer.cc(0).read();
            let now = self.timer.cc(2).capture();
            let second = pac::USBD.framecntr().read().framecntr();
            let age = now.wrapping_sub(ticks);
            if !(MIN_SOF_AGE..=MAX_SOF_AGE).contains(&age) {
                // Too new or too old: the next packet is about to arrive. Wait for it.
                cortex_m::asm::delay(RETRY_CYCLES);
            } else if first == second {
                return Some((second, ticks));
            }
        }
        None
    }
}
