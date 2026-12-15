//! Shared clock of several boards: the USB start-of-frame (SOF) packets.
//!
//! All boards on one USB bus receive the same SOF packet every millisecond, with an 11-bit frame
//! number. A hardware timer at 16 MHz captures the end of each microphone buffer and the latest SOF
//! packet (`board::sync`). The host turns these times into two linear maps for each take
//! (`touchwood.sync`): microphone sample to timer ticks, and timer ticks to frame number. The frame
//! number is the shared time, in milliseconds.
//!
//! A board cannot fit a whole take. This module uses the latest sync points only: the mean offset of
//! the block ends with the nominal 1000 ticks per sample, and the mean offset of the SOF packets with
//! the ticks per frame measured since the start. The clock of the host changes slowly, and this change
//! is the same on every board, so it cancels in a time difference.
//!
//! The frame number wraps every 2048 ms, and each board counts from its own start. So the shared time
//! of a tap is a time modulo 2048 ms. Two boards compare their times with `difference_ms`.

/// Timer ticks in one microphone sample (16 MHz / 16 kHz). The microphone and the timer use the same
/// crystal.
const TICKS_PER_SAMPLE: f64 = 1000.0;
/// Nominal timer ticks in one USB frame (1 ms).
const TICKS_PER_FRAME: f64 = 16_000.0;
/// Frames in one period of the frame number.
pub const FRAME_WRAP: u32 = 2048;
/// The SOF packet of a sync point is within this many ticks of its block end (`touchwood.sync`).
const MAX_SOF_LAG_TICKS: i64 = 32 * 16_000;
/// Frames after which the measured ticks per frame replace the nominal value (1 s).
const RATE_FRAMES: f64 = 1000.0;
/// Sync points that the clock keeps (about 0.5 s).
const POINTS: usize = 32;
/// Fewest sync points for a shared time.
const MIN_POINTS: usize = 4;
/// Units of the fixed-point shared time in one frame.
const FIXED_PER_FRAME: f64 = 65_536.0;

/// The hardware times of one microphone block.
#[derive(Clone, Copy)]
pub struct SyncPoint {
    /// Timer ticks when the PDM finished the buffer of the block.
    pub end_ticks: u32,
    /// USB frame number (11 bits) of the latest SOF packet.
    pub frame: u16,
    /// Timer ticks of the same SOF packet.
    pub sof_ticks: u32,
}

struct Ring {
    x: [f64; POINTS],
    y: [f64; POINTS],
    len: usize,
    next: usize,
}

impl Ring {
    const fn new() -> Self {
        Self {
            x: [0.0; POINTS],
            y: [0.0; POINTS],
            len: 0,
            next: 0,
        }
    }

    fn push(&mut self, x: f64, y: f64) {
        self.x[self.next] = x;
        self.y[self.next] = y;
        self.next = (self.next + 1) % POINTS;
        self.len = (self.len + 1).min(POINTS);
    }

    /// Mean of x and of y over the kept points.
    fn centre(&self) -> (f64, f64) {
        let (mut x, mut y) = (0.0, 0.0);
        for k in 0..self.len {
            x += self.x[k];
            y += self.y[k];
        }
        (x / self.len as f64, y / self.len as f64)
    }
}

pub struct SharedClock {
    /// (sample count at the end of a block, unwrapped ticks of that end).
    blocks: Ring,
    /// (unwrapped frame number, unwrapped ticks of its SOF packet).
    frames: Ring,
    /// Raw and unwrapped ticks of the latest block end.
    last_end: Option<(u32, i64)>,
    /// Raw frame number, unwrapped frame number and unwrapped ticks of the latest SOF packet.
    last_frame: Option<(u16, f64, i64)>,
    /// Unwrapped frame number and ticks of the first SOF packet, for the measured rate.
    first_frame: Option<(f64, i64)>,
    ticks_per_frame: f64,
}

impl SharedClock {
    pub const fn new() -> Self {
        Self {
            blocks: Ring::new(),
            frames: Ring::new(),
            last_end: None,
            last_frame: None,
            first_frame: None,
            ticks_per_frame: TICKS_PER_FRAME,
        }
    }

    /// The microphone stream lost samples: forget the block ends. The SOF times stay valid.
    pub fn audio_gap(&mut self) {
        self.blocks.len = 0;
        self.blocks.next = 0;
    }

    /// Measured timer ticks in one USB frame (the nominal value during the first second).
    pub fn ticks_per_frame(&self) -> f64 {
        self.ticks_per_frame
    }

    /// True if the clock has the sync points for a shared time.
    pub fn ready(&self) -> bool {
        self.blocks.len >= MIN_POINTS && self.frames.len >= MIN_POINTS
    }

    /// Add the sync point of the block that ends at the sample count `sample_end`.
    pub fn push(&mut self, sample_end: u64, point: &SyncPoint) {
        // The 32-bit ticks wrap after 268 s: continue them. Two block ends are less than 134 s apart.
        let end = match self.last_end {
            Some((raw, unwrapped)) => unwrapped + i64::from(point.end_ticks.wrapping_sub(raw) as i32),
            None => 0,
        };
        self.last_end = Some((point.end_ticks, end));
        self.blocks.push(sample_end as f64, end as f64);

        let lag = i64::from(point.sof_ticks.wrapping_sub(point.end_ticks) as i32);
        if lag.abs() > MAX_SOF_LAG_TICKS {
            return;
        }
        let sof = end + lag;
        // The 11-bit frame number wraps every 2048 frames: the ticks tell how many frames passed.
        let frame = match self.last_frame {
            Some((raw, unwrapped, ticks)) => {
                let expected = (sof - ticks) as f64 / TICKS_PER_FRAME;
                let step = f64::from(point.frame) - f64::from(raw);
                unwrapped + step + f64::from(FRAME_WRAP) * libm::round((expected - step) / f64::from(FRAME_WRAP))
            }
            None => f64::from(point.frame),
        };
        self.last_frame = Some((point.frame, frame, sof));
        match self.first_frame {
            None => self.first_frame = Some((frame, sof)),
            Some((first, first_ticks)) if frame - first >= RATE_FRAMES => {
                self.ticks_per_frame = (sof - first_ticks) as f64 / (frame - first);
            }
            Some(_) => {}
        }
        self.frames.push(frame, sof as f64);
    }

    /// Shared time of a microphone sample (a fractional sample count) in frames, on the unwrapped
    /// frame count of this board.
    pub fn frames(&self, sample: f64) -> Option<f64> {
        if !self.ready() {
            return None;
        }
        let (sample_centre, end_centre) = self.blocks.centre();
        let ticks = end_centre + TICKS_PER_SAMPLE * (sample - sample_centre);
        let (frame_centre, sof_centre) = self.frames.centre();
        Some(frame_centre + (ticks - sof_centre) / self.ticks_per_frame)
    }

    /// Shared time of a microphone sample modulo 2048 frames, in units of 1/65536 frame.
    pub fn time(&self, sample: f64) -> Option<u32> {
        self.frames(sample).map(fixed_time)
    }
}

/// A time in frames as a fixed-point time modulo 2048 frames, in units of 1/65536 frame.
pub fn fixed_time(frames: f64) -> u32 {
    let period = f64::from(FRAME_WRAP);
    let wrapped = frames - period * libm::floor(frames / period);
    // The rounding can give exactly one period: the mask brings it back to zero.
    (libm::round(wrapped * FIXED_PER_FRAME) as u32) & (FRAME_WRAP * 65_536 - 1)
}

/// `later - earlier` in milliseconds for two fixed-point shared times, from -1024 ms to 1024 ms.
pub fn difference_ms(later: u32, earlier: u32) -> f64 {
    let period = (FRAME_WRAP * 65_536) as i64;
    let mut difference = i64::from(later) - i64::from(earlier);
    if difference >= period / 2 {
        difference -= period;
    } else if difference < -period / 2 {
        difference += period;
    }
    difference as f64 / FIXED_PER_FRAME
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A board whose crystal runs `ppm` fast against the clock of the host. Its timer shows
    /// `start_ticks` and its microphone starts `first_ms` after the host time zero. The microphone and
    /// the timer use the same crystal, so one sample is exactly 1000 ticks.
    struct Board {
        ppm: f64,
        start_ticks: u32,
        first_ms: f64,
    }

    impl Board {
        /// Timer ticks in one millisecond of host time.
        fn rate(&self) -> f64 {
            16_000.0 * (1.0 + self.ppm * 1e-6)
        }

        /// Fractional sample count of the microphone at a host time.
        fn sample(&self, host_ms: f64) -> f64 {
            (host_ms - self.first_ms) * self.rate() / 1000.0
        }

        /// The clock after `blocks` microphone blocks. The frame number is `start_frame` at host time zero.
        fn clock(&self, start_frame: u64, blocks: u64) -> SharedClock {
            let mut clock = SharedClock::new();
            let ticks = |host_ms: f64| self.start_ticks.wrapping_add((host_ms * self.rate()) as u64 as u32);
            for block in 0..blocks {
                let end_ms = self.first_ms + 256_000.0 * (block + 1) as f64 / self.rate();
                // The latest SOF packet is 0.3 ms to 1.3 ms before the end of the block.
                let frame = libm::floor(end_ms - 0.3);
                clock.push(
                    256 * (block + 1),
                    &SyncPoint {
                        end_ticks: ticks(end_ms),
                        frame: ((start_frame + frame as u64) % 2048) as u16,
                        sof_ticks: ticks(frame),
                    },
                );
            }
            clock
        }
    }

    #[test]
    fn two_boards_give_the_same_time_for_the_same_instant() {
        // 400 s: the ticks wrap (268 s) and the frame number wraps many times.
        let blocks = 25_000;
        let a = Board { ppm: 30.0, start_ticks: 4_000_000_000, first_ms: 0.0 };
        let b = Board { ppm: -45.0, start_ticks: 123, first_ms: 5.25 };
        // The two boards count the frames from different starts: a whole number of periods apart.
        let (clock_a, clock_b) = (a.clock(100, blocks), b.clock(100 + 3 * 2048, blocks));
        assert!((clock_a.ticks_per_frame() - 16_000.48).abs() < 0.01);
        assert!((clock_b.ticks_per_frame() - 15_999.28).abs() < 0.01);
        for age_ms in [20.0, 100.0, 400.0] {
            let instant = 16.0 * blocks as f64 - age_ms;
            let time_a = clock_a.time(a.sample(instant)).unwrap();
            let same = clock_b.time(b.sample(instant)).unwrap();
            let later = clock_b.time(b.sample(instant + 5.25)).unwrap();
            // One timer tick is 0.0000625 ms.
            assert!(difference_ms(same, time_a).abs() < 0.0002, "{}", difference_ms(same, time_a));
            assert!((difference_ms(later, time_a) - 5.25).abs() < 0.0002);
            assert!((difference_ms(time_a, later) + 5.25).abs() < 0.0002);
        }
    }

    #[test]
    fn the_difference_wraps_at_half_a_period() {
        let near_end = fixed_time(2047.75);
        let near_start = fixed_time(0.5);
        assert_eq!(difference_ms(near_start, near_end), 0.75);
        assert_eq!(difference_ms(near_end, near_start), -0.75);
        assert_eq!(fixed_time(2048.0 * 7.0 + 3.0), fixed_time(3.0));
        assert_eq!(fixed_time(-1.0), fixed_time(2047.0));
    }

    #[test]
    fn a_clock_without_sync_points_gives_no_time() {
        let board = Board { ppm: 0.0, start_ticks: 0, first_ms: 0.0 };
        let mut clock = board.clock(0, 3);
        assert!(clock.time(100.0).is_none());
        clock = board.clock(0, 8);
        assert!(clock.time(100.0).is_some());
        clock.audio_gap();
        assert!(clock.time(100.0).is_none());
    }
}
