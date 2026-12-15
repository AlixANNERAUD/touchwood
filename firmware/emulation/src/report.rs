//! The host reads the text after the final status write.

use core::fmt::{self, Write};
use core::sync::atomic::{compiler_fence, Ordering};

#[no_mangle]
static mut BENCH_STATUS: u32 = 0;
#[no_mangle]
static mut BENCH_OUTPUT: [u8; 8192] = [0; 8192];

struct Report(usize);

impl Write for Report {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        // SAFETY: the firmware has one thread and no interrupts. Each write
        // ends before the host reads the report.
        let output = unsafe { &mut *core::ptr::addr_of_mut!(BENCH_OUTPUT) };
        let end = self.0 + text.len();
        output
            .get_mut(self.0..end)
            .ok_or(fmt::Error)?
            .copy_from_slice(text.as_bytes());
        self.0 = end;
        Ok(())
    }
}

pub fn line(arguments: fmt::Arguments<'_>) {
    static mut REPORT: Report = Report(0);
    // SAFETY: only the main thread writes. Formatting uses primitive values.
    let report = unsafe { &mut *core::ptr::addr_of_mut!(REPORT) };
    if report
        .write_fmt(arguments)
        .and_then(|_| report.write_char('\n'))
        .is_err()
    {
        finish(2);
    }
}

pub fn finish(status: u32) -> ! {
    compiler_fence(Ordering::Release);
    // SAFETY: the host stops the processor on this write.
    unsafe { core::ptr::addr_of_mut!(BENCH_STATUS).write_volatile(status) };
    loop {
        core::hint::spin_loop();
    }
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo<'_>) -> ! {
    line(format_args!("panic {info}"));
    finish(3)
}
