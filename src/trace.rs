//! Optional frame-correlated JSONL diagnostics.
//!
//! Tracing is disabled unless `KYTY_NEO_TRACE` is set. The value is a base path;
//! this module appends `.native.jsonl`. `neo-renderer` installs the current frame
//! ID before issuing guest work. Events record observed submission/fence times,
//! not claims about GPU utilization.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const CLOCK_MONOTONIC: i32 = 1;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

unsafe extern "C" {
    fn clock_gettime(clock_id: i32, tp: *mut Timespec) -> i32;
}

fn monotonic_ns() -> u128 {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // CLOCK_MONOTONIC is the same time base as libstdc++'s std::chrono::steady_clock.
    if unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) } != 0 {
        return 0;
    }
    (ts.tv_sec.max(0) as u128) * 1_000_000_000 + ts.tv_nsec.max(0) as u128
}

static FRAME_ID: AtomicU64 = AtomicU64::new(0);
static WRITER: OnceLock<Mutex<Option<BufWriter<File>>>> = OnceLock::new();

fn trace_path() -> Option<String> {
    let base = std::env::var("KYTY_NEO_TRACE").ok()?;
    if base.is_empty() {
        return None;
    }
    let stem = base.strip_suffix(".jsonl").unwrap_or(&base);
    Some(format!("{stem}.native.jsonl"))
}

fn writer() -> &'static Mutex<Option<BufWriter<File>>> {
    WRITER.get_or_init(|| {
        let file = trace_path().and_then(|path| File::create(path).ok());
        Mutex::new(file.map(BufWriter::new))
    })
}

/// Set the frame associated with subsequent native submission events.
pub fn set_frame(frame_id: u64) {
    FRAME_ID.store(frame_id, Ordering::Relaxed);
}

/// Current frame ID, or zero when no frame has been selected.
pub fn frame() -> u64 {
    FRAME_ID.load(Ordering::Relaxed)
}

/// Append one event to the native trace, attributed to `frame_id`.
pub fn event_for_frame(frame_id: u64, event: &str, fields: &str) {
    let Ok(mut guard) = writer().lock() else {
        return;
    };
    let Some(out) = guard.as_mut() else {
        return;
    };
    let ts_ns = monotonic_ns();
    let pid = std::process::id();
    if fields.is_empty() {
        let _ = writeln!(
            out,
            "{{\"ts_ns\":{ts_ns},\"pid\":{pid},\"stream\":\"native\",\"frame_id\":{frame_id},\"event\":\"{event}\"}}"
        );
    } else {
        let _ = writeln!(
            out,
            "{{\"ts_ns\":{ts_ns},\"pid\":{pid},\"stream\":\"native\",\"frame_id\":{frame_id},\"event\":\"{event}\",{fields}}}"
        );
    }
    let _ = out.flush();
}

/// Append one event using the currently selected frame.
pub fn event(event: &str, fields: &str) {
    event_for_frame(frame(), event, fields);
}

/// True when the trace file was successfully opened.
pub fn enabled() -> bool {
    writer().lock().is_ok_and(|guard| guard.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_id_round_trips_without_a_trace_file() {
        set_frame(42);
        assert_eq!(frame(), 42);
        event("test_event", "\"value\":7");
        set_frame(0);
        assert_eq!(frame(), 0);
    }

    #[test]
    fn monotonic_clock_is_available() {
        assert!(monotonic_ns() > 0);
    }
}