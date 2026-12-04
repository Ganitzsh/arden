//! Where every thread is: `ARDEN_STACKS=<seconds>[,<seconds>...]` prints
//! each thread's unwound stack as `module+rva` that many seconds after
//! [`dump_stacks_on_schedule`], to find what a title waits on.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, ReadProcessMemory,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread, ResumeThread,
    SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

use crate::crash::{MAX_FRAMES, locate, unwind_copy};

/// The most of a stack copied for a walk ([rames_of]), and the zeros after.
const COPY_BYTES: usize = 512 << 10;
const COPY_SLACK: usize = 64 << 10;

thread_local! {
    /// A walking thread's copy of the stack it walks, made before any suspend.
    static COPY: std::cell::RefCell<Vec<u8>> = std::cell::RefCell::new(vec![0; COPY_BYTES + COPY_SLACK]);
}

/// Reads `ARDEN_STACKS` and, if set, starts a thread that prints every
/// thread's stack at each listed time (seconds from now).
pub fn dump_stacks_on_schedule() {
    let Ok(list) = std::env::var("ARDEN_STACKS") else {
        return;
    };
    let times = schedule(&list);
    let start = std::time::Instant::now();
    std::thread::spawn(move || {
        for at in times {
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            dump_stacks();
        }
    });
}

/// The times in a `ARDEN_STACKS` list (seconds, comma-separated), in
/// order. Negative times are now; times no `Duration` holds (`inf`, `NaN`,
/// `1e20`) are left out instead of panicking the dump thread.
fn schedule(list: &str) -> Vec<std::time::Duration> {
    let mut times: Vec<_> = list
        .split(',')
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .filter(|t| !t.is_nan())
        .filter_map(|t| std::time::Duration::try_from_secs_f64(t.max(0.0)).ok())
        .collect();
    times.sort();
    times
}

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

/// `GetThreadContext` wants a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// The ids of this process's threads but the caller's.
pub(crate) fn other_threads() -> Vec<u32> {
    // SAFETY: plain queries and a snapshot of this process's threads.
    let (me, process, snapshot) = unsafe {
        (
            GetCurrentThreadId(),
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return Vec::new();
    }
    let mut ids = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    ids
}

/// Prints every other thread's stack to stderr. Each thread is suspended
/// only while its context is read and unwound into a buffer allocated
/// beforehand (it may hold the heap lock).
pub fn dump_stacks() {
    let ids = other_threads();
    eprintln!("Arden: stacks of {} threads", ids.len());
    for id in ids {
        // SAFETY: opens a thread of our own process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        if thread.is_null() {
            continue;
        }
        let (frames, (priority, base, affinity)) = frames_of(thread);
        eprintln!(
            "  thread {id} \"{}\" start {} priority {priority} (base {base}) affinity {affinity:#x}",
            name_of(thread),
            locate(start_of(thread))
        );
        for (i, pc) in frames.into_iter().enumerate() {
            eprintln!("    #{i:<2} {}", locate(pc as usize));
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
    }
}

/// Every other thread's stack as log lines (as [`dump_stacks`] prints them).
fn stacks_lines() -> Vec<String> {
    let ids = other_threads();
    let mut lines = vec![format!("stacks of {} threads", ids.len())];
    for id in ids {
        // SAFETY: opens a thread of our own process.
        let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
        if thread.is_null() {
            continue;
        }
        let (frames, (priority, base, _)) = frames_of(thread);
        let mut line = format!("thread {id} \"{}\" prio {priority}/{base}:", name_of(thread));
        for pc in frames.into_iter().take(24) {
            line.push(' ');
            line.push_str(&locate(pc as usize));
        }
        lines.push(line);
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
    }
    lines
}

/// The process's page faults, working set and committed bytes, the PC's
/// free memory and free commit, and the process's CPU time (user, kernel;
/// 100 ns).
fn process_counters() -> [u64; 7] {
    /// `PROCESS_MEMORY_COUNTERS`.
    #[repr(C)]
    #[allow(dead_code)] // (the system's layout: not every field is read)
    #[derive(Default)]
    struct Counters {
        cb: u32,
        page_faults: u32,
        peak_ws: usize,
        ws: usize,
        quota: [usize; 4],
        /// The process's commit charge (its private bytes).
        pagefile: usize,
        peak_pagefile: usize,
    }
    /// `MEMORYSTATUSEX`.
    #[repr(C)]
    #[allow(dead_code)] // (the system's layout: not every field is read)
    #[derive(Default)]
    struct Status {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_commit: u64,
        avail_commit: u64,
        rest: [u64; 3],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32GetProcessMemoryInfo(process: HANDLE, counters: *mut Counters, cb: u32) -> i32;
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
        fn GetProcessTimes(process: HANDLE, a: *mut u64, b: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    }
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    let mut s = Status { length: size_of::<Status>() as u32, ..Default::default() };
    let (mut a, mut b, mut kernel, mut user) = (0, 0, 0, 0);
    // SAFETY: our own process and sized structures.
    unsafe {
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb);
        GlobalMemoryStatusEx(&mut s);
        GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut kernel, &mut user);
    }
    [u64::from(c.page_faults), c.ws as u64, c.pagefile as u64, s.avail_phys, user, kernel, s.avail_commit]
}

/// Diagnostics: when no frame begins for `ARDEN_STALL_MS` (1000; 0: off),
/// logs once what the process is doing: its page faults, working set,
/// private bytes and CPU time over the stall so far, the PC's free memory,
/// `note()` (the submitting thread's job and stage), and every thread's
/// stack; again (counters and stacks) at three times the limit, and when
/// frames come again, the stall's length. Tells a paging storm (faults,
/// working set falling), a lock or a long job (one stack the same in both
/// dumps, the others waiting behind it) and a spin (CPU time with few faults)
/// apart.
pub fn watch_stalls(frames: fn() -> u64, note: fn() -> String) {
    let limit_ms: u64 = std::env::var("ARDEN_STALL_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000);
    if limit_ms == 0 {
        return;
    }
    let _ = std::thread::Builder::new().name("arden-stall-watch".into()).spawn(move || {
        // (A quarter of the limit, 2 to 100 ms: with a limit of 45 ms the long frames of a moving
        // camera are caught, not only freezes; the parent fork's `stalls.py` sums the dumps.)
        let tick = std::time::Duration::from_millis((limit_ms / 4).clamp(2, 100));
        let mut last = (frames(), std::time::Instant::now(), process_counters());
        let mut dumps = 0;
        loop {
            std::thread::sleep(tick);
            let now = frames();
            // (Before the first frame: starting up, not a stall.)
            if now == 0 {
                last = (now, std::time::Instant::now(), last.2);
                continue;
            }
            if now != last.0 {
                let stalled = last.1.elapsed().as_millis() as u64;
                if dumps > 0 {
                    tracing::warn!(stalled_ms = stalled, frame = now, "stall watch: frames again");
                }
                last = (now, std::time::Instant::now(), process_counters());
                dumps = 0;
                continue;
            }
            let ms = last.1.elapsed().as_millis() as u64;
            if (dumps == 0 && ms >= limit_ms) || (dumps == 1 && ms >= 3 * limit_ms) {
                dumps += 1;
                let c = process_counters();
                let b = last.2;
                tracing::warn!(
                    stalled_ms = ms,
                    frame = now,
                    page_faults = c[0].wrapping_sub(b[0]) & u64::from(u32::MAX),
                    working_set_mb = c[1] >> 20,
                    working_set_was_mb = b[1] >> 20,
                    committed_mb = c[2] >> 20,
                    free_mb = c[3] >> 20,
                    commit_free_mb = c[6] >> 20,
                    user_ms = c[4].saturating_sub(b[4]) / 10_000,
                    kernel_ms = c[5].saturating_sub(b[5]) / 10_000,
                    note = %note(),
                    "stall watch: no frame begun"
                );
                for line in stacks_lines() {
                    tracing::warn!("stall watch: {line}");
                }
            }
        }
    });
}

/// The thread that is suspending another now ([`frames_of`]; 0: none).
/// The profiler, the scheduled dumps and the stall watch each suspend
/// threads: two of them suspending each other at once would both stay
/// suspended, with what each had suspended. One at a time, then; the
/// thread that holds it may take it again (a dump from the crash handler on
/// a thread that faulted inside).
static SUSPENDING: AtomicU32 = AtomicU32::new(0);

/// Holds [`SUSPENDING`] until dropped.
struct Suspending(bool);

impl Suspending {
    /// Waits for the other suspenders; `None` after 200 ms of them.
    fn take() -> Option<Suspending> {
        // SAFETY: a plain query.
        let me = unsafe { GetCurrentThreadId() };
        let start = std::time::Instant::now();
        loop {
            match SUSPENDING.compare_exchange(0, me, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => return Some(Suspending(true)),
                Err(holder) if holder == me => return Some(Suspending(false)),
                Err(_) if start.elapsed() > std::time::Duration::from_millis(200) => return None,
                Err(_) => std::thread::yield_now(),
            }
        }
    }
}

impl Drop for Suspending {
    fn drop(&mut self) {
        if self.0 {
            SUSPENDING.store(0, Ordering::Release);
        }
    }
}

/// The thread's frames and its current and base scheduling priority (0-31).
pub(crate) fn frames_of(thread: HANDLE) -> (Vec<u64>, (i32, i32, usize)) {
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    // The copy's buffer is made now, before the suspend below (a suspended
    // thread may hold the heap's lock).
    COPY.with(|_| ());
    let Some(_one) = Suspending::take() else {
        return (frames, (0, 0, 0));
    };
    let mut info: BasicInfo = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // Suspended first: a running thread may exit and free its TEB between
    // the query and the read below.
    // SAFETY: a thread of this process that is not this one.
    if unsafe { SuspendThread(thread) } == u32::MAX {
        return (frames, (0, 0, 0));
    }
    // SAFETY: writes `info`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || info.teb.is_null() {
        // SAFETY: suspended above.
        unsafe { ResumeThread(thread) };
        return (frames, (0, 0, 0));
    }
    // SAFETY: the TEB of a suspended thread of this process: its NT_TIB
    // holds the stack base at +8 and the stack limit at +0x10.
    let (high, low) = unsafe { (info.teb.add(1).read(), info.teb.add(2).read()) };
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    // (Local addition, port-3090.) The stack is copied while the thread is
    // suspended and unwound after the resume, in the copy (unwind_copy):
    // unwinding the live stack read pages the thread had not committed and
    // faulted. The read goes through the kernel, which fails where memory is
    // missing instead of faulting; the buffer was made before the suspend.
    let _ = (low, high);
    let copied = COPY.with(|copy| {
        let mut copy = copy.borrow_mut();
        let mut got = None;
        // SAFETY: reads and resumes the thread suspended above; nothing until
        // the resume allocates or takes a lock the thread could hold.
        unsafe {
            if GetThreadContext(thread, &mut context.0) != 0 {
                let rsp = context.0.Rsp as usize;
                let want = high.saturating_sub(rsp).min(COPY_BYTES);
                let mut read = 0usize;
                let ok = rsp >= low
                    && want > 0
                    && ReadProcessMemory(GetCurrentProcess(), rsp as *const c_void, copy.as_mut_ptr().cast(), want, &mut read) != 0;
                got = Some(if ok { want } else { read });
            }
            ResumeThread(thread);
        }
        if let Some(len) = got {
            copy[len..].fill(0);
            unwind_copy(context.0, &copy, len, &mut frames, MAX_FRAMES);
        }
        got.is_some()
    });
    let _ = copied;
    (frames, (info.priority, info.base_priority, info.affinity))
}

pub(crate) fn start_of(thread: HANDLE) -> usize {
    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    start
}

pub(crate) fn name_of(thread: HANDLE) -> String {
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast::<c_void>());
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_threads_stack_unwinds_to_its_start() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::spawn(move || {
            // SAFETY: plain query.
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            stop_rx.recv().ok();
        });
        let id = rx.recv().unwrap();
        // SAFETY: a thread of this process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        assert!(!thread.is_null());
        let (frames, _) = frames_of(thread);
        // Waiting in the kernel, several frames down from the thread start.
        assert!(frames.len() >= 3, "{frames:?}");
        assert!(start_of(thread) != 0);
        // SAFETY: opened above.
        unsafe { CloseHandle(thread) };
        dump_stacks();
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
    }

    /// Times no `Duration` holds are left out instead of panicking the dump
    /// thread (`from_secs_f64` panicked on `inf`); the rest come in order.
    #[test]
    fn schedules_skip_times_out_of_range() {
        let secs = |list| {
            schedule(list)
                .iter()
                .map(|d| d.as_secs_f64())
                .collect::<Vec<_>>()
        };
        assert_eq!(secs("30, 5,x,-2,inf,NaN,1e20"), [0.0, 5.0, 30.0]);
        assert!(schedule("").is_empty());
    }
}
