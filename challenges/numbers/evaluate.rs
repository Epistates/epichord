#![allow(dead_code)]
#[path = "../../src/text/numbers.rs"]
mod candidate;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static HEAP: Counter = Counter;

// SAFETY: forward each allocation unchanged to System. Atomic increments
// neither allocate nor unwind. Count the full new size on reallocation.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, n: usize) -> *mut u8 {
        BYTES.fetch_add(n, Relaxed);
        unsafe { System.realloc(p, layout, n) }
    }
}

// Build expected text independently, one three-digit group at a time.
// The English front end spells up to twelve digits as a cardinal.
fn expected(n: u64) -> String {
    const SMALL: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
    if n == 0 {
        return "zero".into();
    }
    let mut words = Vec::new();
    for (power, suffix) in ["", "thousand", "million", "billion"].into_iter().enumerate().rev() {
        let group = (n / 1000_u64.pow(power as u32) % 1000) as usize;
        if group == 0 {
            continue;
        }
        if group >= 100 {
            words.push(format!("{} hundred", SMALL[group / 100]));
        }
        let tail = group % 100;
        match tail {
            0 => {}
            1..=19 => words.push(SMALL[tail].into()),
            _ if tail % 10 == 0 => words.push(TENS[tail / 10].into()),
            _ => words.push(format!("{}-{}", TENS[tail / 10], SMALL[tail % 10])),
        }
        if !suffix.is_empty() {
            words.push(suffix.into());
        }
    }
    words.join(" ")
}

fn main() {
    let mut score = 0;
    let mut check = |n| {
        let reference = expected(n);
        let before = BYTES.load(Relaxed);
        let actual = candidate::spell_out(std::hint::black_box(n));
        score += BYTES.load(Relaxed) - before;
        assert_eq!(actual, reference, "incorrect spelling for {n}");
    };
    for n in 0..=999 {
        check(n);
    }
    for scale in [1_000, 1_000_000, 1_000_000_000] {
        for n in [scale - 1, scale, scale + 1, 101 * scale + 20, 999 * scale + 999] {
            check(n);
        }
    }
    // Fixed sequence spanning years, prices and larger numbers with internal zeros.
    let mut state = 42_u64;
    for _ in 0..256 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        for limit in [10_000, 1_000_000, 1_000_000_000, 1_000_000_000_000] {
            check(state % limit);
        }
    }
    check(999_999_999_999);
    println!("{{\"score\":{score}}}");
}
