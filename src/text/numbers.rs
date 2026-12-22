//! English cardinal numbers, spelled the way ICU's `en_US` spell-out does.

const ONES: [&str; 20] = [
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
const TENS: [&str; 8] = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const SCALES: [(u64, &str); 4] =
    [(1_000_000_000_000, "trillion"), (1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")];

/// `1234` → `"one thousand two hundred thirty-four"`.
pub fn spell_out(n: u64) -> String {
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let tens = TENS[(n / 10) as usize - 2];
        return match n % 10 {
            0 => tens.to_string(),
            ones => format!("{tens}-{}", ONES[ones as usize]),
        };
    }
    if n < 1_000 {
        return join(n / 100, "hundred", n % 100);
    }
    let &(size, name) = SCALES.iter().find(|(size, _)| n >= *size).unwrap_or(&SCALES[3]);
    join(n / size, name, n % size)
}

fn join(count: u64, unit: &str, rest: u64) -> String {
    let head = format!("{} {unit}", spell_out(count));
    if rest == 0 { head } else { format!("{head} {}", spell_out(rest)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spells_like_icu() {
        for (n, words) in [
            (0, "zero"),
            (7, "seven"),
            (15, "fifteen"),
            (20, "twenty"),
            (21, "twenty-one"),
            (100, "one hundred"),
            (105, "one hundred five"),
            (1234, "one thousand two hundred thirty-four"),
            (2026, "two thousand twenty-six"),
            (1_000_000, "one million"),
            (
                999_999_999_999,
                "nine hundred ninety-nine billion nine hundred ninety-nine million nine hundred ninety-nine thousand nine hundred ninety-nine",
            ),
        ] {
            assert_eq!(spell_out(n), words);
        }
    }
}
