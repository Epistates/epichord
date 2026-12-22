//! A `tokenizer.json` reader for the SentencePiece-style BPE tokenizers of Cohere Transcribe: the
//! normalizer chain (precompiled charsmap, prepend, replace, strip), byte-fallback BPE and the
//! `▁` decoder. It covers what the transcript and alignment tokenizers use, not every Hugging
//! Face tokenizer.

use std::collections::HashMap;

use regex::Regex;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::error::{Error, Result};

/// SentencePiece's word-start marker.
pub(crate) const WORD_START: char = '▁';

/// A BPE tokenizer with its normalizer and decoder.
pub(crate) struct Tokenizer {
    pieces: Vec<String>,
    special: Vec<bool>,
    ids: HashMap<String, i32>,
    merges: HashMap<(i32, i32), (usize, i32)>,
    bytes: Option<[i32; 256]>,
    unk: Option<i32>,
    normalizers: Vec<Normalizer>,
}

fn bad(message: impl std::fmt::Display) -> Error {
    Error::checkpoint(format!("tokenizer.json: {message}"))
}

impl Tokenizer {
    /// Parse a `tokenizer.json` holding a BPE model.
    pub(crate) fn from_json(bytes: &[u8]) -> Result<Self> {
        let json: Value = serde_json::from_slice(bytes)?;
        let model = &json["model"];
        if model["type"].as_str() != Some("BPE") {
            return Err(bad("only BPE models are supported"));
        }
        let vocab = model["vocab"].as_object().ok_or_else(|| bad("missing vocab"))?;
        let mut ids = HashMap::with_capacity(vocab.len());
        for (piece, id) in vocab {
            let id = id.as_i64().and_then(|id| i32::try_from(id).ok()).ok_or_else(|| bad("invalid id"))?;
            ids.insert(piece.clone(), id);
        }
        let mut added = Vec::new();
        for token in json["added_tokens"].as_array().into_iter().flatten() {
            let (Some(content), Some(id)) = (token["content"].as_str(), token["id"].as_i64()) else {
                return Err(bad("invalid added token"));
            };
            let id = i32::try_from(id).map_err(|_| bad("invalid id"))?;
            ids.insert(content.to_string(), id);
            added.push((id, token["special"].as_bool().unwrap_or(false)));
        }
        let size = ids.values().max().map_or(0, |&id| id as usize + 1);
        let mut pieces = vec![String::new(); size];
        for (piece, &id) in &ids {
            pieces[usize::try_from(id).map_err(|_| bad("negative id"))?] = piece.clone();
        }
        let mut special = vec![false; size];
        for (id, is_special) in added {
            special[id as usize] = is_special;
        }
        let mut merges = HashMap::new();
        for (rank, merge) in model["merges"].as_array().into_iter().flatten().enumerate() {
            let (a, b) = match merge {
                Value::String(pair) => pair.split_once(' ').ok_or_else(|| bad("invalid merge"))?,
                Value::Array(pair) if pair.len() == 2 => (
                    pair[0].as_str().ok_or_else(|| bad("invalid merge"))?,
                    pair[1].as_str().ok_or_else(|| bad("invalid merge"))?,
                ),
                _ => return Err(bad("invalid merge")),
            };
            let (Some(&left), Some(&right), Some(&merged)) = (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}")))
            else {
                return Err(bad(format!("merge {a} {b} is outside the vocabulary")));
            };
            merges.entry((left, right)).or_insert((rank, merged));
        }
        let bytes = if model["byte_fallback"].as_bool().unwrap_or(false) {
            let mut table = [0; 256];
            for (byte, slot) in table.iter_mut().enumerate() {
                *slot = *ids.get(&format!("<0x{byte:02X}>")).ok_or_else(|| bad("missing byte fallback token"))?;
            }
            Some(table)
        } else {
            None
        };
        let unk = model["unk_token"].as_str().and_then(|unk| ids.get(unk).copied());
        let normalizers = Normalizer::parse(&json["normalizer"])?;
        Ok(Self { pieces, special, ids, merges, bytes, unk, normalizers })
    }

    /// Number of ids.
    pub(crate) fn len(&self) -> usize {
        self.pieces.len()
    }

    /// The id of a vocabulary piece or added token.
    pub(crate) fn id(&self, piece: &str) -> Option<i32> {
        self.ids.get(piece).copied()
    }

    /// The piece of an id.
    pub(crate) fn piece(&self, id: i32) -> Option<&str> {
        usize::try_from(id).ok().and_then(|i| self.pieces.get(i)).map(String::as_str)
    }

    /// Apply the normalizer chain.
    pub(crate) fn normalize(&self, text: &str) -> String {
        self.normalizers.iter().fold(text.to_string(), |text, normalizer| normalizer.apply(&text))
    }

    /// Normalize and split `text` into BPE ids. Added tokens are not matched in the text.
    pub(crate) fn encode(&self, text: &str) -> Vec<i32> {
        let normalized = self.normalize(text);
        let mut symbols = Vec::with_capacity(normalized.len());
        let mut buffer = [0; 4];
        for c in normalized.chars() {
            if let Some(&id) = self.ids.get(c.encode_utf8(&mut buffer) as &str) {
                symbols.push(id);
            } else if let Some(table) = &self.bytes {
                symbols.extend(c.encode_utf8(&mut buffer).bytes().map(|b| table[b as usize]));
            } else if let Some(unk) = self.unk
                && symbols.last() != Some(&unk)
            {
                symbols.push(unk);
            }
        }
        // Merge the lowest-ranked pair, leftmost first, until none applies.
        loop {
            let best = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(i, pair)| self.merges.get(&(pair[0], pair[1])).map(|&(rank, id)| (rank, i, id)))
                .min();
            let Some((_, i, id)) = best else { break };
            symbols.splice(i..i + 2, [id]);
        }
        symbols
    }

    /// The pieces of [`encode`](Self::encode).
    pub(crate) fn tokenize(&self, text: &str) -> Vec<String> {
        self.encode(text).into_iter().filter_map(|id| self.piece(id).map(str::to_string)).collect()
    }

    /// Whether an id is a special (control) token, skipped when decoding.
    pub(crate) fn is_special(&self, id: i32) -> bool {
        usize::try_from(id).ok().and_then(|i| self.special.get(i)).copied().unwrap_or(false)
    }

    /// Turn ids into trimmed text, skipping special tokens. `<0xNN>` pieces are raw bytes.
    pub(crate) fn decode(&self, ids: &[i32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            let piece = self.piece(id).ok_or_else(|| Error::invalid(format!("Unexpected token {id}")))?;
            if !self.is_special(id) {
                push_piece(&mut bytes, piece);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).trim().to_string())
    }

    /// One piece as text, like `convert_tokens_to_string([piece])`: one leading space is dropped.
    pub(crate) fn piece_text(piece: &str) -> String {
        let mut bytes = Vec::new();
        push_piece(&mut bytes, piece);
        let text = String::from_utf8_lossy(&bytes);
        text.strip_prefix(' ').unwrap_or(&text).to_string()
    }
}

/// The bytes a piece decodes to, before trimming.
#[cfg(all(test, not(epichord_onnx)))]
pub(crate) fn piece_bytes(piece: &str) -> Vec<u8> {
    let mut bytes = Vec::new();
    push_piece(&mut bytes, piece);
    bytes
}

fn push_piece(bytes: &mut Vec<u8>, piece: &str) {
    match byte_token(piece) {
        Some(byte) => bytes.push(byte),
        None => bytes.extend(piece.replace(WORD_START, " ").bytes()),
    }
}

fn byte_token(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// One step of a normalizer chain.
enum Normalizer {
    Precompiled(Charsmap),
    Prepend(String),
    Replace(Pattern, String),
    Strip { left: bool, right: bool },
    Nfc,
    Nfkc,
    Nfd,
    Nfkd,
    Lowercase,
}

impl Normalizer {
    fn parse(value: &Value) -> Result<Vec<Self>> {
        Ok(match value["type"].as_str() {
            None => Vec::new(),
            Some("Sequence") => {
                let mut out = Vec::new();
                for step in value["normalizers"].as_array().into_iter().flatten() {
                    out.extend(Self::parse(step)?);
                }
                out
            }
            Some("Precompiled") => {
                let encoded = value["precompiled_charsmap"].as_str().unwrap_or_default();
                if encoded.is_empty() { Vec::new() } else { vec![Self::Precompiled(Charsmap::new(&base64(encoded)?)?)] }
            }
            Some("Prepend") => vec![Self::Prepend(value["prepend"].as_str().unwrap_or_default().to_string())],
            Some("Replace") => {
                let content = value["content"].as_str().unwrap_or_default().to_string();
                let pattern = &value["pattern"];
                let pattern = if let Some(text) = pattern["String"].as_str() {
                    Pattern::Literal(text.to_string())
                } else if let Some(regex) = pattern["Regex"].as_str() {
                    Pattern::regex(regex)?
                } else {
                    return Err(bad("invalid Replace pattern"));
                };
                vec![Self::Replace(pattern, content)]
            }
            Some("Strip") => vec![Self::Strip {
                left: value["strip_left"].as_bool().unwrap_or(true),
                right: value["strip_right"].as_bool().unwrap_or(true),
            }],
            Some("NFC") => vec![Self::Nfc],
            Some("NFKC") => vec![Self::Nfkc],
            Some("NFD") => vec![Self::Nfd],
            Some("NFKD") => vec![Self::Nfkd],
            Some("Lowercase") => vec![Self::Lowercase],
            Some(other) => return Err(bad(format!("unsupported normalizer {other}"))),
        })
    }

    fn apply(&self, text: &str) -> String {
        match self {
            Self::Precompiled(map) => map.normalize(text),
            Self::Prepend(prefix) if !text.is_empty() => format!("{prefix}{text}"),
            Self::Prepend(_) => String::new(),
            Self::Replace(pattern, content) => pattern.replace(text, content),
            Self::Strip { left, right } => {
                let text = if *left { text.trim_start() } else { text };
                (if *right { text.trim_end() } else { text }).to_string()
            }
            Self::Nfc => text.nfc().collect(),
            Self::Nfkc => text.nfkc().collect(),
            Self::Nfd => text.nfd().collect(),
            Self::Nfkd => text.nfkd().collect(),
            Self::Lowercase => text.to_lowercase(),
        }
    }
}

/// A `Replace` pattern. Regexes with lookarounds, which the `regex` crate lacks, are supported
/// when every alternative matches one character guarded by one-character lookarounds, as in
/// `(?<=[\p{Nd}])\x{066B}(?=[\p{Nd}])`.
enum Pattern {
    Literal(String),
    Regex(Regex),
    Chars(Vec<Alternative>),
}

/// One alternative of a [`Pattern::Chars`]: a character class with optional lookarounds.
struct Alternative {
    behind: Option<(bool, Regex)>,
    core: Regex,
    ahead: Option<(bool, Regex)>,
}

fn whole(class: &str) -> Result<Regex> {
    Regex::new(&format!("^(?:{class})$")).map_err(|e| bad(format!("unsupported regex {class}: {e}")))
}

impl Pattern {
    fn regex(source: &str) -> Result<Self> {
        if let Ok(regex) = Regex::new(source) {
            return Ok(Self::Regex(regex));
        }
        let mut alternatives = Vec::new();
        for part in split_top(source, '|') {
            let mut rest = part;
            let mut behind = None;
            for (prefix, positive) in [("(?<=", true), ("(?<!", false)] {
                if let Some(tail) = rest.strip_prefix(prefix) {
                    let end = closing(tail).ok_or_else(|| bad(format!("unsupported regex {source}")))?;
                    behind = Some((positive, whole(&tail[..end])?));
                    rest = &tail[end + 1..];
                }
            }
            let mut ahead = None;
            for (marker, positive) in [("(?=", true), ("(?!", false)] {
                if let Some(start) = rest.rfind(marker)
                    && rest.ends_with(')')
                    && closing(&rest[start + 3..]) == Some(rest.len() - start - 4)
                {
                    ahead = Some((positive, whole(&rest[start + 3..rest.len() - 1])?));
                    rest = &rest[..start];
                }
            }
            alternatives.push(Alternative { behind, core: whole(rest)?, ahead });
        }
        Ok(Self::Chars(alternatives))
    }

    fn replace(&self, text: &str, content: &str) -> String {
        match self {
            Self::Literal(from) => text.replace(from.as_str(), content),
            Self::Regex(regex) => regex.replace_all(text, regex::NoExpand(content)).into_owned(),
            Self::Chars(alternatives) => {
                let chars: Vec<char> = text.chars().collect();
                let test = |guard: &Option<(bool, Regex)>, c: Option<char>| match guard {
                    None => true,
                    Some((positive, class)) => {
                        let hit = c.is_some_and(|c| class.is_match(c.encode_utf8(&mut [0; 4])));
                        hit == *positive
                    }
                };
                let mut out = String::with_capacity(text.len());
                for (i, &c) in chars.iter().enumerate() {
                    let before = i.checked_sub(1).map(|j| chars[j]);
                    let after = chars.get(i + 1).copied();
                    let hit = alternatives.iter().any(|alt| {
                        alt.core.is_match(c.encode_utf8(&mut [0; 4]))
                            && test(&alt.behind, before)
                            && test(&alt.ahead, after)
                    });
                    if hit { out.push_str(content) } else { out.push(c) }
                }
                out
            }
        }
    }
}

/// Split at `separator` outside groups, classes and escapes.
fn split_top(source: &str, separator: char) -> Vec<&str> {
    let (mut parts, mut start, mut depth, mut class, mut escaped) = (Vec::new(), 0, 0i32, 0i32, false);
    for (i, c) in source.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '[' => class += 1,
            ']' if class > 0 => class -= 1,
            '(' if class == 0 => depth += 1,
            ')' if class == 0 => depth -= 1,
            c if c == separator && depth == 0 && class == 0 => {
                parts.push(&source[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&source[start..]);
    parts
}

/// Byte index of the `)` closing a group whose body starts `text`.
fn closing(text: &str) -> Option<usize> {
    let (mut depth, mut class, mut escaped) = (0i32, 0i32, false);
    for (i, c) in text.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '[' => class += 1,
            ']' if class > 0 => class -= 1,
            '(' if class == 0 => depth += 1,
            ')' if class == 0 && depth == 0 => return Some(i),
            ')' if class == 0 => depth -= 1,
            _ => {}
        }
    }
    None
}

/// SentencePiece's precompiled normalization map: a double-array trie over UTF-8 prefixes
/// pointing into a table of NUL-terminated replacements.
struct Charsmap {
    trie: Vec<u32>,
    normalized: Vec<u8>,
}

impl Charsmap {
    fn new(blob: &[u8]) -> Result<Self> {
        let size = blob.get(..4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
        let size = size.filter(|&s| s % 4 == 0 && 4 + s <= blob.len()).ok_or_else(|| bad("invalid charsmap"))?;
        let trie = blob[4..4 + size].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        Ok(Self { trie, normalized: blob[4 + size..].to_vec() })
    }

    /// The replacement for the shortest prefix of `key` in the trie.
    fn transform(&self, key: &str) -> Option<&str> {
        let unit = |pos: usize| self.trie.get(pos).copied();
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let mut pos = offset(unit(0)?);
        for &c in key.as_bytes() {
            if c == 0 {
                break;
            }
            pos ^= c as usize;
            let u = unit(pos)?;
            if u & ((1 << 31) | 0xFF) != c as u32 {
                return None;
            }
            pos ^= offset(u);
            if (u >> 8) & 1 == 1 {
                let start = (unit(pos)? & ((1 << 31) - 1)) as usize;
                let tail = self.normalized.get(start..)?;
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                return std::str::from_utf8(&tail[..end]).ok();
            }
        }
        None
    }

    fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for grapheme in text.graphemes(true) {
            if grapheme.len() < 6
                && let Some(replacement) = self.transform(grapheme)
            {
                out.push_str(replacement);
                continue;
            }
            for (i, c) in grapheme.char_indices() {
                let part = &grapheme[i..i + c.len_utf8()];
                out.push_str(self.transform(part).unwrap_or(part));
            }
        }
        out
    }
}

/// Decode standard base64.
fn base64(text: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0);
    for c in text.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=') {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(bad("invalid base64")),
        };
        acc = (acc << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_base64() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGk").unwrap(), b"hi");
    }

    #[test]
    fn emulates_one_character_lookarounds() {
        let pattern = Pattern::regex(r"[[\p{C}\p{P}\p{S}]&&[^.]]|\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\.").unwrap();
        assert_eq!(pattern.replace("U.S. 3.14, a.b!", ""), "US 3.14 ab");
        let pattern = Pattern::regex(r"(?<=[\p{Nd}\p{No}])\x{066B}(?=[\p{Nd}\p{No}])").unwrap();
        assert_eq!(pattern.replace("٣٫١٤ ٫", "."), "٣.١٤ ٫");
    }

    #[test]
    fn single_pieces_drop_one_leading_space() {
        assert_eq!(Tokenizer::piece_text("▁Straße"), "Straße");
        assert_eq!(Tokenizer::piece_text("▁"), "");
        assert_eq!(Tokenizer::piece_text("<0x41>"), "A");
    }
}
