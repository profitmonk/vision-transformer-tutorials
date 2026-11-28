//! Text extraction and passage chunking.
//!
//! Extraction is pluggable behind [`Extractor`]. v1 ships [`TextExtractor`]
//! only (plain text and source code in UTF-8 or UTF-16). Planned extractors
//! (PDF text, OCR of images, audio transcripts, video keyframes) implement
//! the same trait; they return text plus an [`Encoding`] saying how passage
//! offsets map back to the original bytes.

/// How the extracted text relates to the file's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// The file *is* the text: passage offsets are byte offsets into the
    /// file, so a snippet is a verified range read of just that passage.
    Utf8,
    /// Text decoded from the file (UTF-16, or UTF-8 with a few invalid
    /// bytes replaced). Offsets are into the decoded text; a snippet decodes
    /// the whole file again.
    Utf8Lossy,
    Utf16Le,
    Utf16Be,
}

impl Encoding {
    pub fn as_str(self) -> &'static str {
        match self {
            Encoding::Utf8 => "utf8",
            Encoding::Utf8Lossy => "utf8-lossy",
            Encoding::Utf16Le => "utf16le",
            Encoding::Utf16Be => "utf16be",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "utf8" => Encoding::Utf8,
            "utf8-lossy" => Encoding::Utf8Lossy,
            "utf16le" => Encoding::Utf16Le,
            "utf16be" => Encoding::Utf16Be,
            _ => return None,
        })
    }
}

/// Why a file produced no text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    Binary,
    Media,
    TooLarge,
    Empty,
}

impl Skip {
    pub fn as_str(self) -> &'static str {
        match self {
            Skip::Binary => "binary",
            Skip::Media => "media",
            Skip::TooLarge => "too_large",
            Skip::Empty => "empty",
        }
    }
}

pub trait Extractor: Send + Sync {
    fn name(&self) -> &'static str;
    /// Decide from the name and the first bytes (≤ [`SNIFF_LEN`]) whether
    /// to read the whole file. Cheap: called for every new file.
    fn sniff(&self, name: &str, head: &[u8]) -> Result<(), Skip>;
    /// Extract text from the whole file.
    fn extract(&self, bytes: &[u8]) -> Result<(String, Encoding), Skip>;
}

pub const SNIFF_LEN: usize = 8192;

/// Extensions never treated as text, whatever their bytes look like.
const MEDIA_EXT: &[&str] = &[
    "png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff", "webp", "heic", "heif", "ico", "icns", "psd", "raw", "cr2", "nef",
    "mp3", "wav", "flac", "aac", "ogg", "m4a", "opus", "mp4", "mov", "mkv", "avi", "webm", "m4v",
    "pdf", "zip", "gz", "tgz", "bz2", "xz", "zst", "7z", "rar", "tar", "jar", "dmg", "iso", "whl",
    "so", "dylib", "dll", "exe", "o", "a", "lib", "class", "pyc", "wasm", "bin", "dat", "db", "sqlite",
    "safetensors", "pt", "pth", "ckpt", "onnx", "npy", "npz", "parquet", "arrow", "feather", "h5", "hdf5", "pb", "tflite", "gguf",
    "ttf", "otf", "woff", "woff2", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "key", "pages", "numbers",
];

/// Plain text and source code.
pub struct TextExtractor {
    pub max_bytes: u64,
}

fn ext_of(name: &str) -> String {
    name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default()
}

fn utf16_bom(b: &[u8]) -> Option<Encoding> {
    match b {
        [0xFF, 0xFE, ..] => Some(Encoding::Utf16Le),
        [0xFE, 0xFF, ..] => Some(Encoding::Utf16Be),
        _ => None,
    }
}

/// Text heuristic on a prefix: no NUL bytes, few control characters, and
/// (almost) valid UTF-8. A multi-byte sequence cut at the end is allowed.
fn looks_like_text(b: &[u8]) -> bool {
    if b.contains(&0) {
        return false;
    }
    let ctrl = b.iter().filter(|&&c| c < 0x20 && !matches!(c, b'\n' | b'\r' | b'\t' | 0x0c | 0x1b)).count();
    if ctrl * 100 > b.len() {
        return false;
    }
    invalid_utf8_bytes(b, true) * 100 <= b.len()
}

/// Count bytes that are not part of valid UTF-8.
fn invalid_utf8_bytes(mut b: &[u8], allow_cut_tail: bool) -> usize {
    let mut bad = 0;
    loop {
        match std::str::from_utf8(b) {
            Ok(_) => return bad,
            Err(e) => {
                let rest = &b[e.valid_up_to()..];
                match e.error_len() {
                    Some(n) => {
                        bad += n;
                        b = &rest[n..];
                    }
                    None => return if allow_cut_tail { bad } else { bad + rest.len() },
                }
            }
        }
    }
}

pub fn decode(bytes: &[u8], enc: Encoding) -> String {
    match enc {
        Encoding::Utf8 | Encoding::Utf8Lossy => String::from_utf8_lossy(bytes).into_owned(),
        Encoding::Utf16Le | Encoding::Utf16Be => {
            let body = &bytes[2.min(bytes.len())..];
            let units = body.chunks_exact(2).map(|c| {
                if enc == Encoding::Utf16Le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) }
            });
            char::decode_utf16(units).map(|r| r.unwrap_or('\u{FFFD}')).collect()
        }
    }
}

impl Extractor for TextExtractor {
    fn name(&self) -> &'static str {
        "text"
    }

    fn sniff(&self, name: &str, head: &[u8]) -> Result<(), Skip> {
        if MEDIA_EXT.contains(&ext_of(name).as_str()) {
            return Err(Skip::Media);
        }
        if head.is_empty() {
            return Err(Skip::Empty);
        }
        if utf16_bom(head).is_some() || looks_like_text(head) {
            Ok(())
        } else {
            Err(Skip::Binary)
        }
    }

    fn extract(&self, bytes: &[u8]) -> Result<(String, Encoding), Skip> {
        if bytes.len() as u64 > self.max_bytes {
            return Err(Skip::TooLarge);
        }
        if let Some(enc) = utf16_bom(bytes) {
            return Ok((decode(bytes, enc), enc));
        }
        if bytes.contains(&0) {
            return Err(Skip::Binary);
        }
        match std::str::from_utf8(bytes) {
            Ok(s) => Ok((s.to_string(), Encoding::Utf8)),
            // Latin-1 and friends: index if the damage is small.
            Err(_) if invalid_utf8_bytes(bytes, false) * 100 <= bytes.len() => {
                Ok((String::from_utf8_lossy(bytes).into_owned(), Encoding::Utf8Lossy))
            }
            Err(_) => Err(Skip::Binary),
        }
    }
}

// ---------- Chunking ----------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Passage {
    /// Byte range in the extracted text.
    pub start: usize,
    pub end: usize,
    /// 1-based line number of `start`.
    pub line: u32,
}

/// Split text into passages of about `target` bytes, ending at line breaks
/// where possible, each overlapping the previous one by about `overlap`
/// bytes (whole lines). Lines longer than `target` are split at character
/// boundaries.
pub fn chunk(text: &str, target: usize, overlap: usize) -> Vec<Passage> {
    // Line start offsets.
    let mut starts = vec![0usize];
    starts.extend(text.match_indices('\n').map(|(i, _)| i + 1).filter(|&i| i < text.len()));
    let mut out = Vec::new();
    let mut li = 0; // index into starts of the current passage start
    let mut pos = 0; // byte position of the current passage start (may be mid-line)
    while pos < text.len() {
        let mut end = pos + target;
        if end >= text.len() {
            end = text.len();
        } else {
            // Prefer the last line break within (pos + target/2, pos + target].
            let window = &text.as_bytes()[pos + target / 2..end];
            match window.iter().rposition(|&b| b == b'\n') {
                Some(i) => end = pos + target / 2 + i + 1,
                None => {
                    while !text.is_char_boundary(end) {
                        end -= 1;
                    }
                }
            }
        }
        while li + 1 < starts.len() && starts[li + 1] <= pos {
            li += 1;
        }
        out.push(Passage { start: pos, end, line: li as u32 + 1 });
        if end >= text.len() {
            break;
        }
        // Next passage starts at a line start about `overlap` before `end`,
        // but always after `pos`.
        let want = end.saturating_sub(overlap);
        let next = match starts.binary_search(&want) {
            Ok(i) => starts[i],
            Err(i) => starts.get(i).copied().unwrap_or(end),
        };
        pos = if next > pos && next < end { next } else { end };
    }
    out
}

/// Line number (1-based) and text of the line in `passage` that best
/// matches `terms`, given the passage's first line number.
pub fn best_line(passage: &str, first_line: u32, terms: &[String]) -> (u32, String) {
    let mut best: Option<(usize, u32, &str)> = None;
    for (i, l) in passage.lines().enumerate() {
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        let lower = t.to_lowercase();
        let score = terms.iter().filter(|w| lower.contains(w.as_str())).count();
        if best.is_none_or(|(s, _, _)| score > s) {
            best = Some((score, first_line + i as u32, t));
        }
    }
    match best {
        Some((_, n, t)) => (n, truncate(t, 160)),
        None => (first_line, String::new()),
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        return s.to_string();
    }
    let mut t: String = s.chars().take(n).collect();
    t.push('…');
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_text_and_track_lines() {
        let text: String = (1..=200).map(|i| format!("line number {i}\n")).collect();
        let ps = chunk(&text, 300, 60);
        assert!(ps.len() > 5);
        assert_eq!(ps[0].start, 0);
        assert_eq!(ps.last().unwrap().end, text.len());
        for w in ps.windows(2) {
            assert!(w[1].start < w[0].end, "overlap");
            assert!(w[1].start > w[0].start, "progress");
        }
        for p in &ps {
            let expect = text[..p.start].matches('\n').count() as u32 + 1;
            assert_eq!(p.line, expect);
            assert!(p.end - p.start <= 300);
        }
    }

    #[test]
    fn long_line_is_split_on_char_boundaries() {
        let text = "é".repeat(5000);
        let ps = chunk(&text, 1001, 100);
        assert!(ps.len() >= 10);
        for p in &ps {
            assert!(text.is_char_boundary(p.start) && text.is_char_boundary(p.end));
        }
        assert_eq!(ps.last().unwrap().end, text.len());
    }

    #[test]
    fn sniffing() {
        let x = TextExtractor { max_bytes: 1 << 20 };
        assert_eq!(x.sniff("a.png", b"hello"), Err(Skip::Media));
        assert_eq!(x.sniff("a.txt", b"hel\0lo"), Err(Skip::Binary));
        assert_eq!(x.sniff("a.txt", b"hello"), Ok(()));
        assert_eq!(x.sniff("a", &[0xFF, 0xFE, b'h', 0]), Ok(()));
        let utf16: Vec<u8> = [0xFF, 0xFE].into_iter().chain("héllo".encode_utf16().flat_map(|u| u.to_le_bytes())).collect();
        assert_eq!(x.extract(&utf16).unwrap(), ("héllo".to_string(), Encoding::Utf16Le));
        let mut latin1 = b"caf\xe9 au lait, a long enough line of otherwise ascii text to pass".to_vec();
        latin1.extend_from_slice(&[b'x'; 100]);
        assert_eq!(x.extract(&latin1).unwrap().1, Encoding::Utf8Lossy);
        assert_eq!(x.extract(&[0xC3u8; 50]), Err(Skip::Binary));
    }
}
