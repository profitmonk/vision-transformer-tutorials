//! BERT-style "basic" tokenizer plus WordPiece, enough to reproduce the
//! `tokenizer.json` of the Model2Vec potion models (BertNormalizer with
//! lowercasing and accent stripping, BertPreTokenizer, WordPiece with `##`
//! continuations). Pure Rust, no dependency on the `tokenizers` crate.

use std::collections::HashMap;
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

pub struct WordPiece {
    vocab: HashMap<String, u32>,
    max_chars: usize,
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F |
        0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// BERT treats all ASCII non-alphanumerics as punctuation, plus Unicode
/// punctuation. We approximate the latter with "not alphanumeric, not
/// whitespace, not a combining mark".
fn is_punct(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_punctuation();
    }
    !c.is_alphanumeric() && !c.is_whitespace() && !is_combining_mark(c)
}

impl WordPiece {
    /// `vocab_txt`: one token per line; the line number is the token id.
    pub fn from_vocab_txt(vocab_txt: &str) -> Self {
        let vocab: HashMap<String, u32> =
            vocab_txt.lines().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        Self { vocab, max_chars: 100 }
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// Normalize and split into words (BertNormalizer + BertPreTokenizer).
    fn words(text: &str, mut f: impl FnMut(&str)) {
        let mut cur = String::new();
        let flush = |cur: &mut String, f: &mut dyn FnMut(&str)| {
            if !cur.is_empty() {
                f(cur);
                cur.clear();
            }
        };
        for c in text.chars() {
            // clean_text: drop NUL, U+FFFD and control chars; whitespace splits.
            if c == '\0' || c == '\u{FFFD}' {
                continue;
            }
            if c.is_whitespace() {
                flush(&mut cur, &mut f);
                continue;
            }
            if c.is_control() {
                continue;
            }
            if is_cjk(c) {
                flush(&mut cur, &mut f);
                f(c.encode_utf8(&mut [0; 4]));
                continue;
            }
            // lowercase + strip accents (NFD, drop combining marks)
            for l in c.to_lowercase() {
                if l.is_ascii() {
                    if is_punct(l) {
                        flush(&mut cur, &mut f);
                        f(l.encode_utf8(&mut [0; 4]));
                    } else {
                        cur.push(l);
                    }
                    continue;
                }
                for d in std::iter::once(l).nfd() {
                    if is_combining_mark(d) {
                        continue;
                    }
                    if is_punct(d) {
                        flush(&mut cur, &mut f);
                        f(d.encode_utf8(&mut [0; 4]));
                    } else {
                        cur.push(d);
                    }
                }
            }
        }
        flush(&mut cur, &mut f);
    }

    /// Token ids of `text`, without special tokens and without `[UNK]`
    /// (Model2Vec drops unknown tokens before pooling).
    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        let mut buf = String::new();
        Self::words(text, |w| self.word_pieces(w, &mut buf, out));
    }

    fn word_pieces(&self, word: &str, buf: &mut String, out: &mut Vec<u32>) {
        if word.chars().count() > self.max_chars {
            return; // would be [UNK]
        }
        if let Some(&id) = self.vocab.get(word) {
            out.push(id);
            return;
        }
        let start_len = out.len();
        let mut start = 0;
        while start < word.len() {
            let mut end = word.len();
            let mut found = None;
            while end > start {
                if !word.is_char_boundary(end) {
                    end -= 1;
                    continue;
                }
                buf.clear();
                if start > 0 {
                    buf.push_str("##");
                }
                buf.push_str(&word[start..end]);
                if let Some(&id) = self.vocab.get(buf.as_str()) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(id) => {
                    out.push(id);
                    start = end;
                }
                None => {
                    // The whole word becomes [UNK], which is dropped.
                    out.truncate(start_len);
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_wordpiece() {
        let wp = WordPiece::from_vocab_txt("[PAD]\n[UNK]\nhello\nwor\n##ld\n,\ncafe\n!\n");
        let mut ids = vec![];
        wp.encode("Hello, World! Café zzz", &mut ids);
        assert_eq!(ids, vec![2, 5, 3, 4, 7, 6]);
    }
}
