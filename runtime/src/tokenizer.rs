//! TOK1 tokenizer: binary section embedded in .pint (see pint_export.py).
//! Copyright © 2026 Vaibhav · GPL-3.0-only.
//!
//! Format (little-endian):
//!   magic "TOK1", version u32=1, vocab u32, merges u32, specials u32,
//!   ranges u32, byte_map_present u32(=1), reserved u32
//!   offsets u32[vocab+1], piece bytes blob
//!   merge_keys u64[merges] sorted ((left as u64)<<32 | right), merge_ranks u32[merges]
//!   byte_map u32[256]  (byte -> initial token id)
//!   specials: for each: id u32, len u16, flags u8, pad u8, name bytes
//!   ranges: (start u32, end u32, bits u8, pad3) x n — unicode class bits:
//!     1=L, 2=UPPER-set, 4=LOWER-set, 8=N, 16=WHITE_SPACE (exporter-computed)
//!
//! Encode: split specials (longest match at "<|"), hand-scanner
//! pre-tokenizer approximating o200k_base (documented deviations), then
//! BPE merge by lowest rank using a lazy heap over a linked list.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Debug, Clone)]
pub struct Special {
    pub id: u32,
    pub name: Vec<u8>,
}

pub struct Tokenizer {
    vocab_offsets: Vec<u32>,
    pieces: Vec<u8>,
    merge_keys: Vec<u64>,
    merge_ranks: Vec<u32>,
    pair_to_merged: std::collections::HashMap<u64, u32>,
    byte_map: Vec<u32>,
    specials: Vec<Special>,
    ranges: Vec<(u32, u32, u8)>,
}

struct Cursor<'a> {
    b: &'a [u8],
    off: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.off.checked_add(n).ok_or("TOK1 offset overflow")?;
        if end > self.b.len() {
            return Err("TOK1 section truncated".into());
        }
        let s = &self.b[self.off..end];
        self.off = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, String> {
        let bytes = self.take(n.checked_mul(4).ok_or("TOK1 overflow")?)?;
        Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

impl Tokenizer {
    pub fn from_section(section: &[u8]) -> Result<Self, String> {
        if section.len() < 32 || &section[0..4] != b"TOK1" {
            return Err("bad TOK1 magic".into());
        }
        let mut cur = Cursor { b: section, off: 4 };
        let version = cur.u32()?;
        if version != 1 {
            return Err(format!("unsupported TOK1 version {version}"));
        }
        let vocab = cur.u32()? as usize;
        let merges = cur.u32()? as usize;
        let specials_n = cur.u32()? as usize;
        let ranges_n = cur.u32()? as usize;
        let _byte_map_present = cur.u32()?;
        let _reserved = cur.u32()?;
        if vocab == 0 || vocab > section.len() {
            return Err("TOK1 vocab count implausible".into());
        }
        let vocab_offsets = cur.u32s(vocab + 1)?;
        if vocab_offsets.first().copied() != Some(0)
            || vocab_offsets.windows(2).any(|w| w[1] < w[0])
        {
            return Err("TOK1 vocab offsets not monotonic from 0".into());
        }
        let pieces_len = *vocab_offsets.last().unwrap() as usize;
        let pieces = cur.take(pieces_len)?.to_vec();
        // capacity guards: counts must fit the remaining section AT ALL
        let remaining = section.len() - cur.off;
        if merges > remaining / 8 || specials_n > remaining / 8 || ranges_n > remaining / 12 {
            return Err("TOK1 section truncated (implausible counts)".into());
        }
        let mut merge_keys = Vec::with_capacity(merges);
        for _ in 0..merges {
            merge_keys.push(cur.u64()?);
        }
        if merge_keys.windows(2).any(|w| w[1] <= w[0]) {
            return Err("TOK1 merge keys not strictly sorted".into());
        }
        let merge_ranks = cur.u32s(merges)?;
        let merged_ids = cur.u32s(merges)?;
        let mut pair_to_merged: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
        for (key, mid) in merge_keys.iter().zip(merged_ids.iter()) {
            let right = (*key & 0xffff_ffff) as u32;
            let left = (*key >> 32) as u32;
            if left as usize >= vocab || right as usize >= vocab || *mid as usize >= vocab {
                return Err("TOK1 merge references token id >= vocab".into());
            }
            pair_to_merged.insert(*key, *mid);
        }
        let byte_map = cur.u32s(256)?;
        // every byte must map to its single-byte piece (injective requirement)
        let piece_at = |id: u32| -> &[u8] {
            let i = id as usize;
            if i + 1 >= vocab_offsets.len() {
                b""
            } else {
                &pieces[vocab_offsets[i] as usize..vocab_offsets[i + 1] as usize]
            }
        };
        for (byte, &id) in byte_map.iter().enumerate() {
            if id as usize >= vocab || piece_at(id) != [byte as u8] {
                return Err(format!("TOK1 byte_map[{byte}] does not point at its single-byte piece"));
            }
        }
        let mut specials = Vec::with_capacity(specials_n);
        let mut seen_names: Vec<Vec<u8>> = Vec::new();
        for _ in 0..specials_n {
            let id = cur.u32()?;
            let hdr = cur.take(4)?;
            let len = u16::from_le_bytes(hdr[0..2].try_into().unwrap()) as usize;
            if len == 0 {
                return Err("TOK1 special with empty name".into());
            }
            let name = cur.take(len)?.to_vec();
            if std::str::from_utf8(&name).is_err() {
                return Err("TOK1 special name is not valid UTF-8".into());
            }
            if seen_names.contains(&name) {
                return Err("TOK1 duplicate special name".into());
            }
            seen_names.push(name.clone());
            specials.push(Special { id, name });
        }
        let mut ranges = Vec::with_capacity(ranges_n);
        for _ in 0..ranges_n {
            let start = cur.u32()?;
            let end = cur.u32()?;
            let bits = cur.take(4)?[0];
            if end < start {
                return Err("TOK1 unicode range end < start".into());
            }
            if let Some(&(plo, phi, _)) = ranges.last() {
                if start <= phi {
                    return Err("TOK1 unicode ranges unsorted/overlapping".to_string());
                }
                let _ = plo;
            }
            ranges.push((start, end, bits));
        }
        Ok(Tokenizer {
            vocab_offsets,
            pieces,
            merge_keys,
            merge_ranks,
            pair_to_merged,
            byte_map,
            specials,
            ranges,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_offsets.len().saturating_sub(1)
    }

    pub fn piece(&self, id: u32) -> &[u8] {
        let i = id as usize;
        if i + 1 >= self.vocab_offsets.len() {
            return b"";
        }
        &self.pieces[self.vocab_offsets[i] as usize..self.vocab_offsets[i + 1] as usize]
    }

    pub fn special_id(&self, name: &[u8]) -> Option<u32> {
        self.specials.iter().find(|s| s.name == name).map(|s| s.id)
    }

    fn class_bits(&self, c: char) -> u8 {
        let cp = c as u32;
        match self.ranges.binary_search_by(|&(lo, hi, _)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        }) {
            Ok(i) => self.ranges[i].2,
            Err(_) => 0,
        }
    }

    fn rank(&self, left: u32, right: u32) -> Option<u32> {
        let key = ((left as u64) << 32) | right as u64;
        match self.merge_keys.binary_search(&key) {
            Ok(i) => Some(self.merge_ranks[i]),
            Err(_) => None,
        }
    }

    /// Pre-tokenize one ordinary (special-free) text chunk.
    /// Approximates o200k_base; deviations documented in docs/PHONE_RUNTIME.md.
    fn pretokens(&self, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let bits = |c: char| self.class_bits(c);
        let is_letter = |c: char| bits(c) & 1 != 0;
        let is_upper = |c: char| bits(c) & 2 != 0;
        let is_lower = |c: char| bits(c) & 4 != 0;
        let is_number = |c: char| bits(c) & 8 != 0;
        let is_ws = |c: char| bits(c) & 16 != 0;
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < n {
            let start = i;
            // optional single prefix char (space or punctuation attached to a word)
            if !is_letter(chars[i]) && !is_number(chars[i]) && chars[i] != '\r' && chars[i] != '\n' && i + 1 < n && is_letter(chars[i + 1]) {
                i += 1;
            }
            if i < n && is_letter(chars[i]) {
                let letter_start = i;
                while i < n && is_upper(chars[i]) {
                    i += 1;
                }
                while i < n && is_lower(chars[i]) {
                    i += 1;
                }
                if i == letter_start {
                    // uncased letters (Lo: CJK, Hebrew, Arabic...) — neither
                    // upper nor lower set; consume the whole letter run
                    while i < n && is_letter(chars[i]) {
                        i += 1;
                    }
                }
                // contractions (case-insensitive) directly attached
                if i < n && chars[i] == '\'' {
                    let rest: String = chars[i..].iter().take(4).collect::<String>().to_lowercase();
                    for pat in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
                        if rest.starts_with(pat) {
                            i += pat.chars().count();
                            break;
                        }
                    }
                }
            } else if i < n && is_number(chars[i]) {
                let mut c = 0;
                while i < n && is_number(chars[i]) && c < 3 {
                    i += 1;
                    c += 1;
                }
            } else if i < n && !is_ws(chars[i]) {
                while i < n && !is_ws(chars[i]) && !is_letter(chars[i]) && !is_number(chars[i]) {
                    i += 1;
                }
                while i < n && (chars[i] == '\r' || chars[i] == '\n') {
                    i += 1;
                }
            } else {
                // whitespace run
                let ws_start = i;
                while i < n && is_ws(chars[i]) {
                    i += 1;
                }
                let run = &chars[ws_start..i];
                if run.iter().any(|&c| c == '\r' || c == '\n') {
                    // end after the last newline usable in the run
                    let mut end = i;
                    while end > ws_start && chars[end - 1] != '\n' && chars[end - 1] != '\r' {
                        end -= 1;
                    }
                    i = end.max(ws_start + 1);
                } else if i < n && i - ws_start > 1 {
                    i -= 1; // leave one trailing space attached to next word
                }
            }
            if i == start {
                i += 1; // guarantee progress
            }
            out.push(chars[start..i].iter().collect());
        }
        out
    }

    fn bpe_encode_chunk(&self, chunk: &str) -> Vec<u32> {
        let bytes = chunk.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }
        // linked list over initial byte-token symbols
        let n = bytes.len();
        let mut ids: Vec<u32> = bytes.iter().map(|&b| self.byte_map[b as usize]).collect();
        if n == 1 {
            return ids;
        }
        let mut prev: Vec<i64> = (0..n as i64).map(|i| i - 1).collect();
        let mut next: Vec<i64> = (0..n as i64).map(|i| if i + 1 < n as i64 { i + 1 } else { -1 }).collect();
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(r) = self.rank(ids[i], ids[i + 1]) {
                heap.push(Reverse((r, i)));
            }
        }
        let mut alive = vec![true; n];
        while let Some(Reverse((rank, i))) = heap.pop() {
            if !alive[i] || next[i] < 0 {
                continue;
            }
            let j = next[i] as usize;
            if !alive[j] {
                continue;
            }
            if self.rank(ids[i], ids[j]) != Some(rank) {
                continue; // stale entry
            }
            let key = ((ids[i] as u64) << 32) | ids[j] as u64;
            let merged = match self.pair_to_merged.get(&key) {
                Some(m) => *m,
                None => continue,
            };
            ids[i] = merged;
            alive[j] = false;
            let nj = next[j];
            next[i] = nj;
            if nj >= 0 {
                prev[nj as usize] = i as i64;
                if let Some(r) = self.rank(ids[i], ids[nj as usize]) {
                    heap.push(Reverse((r, i)));
                }
            }
            // chained merge: the pair to the LEFT may now merge with i
            let pi = prev[i];
            if pi >= 0 {
                let p = pi as usize;
                if alive[p] {
                    if let Some(r) = self.rank(ids[p], ids[i]) {
                        heap.push(Reverse((r, p)));
                    }
                }
            }
        }
        let mut out = Vec::new();
        let mut cur = if n > 0 { Some(0usize) } else { None };
        while let Some(i) = cur {
            out.push(ids[i]);
            let nx = next[i];
            cur = if nx >= 0 { Some(nx as usize) } else { None };
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut plain_start = 0usize;
        while i < bytes.len() {
            // try special match at any position whose byte starts a special name
            if self.specials.iter().any(|sp| sp.name.first() == Some(&bytes[i])) {
                // longest special match at i
                let mut best: Option<&Special> = None;
                for sp in &self.specials {
                    if bytes[i..].starts_with(&sp.name) {
                        if best.map(|b| sp.name.len() > b.name.len()).unwrap_or(true) {
                            best = Some(sp);
                        }
                    }
                }
                if let Some(sp) = best {
                    if plain_start < i {
                        for chunk in self.pretokens(&text[plain_start..i]) {
                            out.extend(self.bpe_encode_chunk(&chunk));
                        }
                    }
                    out.push(sp.id);
                    i += sp.name.len();
                    plain_start = i;
                    continue;
                }
            }
            i += 1;
        }
        if plain_start < bytes.len() {
            for chunk in self.pretokens(&text[plain_start..]) {
                out.extend(self.bpe_encode_chunk(&chunk));
            }
        }
        out
    }

    /// Encode WITHOUT special-token recognition (untrusted/user text):
    /// literal `<|...|>` in the input becomes ordinary BPE tokens, so user
    /// text can never forge Harmony roles or system messages.
    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for chunk in self.pretokens(text) {
            out.extend(self.bpe_encode_chunk(&chunk));
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(sp) = self.specials.iter().find(|s| s.id == id) {
                out.extend_from_slice(&sp.name);
            } else {
                out.extend_from_slice(self.piece(id));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_tiny_tok() -> Vec<u8> {
        // all 256 single-byte pieces (id == byte), then "ab" at 256
        let singles: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        let pieces: Vec<&[u8]> = singles.iter().map(|v| v.as_slice()).chain(std::iter::once(&b"ab"[..])).collect();
        let vocab = pieces.len() as u32;
        let mut offsets: Vec<u32> = vec![0];
        let mut blob: Vec<u8> = Vec::new();
        for p in &pieces {
            blob.extend_from_slice(p);
            offsets.push(blob.len() as u32);
        }
        let mut v: Vec<u8> = Vec::new();
        v.extend_from_slice(b"TOK1");
        let put = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
        put(&mut v, 1); // version
        put(&mut v, vocab);
        put(&mut v, 1); // merges
        put(&mut v, 1); // specials
        put(&mut v, 4); // ranges
        put(&mut v, 1);
        put(&mut v, 0);
        for o in &offsets {
            put(&mut v, *o);
        }
        v.extend_from_slice(&blob);
        // merge key ('a'=97,'b'=98)
        v.extend_from_slice(&(((97u64) << 32) | 98u64).to_le_bytes());
        put(&mut v, 0); // rank
        put(&mut v, 256); // merged id "ab"
        for b in 0..256u32 {
            put(&mut v, b); // identity byte map
        }
        // special <|endoftext|> id 300 (outside mergeable vocab)
        put(&mut v, 300);
        v.extend_from_slice(&(13u16).to_le_bytes());
        v.extend_from_slice(&[0u8, 0u8]);
        v.extend_from_slice(b"<|endoftext|>");
        // ranges: space WS, digits N, AB upper, ab lower
        for (lo, hi, bits) in [(32u32, 32u32, 16u8), (48, 57, 8), (65, 66, 1 | 2), (97, 98, 1 | 4)] {
            put(&mut v, lo);
            put(&mut v, hi);
            v.extend_from_slice(&[bits, 0, 0, 0]);
        }
        v
    }

    #[test]
    fn encode_merge_and_special() {
        let tok = Tokenizer::from_section(&build_tiny_tok()).unwrap();
        assert_eq!(tok.encode("ab"), vec![256]);
        assert_eq!(tok.encode("a<|endoftext|>b"), vec![97, 300, 98]);
        assert_eq!(tok.decode(&[256, 300]), b"ab<|endoftext|>".to_vec());
        assert_eq!(tok.decode(&tok.encode("ab ab")), b"ab ab".to_vec());
    }
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tokenizer(vocab={})", self.vocab_size())
    }
}
