use std::sync::Arc;
use tritium_nn::{NnError, Tokenizer};

/// Incremental text decoding for local generation. Hold a trailing replacement
/// character until the next BPE token resolves a possible partial UTF-8 sequence.
pub struct TextDecoder {
    tokenizer: Arc<dyn Tokenizer + Send + Sync>,
    ids: Vec<u32>,
    emitted: String,
}

impl std::fmt::Debug for TextDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextDecoder")
            .field("tokens", &self.ids.len())
            .finish_non_exhaustive()
    }
}

impl TextDecoder {
    /// Start an empty output stream.
    pub fn new(tokenizer: Arc<dyn Tokenizer + Send + Sync>) -> Self {
        Self {
            tokenizer,
            ids: Vec::new(),
            emitted: String::new(),
        }
    }
    /// Decode a token. Set last for a terminal token, including the EOS sentinel.
    pub fn push(&mut self, token: u32, last: bool) -> Result<String, NnError> {
        if token != self.tokenizer.eos() {
            self.ids.push(token)
        }
        if self.ids.is_empty() {
            return Ok(String::new());
        }
        let text = self.tokenizer.decode(&self.ids)?;
        let stable = if last {
            text.as_str()
        } else {
            text.trim_end_matches(char::REPLACEMENT_CHARACTER)
        };
        let suffix = stable
            .strip_prefix(&self.emitted)
            .ok_or_else(|| NnError::Tokenizer("decoder revised emitted text".into()))?;
        if self.tokenizer.independent_byte_pieces() && stable.len() == text.len() {
            // The last piece ends at a complete codepoint. A trailing U+FFFD
            // is ambiguous: keep *all* pieces since the last safe boundary
            // until the next token resolves it, or EOS flushes it.
            self.ids.clear();
            if self.emitted.is_empty() {
                return Ok(text);
            }
            self.emitted.clear();
        } else {
            self.emitted.push_str(suffix);
        }
        Ok(suffix.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Bytes;
    impl Tokenizer for Bytes {
        fn independent_byte_pieces(&self) -> bool {
            true
        }
        fn bos(&self) -> u32 {
            256
        }
        fn eos(&self) -> u32 {
            257
        }
        fn encode(&self, s: &str) -> Result<Vec<u32>, NnError> {
            Ok(s.bytes().map(u32::from).collect())
        }
        fn decode(&self, ids: &[u32]) -> Result<String, NnError> {
            let bytes: Vec<_> = ids.iter().map(|&id| id as u8).collect();
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }
    }

    #[test]
    fn byte_stream_releases_complete_prefix_but_keeps_split_utf8() {
        let mut decoder = TextDecoder::new(Arc::new(Bytes));
        for _ in 0..4096 {
            assert_eq!(decoder.push(65, false).unwrap(), "A");
            assert!(decoder.ids.is_empty());
        }
        for &byte in &[0xef, 0xbf, 0xbd, 0xcf] {
            assert_eq!(decoder.push(byte, false).unwrap(), "");
        }
        assert_eq!(decoder.push(0x80, false).unwrap(), "�π");
        assert!(decoder.ids.is_empty());
        assert_eq!(decoder.push(0xcf, false).unwrap(), "");
        assert_eq!(decoder.push(Bytes.eos(), true).unwrap(), "�");
    }

    #[test]
    fn holds_partial_codepoints_and_flushes_on_stop() {
        let mut decoder = TextDecoder::new(Arc::new(Bytes));
        assert_eq!(decoder.push(0xcf, false).unwrap(), "");
        assert_eq!(decoder.push(0x80, false).unwrap(), "π");
        assert_eq!(decoder.push(0xcf, false).unwrap(), "");
        assert_eq!(decoder.push(Bytes.eos(), true).unwrap(), "�");
    }
}
