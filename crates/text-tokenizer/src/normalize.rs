//! The admitted normalizer: ordered literal string replacements.
//!
//! Assets may declare `null` or a `Sequence` of `Replace` rules whose patterns
//! are plain strings, applied in order over the whole input like the reference
//! tokenizer. Every normalized byte boundary keeps its original byte offset,
//! so callers can map token spans back to the text the user typed.

use std::borrow::Cow;

use serde_json::Value;

use crate::TokenizerError;

/// Ordered literal replacements; empty when the asset's normalizer is `null`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct Replacements(Vec<(String, String)>);

/// Normalized text and the original byte offset of each of its byte boundaries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Normalized {
    /// The text the BPE model sees.
    pub text: String,
    /// `origins[i]` is the original byte offset of normalized byte boundary
    /// `i`, so its length is `text.len() + 1`. Boundaries inside a
    /// replacement map to the replaced span's start.
    pub origins: Vec<usize>,
    // Adjacent output bytes can cover the same source bytes (expansion)
    // or skip deleted bytes. Starts alone can't encode both boundaries.
    ends: Vec<usize>,
}

impl Normalized {
    /// The original byte span covering normalized bytes `start..end`.
    ///
    /// # Panics
    ///
    /// Panics for offsets outside the normalized text.
    #[must_use]
    pub fn original_span(&self, start: usize, end: usize) -> (usize, usize) {
        let from = self.origins[start];
        let to = if start == end {
            from
        } else if self.ends.is_empty() {
            self.origins[end]
        } else {
            self.ends[end - 1]
        };
        (from, to)
    }
}

impl Replacements {
    /// Admits `null` or a `Sequence` of literal `Replace` rules.
    pub(crate) fn from_value(value: &Value) -> Result<Self, TokenizerError> {
        if value.is_null() {
            return Ok(Self::default());
        }
        let rejected = || {
            TokenizerError::InvalidAsset(
                "normalizer must be null or a Sequence of literal Replace rules".into(),
            )
        };
        let object = value.as_object().ok_or_else(rejected)?;
        if object.len() != 2 || object.get("type") != Some(&Value::from("Sequence")) {
            return Err(rejected());
        }
        let rules = object
            .get("normalizers")
            .and_then(Value::as_array)
            .ok_or_else(rejected)?;
        let mut replacements = Vec::with_capacity(rules.len());
        for rule in rules {
            let rule = rule.as_object().ok_or_else(rejected)?;
            if rule.len() != 3 || rule.get("type") != Some(&Value::from("Replace")) {
                return Err(rejected());
            }
            let pattern = rule
                .get("pattern")
                .and_then(Value::as_object)
                .filter(|pattern| pattern.len() == 1)
                .and_then(|pattern| pattern.get("String"))
                .and_then(Value::as_str)
                .filter(|pattern| !pattern.is_empty())
                .ok_or_else(rejected)?;
            let content = rule
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(rejected)?;
            replacements.push((pattern.to_owned(), content.to_owned()));
        }
        Ok(Self(replacements))
    }

    pub(crate) fn normalize(
        &self,
        input: &str,
        limit: usize,
    ) -> Result<Normalized, TokenizerError> {
        let (text, spans) = self.replace(input, limit, true)?;
        let (origins, ends) = if let Some((mut starts, ends)) = spans {
            starts.push(input.len());
            (starts, ends)
        } else {
            ((0..=input.len()).collect(), Vec::new())
        };
        Ok(Normalized {
            text: text.into_owned(),
            origins,
            ends,
        })
    }

    pub(crate) fn text<'a>(
        &self,
        input: &'a str,
        limit: usize,
    ) -> Result<Cow<'a, str>, TokenizerError> {
        self.replace(input, limit, false).map(|(text, _)| text)
    }

    fn replace<'a>(
        &self,
        input: &'a str,
        limit: usize,
        track_offsets: bool,
    ) -> Result<(Cow<'a, str>, Option<ByteSpans>), TokenizerError> {
        let mut text = Cow::Borrowed(input);
        let mut spans = None;
        let mut remaining = MAX_SCAN_BYTES;
        for (pattern, content) in &self.0 {
            remaining = remaining.checked_sub(text.len()).ok_or(
                TokenizerError::NormalizationWorkLimit {
                    limit: MAX_SCAN_BYTES,
                },
            )?;
            let mut matches = text.match_indices(pattern.as_str()).peekable();
            if matches.peek().is_none() {
                continue;
            }
            let mut next = String::with_capacity(text.len());
            let mut mapped = track_offsets.then(|| (Vec::new(), Vec::new()));
            let mut cursor = 0;
            for (at, _) in matches {
                let stop = at + pattern.len();
                // Track the length including the unprocessed suffix. A rule
                // either expands all its matches or contracts all of them.
                let actual = next
                    .len()
                    .saturating_add(at - cursor)
                    .saturating_add(content.len())
                    .saturating_add(text.len() - stop);
                if actual > limit {
                    return Err(TokenizerError::InputLimit { actual, limit });
                }
                next.push_str(&text[cursor..at]);
                next.push_str(content);
                if let Some((starts, ends)) = &mut mapped {
                    let prior = spans.as_ref();
                    copy_spans(prior, starts, ends, cursor, at);
                    let (from, to) = prior.map_or((at, stop), |(s, e)| (s[at], e[stop - 1]));
                    starts.extend(std::iter::repeat_n(from, content.len()));
                    ends.extend(std::iter::repeat_n(to, content.len()));
                }
                cursor = stop;
            }
            next.push_str(&text[cursor..]);
            if let Some((mut starts, mut ends)) = mapped {
                copy_spans(spans.as_ref(), &mut starts, &mut ends, cursor, text.len());
                spans = Some((starts, ends));
            }
            text = Cow::Owned(next);
        }
        Ok((text, spans))
    }
}

type ByteSpans = (Vec<usize>, Vec<usize>);
const MAX_SCAN_BYTES: usize = 64 * 1024 * 1024;

fn copy_spans(
    prior: Option<&ByteSpans>,
    starts: &mut Vec<usize>,
    ends: &mut Vec<usize>,
    from: usize,
    to: usize,
) {
    if let Some((s, e)) = prior {
        starts.extend_from_slice(&s[from..to]);
        ends.extend_from_slice(&e[from..to]);
    } else {
        starts.extend(from..to);
        ends.extend(from + 1..=to);
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::Replacements;

    fn quotes() -> Replacements {
        Replacements::from_value(&json!({
            "type": "Sequence",
            "normalizers": [
                {"type": "Replace", "pattern": {"String": "\u{2019}"}, "content": "'"},
                {"type": "Replace", "pattern": {"String": "\u{201c}"}, "content": "\""},
                {"type": "Replace", "pattern": {"String": "\u{2026}"}, "content": "..."}
            ]
        }))
        .unwrap_or_else(|error| panic!("literal replacements rejected: {error}"))
    }

    #[test]
    fn replacements_keep_original_offsets() {
        let input = "it\u{2019}s \u{201c}Q3\u{2026}";
        let normalized = quotes()
            .normalize(input, 64)
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(normalized.text, "it's \"Q3...");
        assert_eq!(normalized.origins.len(), normalized.text.len() + 1);
        // "s" follows the 3-byte apostrophe in the original.
        assert_eq!(normalized.original_span(3, 4), (5, 6));
        // The whole of "Q3..." maps to "Q3…".
        let start = normalized.text.find("Q3").unwrap_or_default();
        let (from, to) = normalized.original_span(start, normalized.text.len());
        assert_eq!(&input[from..to], "Q3\u{2026}");
        assert_eq!(
            quotes().normalize("plain", 64),
            Ok(super::Normalized {
                text: "plain".into(),
                origins: (0..=5).collect(),
                ends: Vec::new(),
            })
        );
    }

    #[test]
    fn composed_rules_preserve_expanded_spans_and_exclude_deletions() {
        let rules = Replacements(vec![
            ("…".into(), "xxx".into()),
            ("xx".into(), "a".into()),
            ("!".into(), String::new()),
        ]);
        let normalized = rules
            .normalize("…!b", 5)
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(normalized.text, "axb");
        assert_eq!(normalized.original_span(0, 1), (0, 3));
        assert_eq!(normalized.original_span(1, 2), (0, 3));
        assert_eq!(normalized.original_span(2, 3), (4, 5));
        assert_eq!(normalized.original_span(0, 3), (0, 5));
    }

    #[test]
    fn intermediate_expansion_is_bounded_even_if_later_reversed() {
        let rules = Replacements(vec![("a".into(), "bb".into()), ("bb".into(), "a".into())]);
        let error = super::TokenizerError::InputLimit {
            actual: 5,
            limit: 4,
        };
        assert_eq!(rules.normalize("aaa", 4), Err(error.clone()));
        assert_eq!(rules.text("aaa", 4), Err(error));
    }

    #[test]
    fn only_literal_replace_sequences_are_admitted() {
        assert_eq!(
            Replacements::from_value(&json!(null)).ok(),
            Some(Replacements::default())
        );
        for value in [
            json!({"type": "Lowercase"}),
            json!({"type": "Replace", "pattern": {"String": "a"}, "content": "b"}),
            json!({"type": "Sequence", "normalizers": [{"type": "NFKC"}]}),
            json!({"type": "Sequence", "normalizers": [
                {"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "}]}),
            json!({"type": "Sequence", "normalizers": [
                {"type": "Replace", "pattern": {"String": ""}, "content": "x"}]}),
        ] {
            assert!(
                Replacements::from_value(&value).is_err(),
                "admitted {value}"
            );
        }
    }
}
