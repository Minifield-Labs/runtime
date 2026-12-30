use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use minifield_engine_api::{ExecutorError, Result};
use serde_json::{Map, Number, Value};

use super::{
    builder::{Frag, NfaBuilder},
    bytes::ByteSet,
};

const MAX_SCHEMA_BYTES: usize = 256 * 1024;
const MAX_SCHEMA_DEPTH: usize = 32;
const MAX_REPETITION_BOUND: usize = 256;
const MAX_BOUND_MAGNITUDE: i128 = 1_000_000_000_000_000_000;

fn within_bound(value: i128) -> bool {
    (-MAX_BOUND_MAGNITUDE..=MAX_BOUND_MAGNITUDE).contains(&value)
}

fn invalid(message: &'static str) -> ExecutorError {
    ExecutorError::InvalidArgument(message)
}

fn unsupported(message: &'static str) -> ExecutorError {
    ExecutorError::Unsupported(message)
}

fn limit(message: &'static str) -> ExecutorError {
    ExecutorError::ResourceLimit(message)
}

fn seq_all(builder: &mut NfaBuilder, mut parts: Vec<Frag>) -> Result<Frag> {
    let mut first = parts
        .drain(..1)
        .next()
        .ok_or_else(|| invalid("empty grammar sequence"))?;
    for part in parts {
        first = builder.seq(first, part);
    }
    Ok(first)
}

fn digit_set() -> ByteSet {
    ByteSet::from_ranges(vec![(b'0', b'9')])
}

fn hex_any() -> ByteSet {
    ByteSet::from_ranges(vec![(b'0', b'9'), (b'A', b'F'), (b'a', b'f')])
}

fn hex_nibble(nibble: u8) -> ByteSet {
    if nibble < 10 {
        ByteSet::single(b'0' + nibble)
    } else {
        ByteSet::from_bytes(&[b'A' + nibble - 10, b'a' + nibble - 10])
    }
}

fn hex_digit_range(lo: u8, hi: u8) -> ByteSet {
    let mut bytes = Vec::new();
    for nibble in lo..=hi {
        if nibble < 10 {
            bytes.push(b'0' + nibble);
        } else {
            bytes.push(b'A' + nibble - 10);
            bytes.push(b'a' + nibble - 10);
        }
    }
    ByteSet::from_bytes(&bytes)
}

fn unicode_prefix(builder: &mut NfaBuilder) -> Result<Frag> {
    builder.literal(b"\\u")
}

fn build_unicode_pair(builder: &mut NfaBuilder) -> Result<Frag> {
    let high_prefix = unicode_prefix(builder)?;
    let d_high = builder.byte_set(ByteSet::from_bytes(b"Dd"))?;
    let high_second = builder.byte_set(hex_digit_range(8, 11))?;
    let high_tail = [builder.byte_set(hex_any())?, builder.byte_set(hex_any())?];
    let low_prefix = unicode_prefix(builder)?;
    let d_low = builder.byte_set(ByteSet::from_bytes(b"Dd"))?;
    let low_second = builder.byte_set(hex_digit_range(12, 15))?;
    let low_tail = [builder.byte_set(hex_any())?, builder.byte_set(hex_any())?];
    seq_all(
        builder,
        vec![
            high_prefix,
            d_high,
            high_second,
            high_tail[0],
            high_tail[1],
            low_prefix,
            d_low,
            low_second,
            low_tail[0],
            low_tail[1],
        ],
    )
}

fn byte_sequence(builder: &mut NfaBuilder, sets: &[ByteSet]) -> Result<Frag> {
    let mut parts = Vec::with_capacity(sets.len());
    for set in sets {
        parts.push(builder.byte_set(set.clone())?);
    }
    seq_all(builder, parts)
}

#[allow(clippy::too_many_lines)]
fn build_json_char(builder: &mut NfaBuilder) -> Result<Frag> {
    let mut branches = Vec::new();
    let ascii = ByteSet::from_ranges(vec![(0x20, 0x21), (0x23, 0x5b), (0x5d, 0x7f)]);
    branches.push(builder.byte_set(ascii)?);
    let cont = ByteSet::from_ranges(vec![(0x80, 0xbf)]);
    branches.push(byte_sequence(
        builder,
        &[ByteSet::from_ranges(vec![(0xc2, 0xdf)]), cont.clone()],
    )?);
    branches.push(byte_sequence(
        builder,
        &[
            ByteSet::single(0xe0),
            ByteSet::from_ranges(vec![(0xa0, 0xbf)]),
            cont.clone(),
        ],
    )?);
    branches.push(byte_sequence(
        builder,
        &[
            ByteSet::single(0xed),
            ByteSet::from_ranges(vec![(0x80, 0x9f)]),
            cont.clone(),
        ],
    )?);
    branches.push(byte_sequence(
        builder,
        &[
            ByteSet::from_ranges(vec![(0xe1, 0xec), (0xee, 0xef)]),
            cont.clone(),
            cont.clone(),
        ],
    )?);
    branches.push(byte_sequence(
        builder,
        &[
            ByteSet::single(0xf0),
            ByteSet::from_ranges(vec![(0x90, 0xbf)]),
            cont.clone(),
            cont.clone(),
        ],
    )?);
    branches.push(byte_sequence(
        builder,
        &[
            ByteSet::single(0xf4),
            ByteSet::from_ranges(vec![(0x80, 0x8f)]),
            cont.clone(),
            cont.clone(),
        ],
    )?);
    branches.push(byte_sequence(
        builder,
        &[
            ByteSet::from_ranges(vec![(0xf1, 0xf3)]),
            cont.clone(),
            cont.clone(),
            cont,
        ],
    )?);
    let slash = builder.literal(b"\\")?;
    let short = builder.byte_set(ByteSet::from_bytes(b"\"/\\bfnrt"))?;
    branches.push(seq_all(builder, vec![slash, short])?);
    let prefix = unicode_prefix(builder)?;
    let first = builder.byte_set(hex_digit_range(0, 12).union(&hex_digit_range(14, 15)))?;
    let n1 = builder.byte_set(hex_any())?;
    let n2 = builder.byte_set(hex_any())?;
    let n3 = builder.byte_set(hex_any())?;
    let prefix_d = unicode_prefix(builder)?;
    let d = builder.byte_set(ByteSet::from_bytes(b"Dd"))?;
    let second = builder.byte_set(hex_digit_range(0, 7))?;
    let d1 = builder.byte_set(hex_any())?;
    let d2 = builder.byte_set(hex_any())?;
    let bmp_a = seq_all(builder, vec![prefix, first, n1, n2, n3])?;
    let bmp_b = seq_all(builder, vec![prefix_d, d, second, d1, d2])?;
    branches.push(builder.alt(&[bmp_a, bmp_b])?);
    branches.push(build_unicode_pair(builder)?);
    builder.alt(&branches)
}

#[allow(clippy::too_many_lines)]
fn build_json_key(builder: &mut NfaBuilder, key: &str) -> Result<Frag> {
    let start = builder.state()?;
    let end = builder.state()?;
    let mut current = builder.state()?;
    builder.add_trans(start, ByteSet::single(b'"'), current);
    for character in key.chars() {
        let next = builder.state()?;
        let mut alternatives = Vec::new();
        let code = u32::from(character);
        if code >= 0x20 && character != '"' && character != '\\' {
            let mut encoded = [0_u8; 4];
            alternatives.push(builder.literal(character.encode_utf8(&mut encoded).as_bytes())?);
        }
        let short = match character {
            '"' => Some(b'"'),
            '\\' => Some(b'\\'),
            '/' => Some(b'/'),
            '\u{8}' => Some(b'b'),
            '\u{c}' => Some(b'f'),
            '\n' => Some(b'n'),
            '\r' => Some(b'r'),
            '\t' => Some(b't'),
            _ => None,
        };
        if let Some(escaped) = short {
            alternatives.push(builder.literal(&[b'\\', escaped])?);
        }
        if code <= 0xffff {
            let mut parts = vec![unicode_prefix(builder)?];
            for shift in [12_u32, 8, 4, 0] {
                #[allow(clippy::cast_possible_truncation)]
                let nibble = ((code >> shift) & 0xf) as u8;
                parts.push(builder.byte_set(hex_nibble(nibble))?);
            }
            alternatives.push(seq_all(builder, parts)?);
        } else {
            let value = code - 0x1_0000;
            let high = 0xd800 + (value >> 10);
            let low = 0xdc00 + (value & 0x3ff);
            let mut parts = Vec::new();
            for code_unit in [high, low] {
                parts.push(unicode_prefix(builder)?);
                for shift in [12_u32, 8, 4, 0] {
                    #[allow(clippy::cast_possible_truncation)]
                    let nibble = ((code_unit >> shift) & 0xf) as u8;
                    parts.push(builder.byte_set(hex_nibble(nibble))?);
                }
            }
            alternatives.push(seq_all(builder, parts)?);
        }
        for alternative in alternatives {
            builder.add_eps(current, alternative.start);
            builder.add_eps(alternative.end, next);
        }
        current = next;
    }
    builder.add_trans(current, ByteSet::single(b'"'), end);
    Ok(Frag { start, end })
}

fn build_json_number(builder: &mut NfaBuilder, allow_frac_exp: bool) -> Result<Frag> {
    let start = builder.state()?;
    let after_sign = builder.state()?;
    builder.add_eps(start, after_sign);
    builder.add_trans(start, ByteSet::single(b'-'), after_sign);
    let int_done = builder.state()?;
    builder.add_trans(after_sign, ByteSet::single(b'0'), int_done);
    let digits = builder.state()?;
    builder.add_trans(after_sign, ByteSet::from_ranges(vec![(b'1', b'9')]), digits);
    builder.add_trans(digits, digit_set(), digits);
    builder.add_eps(digits, int_done);
    let end = builder.state()?;
    if !allow_frac_exp {
        builder.add_eps(int_done, end);
        return Ok(Frag { start, end });
    }
    let frac_dot = builder.state()?;
    builder.add_trans(int_done, ByteSet::single(b'.'), frac_dot);
    let frac_digits = builder.state()?;
    builder.add_trans(frac_dot, digit_set(), frac_digits);
    builder.add_trans(frac_digits, digit_set(), frac_digits);
    builder.add_eps(frac_digits, end);
    let exp_after_e = builder.state()?;
    builder.add_trans(int_done, ByteSet::from_bytes(b"eE"), exp_after_e);
    builder.add_trans(frac_digits, ByteSet::from_bytes(b"eE"), exp_after_e);
    let exp_after_sign = builder.state()?;
    builder.add_eps(exp_after_e, exp_after_sign);
    builder.add_trans(exp_after_e, ByteSet::from_bytes(b"+-"), exp_after_sign);
    let exp_digits = builder.state()?;
    builder.add_trans(exp_after_sign, digit_set(), exp_digits);
    builder.add_trans(exp_digits, digit_set(), exp_digits);
    builder.add_eps(exp_digits, end);
    builder.add_eps(int_done, end);
    Ok(Frag { start, end })
}

fn digits_len(value: i128) -> usize {
    let mut value = value.max(0);
    let mut len = 1;
    while value >= 10 {
        value /= 10;
        len += 1;
    }
    len
}

fn pow10(len: usize) -> i128 {
    let mut value = 1_i128;
    for _ in 0..len {
        value *= 10;
    }
    value
}

fn format_fixed(value: i128, len: usize) -> String {
    format!("{value:0len$}")
}

fn build_fixed_range(builder: &mut NfaBuilder, lo_digits: &[u8], hi_digits: &[u8]) -> Result<Frag> {
    let len = lo_digits.len();
    if hi_digits.len() != len || len == 0 {
        return Err(invalid("invalid integer bound width"));
    }
    let mut states = vec![[0_u32; 4]; len + 1];
    for row in &mut states {
        for slot in row {
            *slot = builder.state()?;
        }
    }
    for pos in 0..len {
        let lo_digit = lo_digits[pos] - b'0';
        let hi_digit = hi_digits[pos] - b'0';
        for tight_lo in [false, true] {
            for tight_hi in [false, true] {
                let index = usize::from(tight_lo) * 2 + usize::from(tight_hi);
                let from = states[pos][index];
                let low = if tight_lo { lo_digit } else { 0 };
                let high = if tight_hi { hi_digit } else { 9 };
                if low > high {
                    continue;
                }
                for digit in low..=high {
                    let next_lo = tight_lo && digit == lo_digit;
                    let next_hi = tight_hi && digit == hi_digit;
                    let next_index = usize::from(next_lo) * 2 + usize::from(next_hi);
                    builder.add_trans(
                        from,
                        ByteSet::single(b'0' + digit),
                        states[pos + 1][next_index],
                    );
                }
            }
        }
    }
    let end = builder.state()?;
    for state in states[len] {
        builder.add_eps(state, end);
    }
    Ok(Frag {
        start: states[0][3],
        end,
    })
}

fn build_nonnegative_range(builder: &mut NfaBuilder, lo: i128, hi: Option<i128>) -> Result<Frag> {
    if let Some(hi) = hi {
        if hi < lo {
            return Err(invalid("integer bounds are empty"));
        }
        let lo_len = digits_len(lo);
        let hi_len = digits_len(hi);
        let mut branches = Vec::new();
        for len in lo_len..=hi_len {
            let min_len = if len == 1 { 0 } else { pow10(len - 1) };
            let max_len = pow10(len) - 1;
            let sub_lo = lo.max(min_len);
            let sub_hi = hi.min(max_len);
            if sub_lo <= sub_hi {
                let lo_text = format_fixed(sub_lo, len);
                let hi_text = format_fixed(sub_hi, len);
                branches.push(build_fixed_range(
                    builder,
                    lo_text.as_bytes(),
                    hi_text.as_bytes(),
                )?);
            }
        }
        if branches.is_empty() {
            return Err(invalid("integer bounds are empty"));
        }
        if branches.len() == 1 {
            return Ok(branches[0]);
        }
        return builder.alt(&branches);
    }
    if lo == 0 {
        let zero = builder.literal(b"0")?;
        let first = builder.byte_set(ByteSet::from_ranges(vec![(b'1', b'9')]))?;
        let digit = builder.byte_set(digit_set())?;
        let tail = builder.star(digit)?;
        let positive = builder.seq(first, tail);
        return builder.alt(&[zero, positive]);
    }
    let len = digits_len(lo);
    let max_len = pow10(len) - 1;
    let lo_text = format_fixed(lo, len);
    let hi_text = format_fixed(max_len, len);
    let fixed = build_fixed_range(builder, lo_text.as_bytes(), hi_text.as_bytes())?;
    let mut parts = Vec::new();
    parts.push(builder.byte_set(ByteSet::from_ranges(vec![(b'1', b'9')]))?);
    for _ in 0..len {
        parts.push(builder.byte_set(digit_set())?);
    }
    let tail_digit = builder.byte_set(digit_set())?;
    parts.push(builder.star(tail_digit)?);
    let longer = seq_all(builder, parts)?;
    builder.alt(&[fixed, longer])
}

fn build_integer_range(
    builder: &mut NfaBuilder,
    lower: Option<i128>,
    upper: Option<i128>,
) -> Result<Frag> {
    let mut branches = Vec::new();
    let nonnegative_lo = lower.unwrap_or(0).max(0);
    let nonnegative_hi = upper;
    let includes_zero = nonnegative_lo == 0 && nonnegative_hi.is_none_or(|hi| hi >= 0);
    if nonnegative_hi.is_none_or(|hi| hi >= nonnegative_lo) {
        branches.push(build_nonnegative_range(
            builder,
            nonnegative_lo,
            nonnegative_hi,
        )?);
    }
    if includes_zero {
        branches.push(builder.literal(b"-0")?);
    }
    if lower.is_none_or(|lo| lo < 0) {
        let magnitude_hi = lower.map(|lo| -lo);
        let magnitude_lo = upper
            .and_then(|hi| (hi < 0).then_some(-hi))
            .unwrap_or(1)
            .max(1);
        if magnitude_hi.is_none_or(|hi| hi >= magnitude_lo) {
            let minus = builder.literal(b"-")?;
            let magnitude = build_nonnegative_range(builder, magnitude_lo, magnitude_hi)?;
            branches.push(builder.seq(minus, magnitude));
        }
    }
    if branches.is_empty() {
        return Err(invalid("integer bounds are empty"));
    }
    if branches.len() == 1 {
        return Ok(branches[0]);
    }
    builder.alt(&branches)
}

#[derive(Clone, Debug)]
struct ExactNumber {
    raw: String,
}

struct Decimal {
    negative: bool,
    digits: String,
    scale: i32,
}

impl ExactNumber {
    fn parse(raw: String) -> Result<Self> {
        let _ = parse_decimal(&raw)?;
        Ok(Self { raw })
    }

    fn literal(&self) -> &str {
        &self.raw
    }

    fn decimal(&self) -> Result<Decimal> {
        parse_decimal(&self.raw)
    }

    fn canonical_key(&self) -> Result<String> {
        let mut decimal = self.decimal()?;
        let trimmed = decimal.digits.trim_start_matches('0');
        if trimmed.is_empty() {
            return Ok("0".to_owned());
        }
        let mut digits = trimmed.to_owned();
        while digits.ends_with('0') {
            digits.pop();
            decimal.scale = decimal
                .scale
                .checked_add(1)
                .ok_or_else(|| unsupported("schema number exponent overflow"))?;
        }
        let sign = if decimal.negative { "-" } else { "" };
        Ok(format!("{sign}{digits}e{}", decimal.scale))
    }

    fn is_integer(&self) -> Result<bool> {
        let decimal = self.decimal()?;
        let digits = decimal.digits.trim_start_matches('0');
        if digits.is_empty() || decimal.scale >= 0 {
            return Ok(true);
        }
        let needed = usize::try_from(-i64::from(decimal.scale))
            .map_err(|_| unsupported("schema number exponent overflow"))?;
        Ok(needed <= digits.len()
            && digits.as_bytes()[digits.len() - needed..]
                .iter()
                .all(|&byte| byte == b'0'))
    }

    fn integer_bound(&self, exclusive: bool, lower: bool) -> Result<i128> {
        let decimal = self.decimal()?;
        let digits = decimal.digits.trim_start_matches('0');
        if digits.is_empty() {
            let floor = 0_i128;
            let ceil = 0_i128;
            return Ok(if lower {
                if exclusive { floor + 1 } else { ceil }
            } else if exclusive {
                ceil - 1
            } else {
                floor
            });
        }
        let mut coefficient = 0_i128;
        for byte in digits.bytes() {
            coefficient = coefficient
                .checked_mul(10)
                .and_then(|value| value.checked_add(i128::from(byte - b'0')))
                .ok_or_else(|| unsupported("integer bound exceeds supported range"))?;
        }
        let (integer_part, remainder) = if decimal.scale >= 0 {
            let scale = usize::try_from(decimal.scale)
                .map_err(|_| unsupported("integer bound exceeds supported range"))?;
            if scale > 38 {
                return Err(unsupported("integer bound exceeds supported range"));
            }
            let value = coefficient
                .checked_mul(pow10(scale))
                .ok_or_else(|| unsupported("integer bound exceeds supported range"))?;
            (value, false)
        } else {
            let negative_scale = i64::from(decimal.scale).unsigned_abs();
            if negative_scale > 38 {
                (0, true)
            } else {
                let scale = usize::try_from(negative_scale)
                    .map_err(|_| unsupported("integer bound exceeds supported range"))?;
                let divisor = pow10(scale);
                (coefficient / divisor, coefficient % divisor != 0)
            }
        };
        let (floor_magnitude, ceil_magnitude) = if remainder {
            (
                integer_part,
                integer_part
                    .checked_add(1)
                    .ok_or_else(|| unsupported("integer bound exceeds supported range"))?,
            )
        } else {
            (integer_part, integer_part)
        };
        let (floor, ceil) = if decimal.negative {
            (-ceil_magnitude, -floor_magnitude)
        } else {
            (floor_magnitude, ceil_magnitude)
        };
        if !within_bound(floor) || !within_bound(ceil) {
            return Err(unsupported("integer bound exceeds supported range"));
        }
        let bound = if lower {
            if exclusive { floor + 1 } else { ceil }
        } else if exclusive {
            ceil - 1
        } else {
            floor
        };
        if !within_bound(bound) {
            return Err(unsupported("integer bound exceeds supported range"));
        }
        Ok(bound)
    }
}

fn parse_decimal(raw: &str) -> Result<Decimal> {
    let bytes = raw.as_bytes();
    let mut index = 0_usize;
    let negative = bytes.first() == Some(&b'-');
    if negative {
        index += 1;
    }
    let integer_start = index;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        index += 1;
    }
    if index == integer_start {
        return Err(invalid("invalid schema number"));
    }
    let integer = &raw[integer_start..index];
    let fraction = if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        let start = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index == start {
            return Err(invalid("invalid schema number"));
        }
        &raw[start..index]
    } else {
        ""
    };
    let mut exponent = 0_i32;
    if index < bytes.len() && matches!(bytes[index], b'e' | b'E') {
        index += 1;
        let mut sign = 1_i32;
        if index < bytes.len() && matches!(bytes[index], b'+' | b'-') {
            if bytes[index] == b'-' {
                sign = -1;
            }
            index += 1;
        }
        let start = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index == start || index - start > 6 {
            return Err(unsupported(
                "schema number exponent exceeds supported range",
            ));
        }
        let value: i32 = raw[start..index]
            .parse()
            .map_err(|_| unsupported("schema number exponent exceeds supported range"))?;
        exponent = sign
            .checked_mul(value)
            .ok_or_else(|| unsupported("schema number exponent exceeds supported range"))?;
    }
    if index != bytes.len() {
        return Err(invalid("invalid schema number"));
    }
    let fraction_len = i32::try_from(fraction.len())
        .map_err(|_| unsupported("schema number exceeds supported range"))?;
    let scale = exponent
        .checked_sub(fraction_len)
        .ok_or_else(|| unsupported("schema number exponent exceeds supported range"))?;
    let digits = format!("{integer}{fraction}");
    Ok(Decimal {
        negative,
        digits,
        scale,
    })
}

#[allow(clippy::too_many_lines)]
fn scan_schema(bytes: &[u8]) -> Result<Vec<String>> {
    enum Frame {
        Object {
            expect_key: bool,
            keys: HashSet<String>,
        },
        Array,
    }
    fn skip_string(bytes: &[u8], mut index: usize) -> Result<usize> {
        index += 1;
        while index < bytes.len() {
            match bytes[index] {
                b'"' => return Ok(index + 1),
                b'\\' => {
                    index += 2;
                    if index > bytes.len() {
                        return Err(invalid("truncated schema string"));
                    }
                }
                _ => index += 1,
            }
        }
        Err(invalid("truncated schema string"))
    }
    let mut numbers = Vec::new();
    let mut stack: Vec<Frame> = Vec::new();
    let mut index = 0_usize;
    while index < bytes.len() {
        match bytes[index] {
            b'{' => {
                if stack.len() + 1 > MAX_SCHEMA_DEPTH {
                    return Err(limit("schema depth limit exceeded"));
                }
                stack.push(Frame::Object {
                    expect_key: true,
                    keys: HashSet::new(),
                });
                index += 1;
            }
            b'[' => {
                if stack.len() + 1 > MAX_SCHEMA_DEPTH {
                    return Err(limit("schema depth limit exceeded"));
                }
                stack.push(Frame::Array);
                index += 1;
            }
            b'}' | b']' => {
                if stack.pop().is_none() {
                    return Err(invalid("invalid schema JSON structure"));
                }
                index += 1;
            }
            b',' => {
                if let Some(Frame::Object { expect_key, .. }) = stack.last_mut() {
                    *expect_key = true;
                }
                index += 1;
            }
            b':' => {
                if let Some(Frame::Object { expect_key, .. }) = stack.last_mut() {
                    *expect_key = false;
                }
                index += 1;
            }
            b'"' => {
                let start = index;
                index = skip_string(bytes, index)?;
                let is_key = matches!(
                    stack.last(),
                    Some(Frame::Object {
                        expect_key: true,
                        ..
                    })
                );
                if is_key {
                    let key: String = serde_json::from_slice(&bytes[start..index])
                        .map_err(|_| invalid("invalid schema object key"))?;
                    if let Some(Frame::Object { expect_key, keys }) = stack.last_mut() {
                        if !keys.insert(key) {
                            return Err(invalid("duplicate JSON object key in schema"));
                        }
                        *expect_key = false;
                    }
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = index;
                while index < bytes.len()
                    && matches!(bytes[index], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    index += 1;
                }
                numbers.push(
                    String::from_utf8(bytes[start..index].to_vec())
                        .map_err(|_| invalid("invalid schema number"))?,
                );
            }
            _ => index += 1,
        }
    }
    if !stack.is_empty() {
        return Err(invalid("truncated schema JSON"));
    }
    Ok(numbers)
}

/// Borrowed identity key for one immutable `Value::Number` field. Every key is
/// an actual non-ZST numeric field, so identity is unique and never cast to an
/// integer. Identity, not numeric equality, is required: distinct spellings
/// can round to the same f64, and the ordered immutable tree keeps every field
/// stationary for the lifetime `'a` of the map, so no key can dangle.
#[derive(Clone, Copy)]
struct NumberRef<'a>(&'a Number);

impl PartialEq for NumberRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for NumberRef<'_> {}

impl Hash for NumberRef<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::ptr::hash(self.0, state);
    }
}

type ExactNumbers<'a> = HashMap<NumberRef<'a>, ExactNumber>;

fn collect_exact<'a>(
    value: &'a Value,
    raw: &mut impl Iterator<Item = String>,
    exact: &mut ExactNumbers<'a>,
) -> Result<()> {
    match value {
        Value::Number(number) => {
            let token = raw
                .next()
                .ok_or_else(|| invalid("schema number scan mismatch"))?;
            let parsed = ExactNumber::parse(token)?;
            exact.insert(NumberRef(number), parsed);
        }
        Value::Array(items) => {
            for item in items {
                collect_exact(item, raw, exact)?;
            }
        }
        Value::Object(map) => {
            for value in map.values() {
                collect_exact(value, raw, exact)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn exact_for<'a, 'e>(value: &'a Value, exact: &'e ExactNumbers<'a>) -> Result<&'e ExactNumber> {
    let number = value
        .as_number()
        .ok_or_else(|| invalid("numeric schema value must be a number"))?;
    exact
        .get(&NumberRef(number))
        .ok_or_else(|| invalid("missing exact schema number"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SchemaType {
    Object,
    Array,
    String,
    Number,
    Integer,
    Boolean,
    Null,
}

fn parse_type_name(name: &str) -> Result<SchemaType> {
    match name {
        "object" => Ok(SchemaType::Object),
        "array" => Ok(SchemaType::Array),
        "string" => Ok(SchemaType::String),
        "number" => Ok(SchemaType::Number),
        "integer" => Ok(SchemaType::Integer),
        "boolean" => Ok(SchemaType::Boolean),
        "null" => Ok(SchemaType::Null),
        _ => Err(unsupported("unsupported JSON schema type")),
    }
}

fn parse_types(value: &Value) -> Result<Vec<SchemaType>> {
    let mut types = Vec::new();
    match value {
        Value::String(name) => types.push(parse_type_name(name)?),
        Value::Array(items) => {
            if items.is_empty() {
                return Err(invalid("schema type list is empty"));
            }
            for item in items {
                let name = item
                    .as_str()
                    .ok_or_else(|| invalid("schema type name must be a string"))?;
                let kind = parse_type_name(name)?;
                if types.contains(&kind) {
                    return Err(invalid("duplicate schema type"));
                }
                types.push(kind);
            }
        }
        _ => return Err(invalid("schema type must be a string or list")),
    }
    Ok(types)
}

fn parse_bound<'a, 'e>(value: &'a Value, exact: &'e ExactNumbers<'a>) -> Result<&'e ExactNumber> {
    exact_for(value, exact)
}

fn parse_nonnegative(value: &Value) -> Result<usize> {
    let count = value
        .as_u64()
        .ok_or_else(|| invalid("schema bound must be a nonnegative integer"))?;
    let count =
        usize::try_from(count).map_err(|_| invalid("schema bound exceeds platform size"))?;
    if count > MAX_REPETITION_BOUND {
        return Err(limit("schema repetition bound exceeds supported limit"));
    }
    Ok(count)
}

struct Node<'a, 'e> {
    types: Option<Vec<SchemaType>>,
    enum_values: Option<&'a Vec<Value>>,
    const_value: Option<&'a Value>,
    properties: Option<&'a Map<String, Value>>,
    required: Option<Vec<String>>,
    additional_properties: bool,
    items: Option<&'a Value>,
    min_length: Option<usize>,
    max_length: Option<usize>,
    min_items: Option<usize>,
    max_items: Option<usize>,
    minimum: Option<&'e ExactNumber>,
    maximum: Option<&'e ExactNumber>,
    exclusive_minimum: Option<&'e ExactNumber>,
    exclusive_maximum: Option<&'e ExactNumber>,
}

fn parse_node<'a, 'e>(
    object: &'a Map<String, Value>,
    exact: &'e ExactNumbers<'a>,
) -> Result<Node<'a, 'e>> {
    let mut node = Node {
        types: None,
        enum_values: None,
        const_value: None,
        properties: None,
        required: None,
        additional_properties: false,
        items: None,
        min_length: None,
        max_length: None,
        min_items: None,
        max_items: None,
        minimum: None,
        maximum: None,
        exclusive_minimum: None,
        exclusive_maximum: None,
    };
    for (key, value) in object {
        match key.as_str() {
            "title" | "description" | "$schema" | "$id" | "default" | "examples" | "deprecated"
            | "readOnly" | "writeOnly" | "$comment" => {}
            "type" => node.types = Some(parse_types(value)?),
            "enum" => {
                let values = value
                    .as_array()
                    .ok_or_else(|| invalid("schema enum must be an array"))?;
                if values.is_empty() {
                    return Err(invalid("schema enum is empty"));
                }
                node.enum_values = Some(values);
            }
            "const" => node.const_value = Some(value),
            "properties" => {
                node.properties = Some(
                    value
                        .as_object()
                        .ok_or_else(|| invalid("schema properties must be an object"))?,
                );
            }
            "required" => {
                let values = value
                    .as_array()
                    .ok_or_else(|| invalid("schema required must be an array"))?;
                let mut required = Vec::with_capacity(values.len());
                let mut seen: HashSet<&str> = HashSet::with_capacity(values.len());
                for item in values {
                    let name = item
                        .as_str()
                        .ok_or_else(|| invalid("schema required entry must be a string"))?;
                    if !seen.insert(name) {
                        return Err(invalid("duplicate schema required key"));
                    }
                    required.push(name.to_owned());
                }
                node.required = Some(required);
            }
            "additionalProperties" => match value {
                Value::Bool(false) => node.additional_properties = true,
                Value::Bool(true) => {
                    return Err(unsupported(
                        "open objects are unsupported; additionalProperties must be false",
                    ));
                }
                _ => {
                    return Err(unsupported(
                        "schema-valued additionalProperties is unsupported",
                    ));
                }
            },
            "items" => {
                if !value.is_object() {
                    return Err(unsupported("array items must be a schema object"));
                }
                node.items = Some(value);
            }
            "minLength" => node.min_length = Some(parse_nonnegative(value)?),
            "maxLength" => node.max_length = Some(parse_nonnegative(value)?),
            "minItems" => node.min_items = Some(parse_nonnegative(value)?),
            "maxItems" => node.max_items = Some(parse_nonnegative(value)?),
            "minimum" => node.minimum = Some(parse_bound(value, exact)?),
            "maximum" => node.maximum = Some(parse_bound(value, exact)?),
            "exclusiveMinimum" => node.exclusive_minimum = Some(parse_bound(value, exact)?),
            "exclusiveMaximum" => node.exclusive_maximum = Some(parse_bound(value, exact)?),
            _ => return Err(unsupported("unsupported JSON schema keyword")),
        }
    }
    Ok(node)
}

fn value_matches_type<'a>(
    value: &'a Value,
    kind: SchemaType,
    exact: &ExactNumbers<'a>,
) -> Result<bool> {
    Ok(match kind {
        SchemaType::Object => value.is_object(),
        SchemaType::Array => value.is_array(),
        SchemaType::String => value.is_string(),
        SchemaType::Number => value.is_number(),
        SchemaType::Integer => {
            if value.is_number() {
                exact_for(value, exact)?.is_integer()?
            } else {
                false
            }
        }
        SchemaType::Boolean => value.is_boolean(),
        SchemaType::Null => value.is_null(),
    })
}

fn compile_literal<'a>(
    builder: &mut NfaBuilder,
    value: &'a Value,
    exact: &ExactNumbers<'a>,
) -> Result<Frag> {
    match value {
        Value::Null => builder.literal(b"null"),
        Value::Bool(true) => builder.literal(b"true"),
        Value::Bool(false) => builder.literal(b"false"),
        Value::String(text) => build_json_key(builder, text),
        Value::Number(_) => {
            let number = exact_for(value, exact)?;
            builder.literal(number.literal().as_bytes())
        }
        Value::Array(_) | Value::Object(_) => Err(unsupported(
            "enum and const support scalar JSON values only",
        )),
    }
}

fn compile_enum_const<'a, 'e>(
    builder: &mut NfaBuilder,
    node: &Node<'a, 'e>,
    exact: &'e ExactNumbers<'a>,
) -> Result<Frag> {
    if node.const_value.is_some() && node.enum_values.is_some() {
        return Err(unsupported("const and enum together are unsupported"));
    }
    let values: Vec<&Value> = if let Some(value) = node.const_value {
        vec![value]
    } else if let Some(values) = node.enum_values {
        values.iter().collect()
    } else {
        return Err(invalid("schema has no enum or const"));
    };
    if node.properties.is_some()
        || node.required.is_some()
        || node.additional_properties
        || node.items.is_some()
        || node.min_length.is_some()
        || node.max_length.is_some()
        || node.min_items.is_some()
        || node.max_items.is_some()
        || node.minimum.is_some()
        || node.maximum.is_some()
        || node.exclusive_minimum.is_some()
        || node.exclusive_maximum.is_some()
    {
        return Err(unsupported(
            "enum or const combined with other assertions is unsupported",
        ));
    }
    let mut keys: HashSet<String> = HashSet::with_capacity(values.len());
    for value in &values {
        let key = match value {
            Value::Null => "null".to_owned(),
            Value::Bool(flag) => format!("b:{flag}"),
            Value::String(text) => format!("s:{text}"),
            Value::Number(_) => format!("n:{}", exact_for(value, exact)?.canonical_key()?),
            Value::Array(_) | Value::Object(_) => {
                return Err(unsupported(
                    "enum and const support scalar JSON values only",
                ));
            }
        };
        if !keys.insert(key) {
            return Err(invalid("duplicate enum value"));
        }
        if let Some(types) = &node.types
            && !types.iter().try_fold(false, |matched, &kind| {
                Ok::<bool, ExecutorError>(matched || value_matches_type(value, kind, exact)?)
            })?
        {
            return Err(invalid("enum or const value disagrees with declared type"));
        }
    }
    let mut branches = Vec::with_capacity(values.len());
    for value in values {
        branches.push(compile_literal(builder, value, exact)?);
    }
    if branches.len() == 1 {
        Ok(branches[0])
    } else {
        builder.alt(&branches)
    }
}

fn compile_object<'a, 'e>(
    builder: &mut NfaBuilder,
    node: &Node<'a, 'e>,
    exact: &'e ExactNumbers<'a>,
    depth: usize,
) -> Result<Frag> {
    let empty = Map::new();
    let properties = node.properties.unwrap_or(&empty);
    let required: HashSet<&str> = node
        .required
        .iter()
        .flat_map(|names| names.iter().map(String::as_str))
        .collect();
    for name in &required {
        if !properties.contains_key(*name) {
            return Err(invalid(
                "required key is not declared in closed object properties",
            ));
        }
    }
    let start = builder.state()?;
    let after_open = builder.state()?;
    builder.add_trans(start, ByteSet::single(b'{'), after_open);
    let count = properties.len();
    let mut no_states = Vec::with_capacity(count + 1);
    let mut yes_states = Vec::with_capacity(count + 1);
    for _ in 0..=count {
        no_states.push(builder.state()?);
        yes_states.push(builder.state()?);
    }
    builder.add_eps(after_open, no_states[0]);
    for (index, (name, value)) in properties.iter().enumerate() {
        let key = build_json_key(builder, name)?;
        let colon = builder.literal(b":")?;
        let value = compile_schema(builder, value, exact, depth + 1)?;
        let member = builder.seq(key, colon);
        let member = builder.seq(member, value);
        builder.add_eps(no_states[index], member.start);
        let comma = builder.state()?;
        builder.add_trans(yes_states[index], ByteSet::single(b','), comma);
        builder.add_eps(comma, member.start);
        builder.add_eps(member.end, yes_states[index + 1]);
        if !required.contains(name.as_str()) {
            builder.add_eps(no_states[index], no_states[index + 1]);
            builder.add_eps(yes_states[index], yes_states[index + 1]);
        }
    }
    let end = builder.state()?;
    builder.add_trans(no_states[count], ByteSet::single(b'}'), end);
    builder.add_trans(yes_states[count], ByteSet::single(b'}'), end);
    Ok(Frag { start, end })
}

fn compile_array<'a, 'e>(
    builder: &mut NfaBuilder,
    node: &Node<'a, 'e>,
    exact: &'e ExactNumbers<'a>,
    depth: usize,
) -> Result<Frag> {
    let items = node
        .items
        .ok_or_else(|| unsupported("array schema requires items"))?;
    let min = node.min_items.unwrap_or(0);
    let max = node.max_items;
    if let Some(max) = max
        && max < min
    {
        return Err(invalid("array bounds are empty"));
    }
    if max == Some(0) {
        let _ = compile_schema(builder, items, exact, depth + 1)?;
    }
    let start = builder.state()?;
    let after_open = builder.state()?;
    builder.add_trans(start, ByteSet::single(b'['), after_open);
    let end = builder.state()?;
    if let Some(max) = max {
        let mut at = Vec::with_capacity(max + 1);
        for _ in 0..=max {
            at.push(builder.state()?);
        }
        builder.add_eps(after_open, at[0]);
        for count in 0..=max {
            if count >= min {
                builder.add_trans(at[count], ByteSet::single(b']'), end);
            }
            if count < max {
                let item = compile_schema(builder, items, exact, depth + 1)?;
                if count == 0 {
                    builder.add_eps(at[0], item.start);
                } else {
                    builder.add_trans(at[count], ByteSet::single(b','), item.start);
                }
                builder.add_eps(item.end, at[count + 1]);
            }
        }
        return Ok(Frag { start, end });
    }
    let mut current = after_open;
    for count in 0..min {
        let item = compile_schema(builder, items, exact, depth + 1)?;
        if count == 0 {
            builder.add_eps(current, item.start);
        } else {
            builder.add_trans(current, ByteSet::single(b','), item.start);
        }
        let next = builder.state()?;
        builder.add_eps(item.end, next);
        current = next;
    }
    let loop_item = compile_schema(builder, items, exact, depth + 1)?;
    let loop_state = builder.state()?;
    builder.add_eps(loop_item.end, loop_state);
    if min == 0 {
        builder.add_trans(after_open, ByteSet::single(b']'), end);
        builder.add_eps(after_open, loop_item.start);
    } else {
        builder.add_trans(current, ByteSet::single(b']'), end);
        builder.add_trans(current, ByteSet::single(b','), loop_item.start);
    }
    builder.add_trans(loop_state, ByteSet::single(b']'), end);
    builder.add_trans(loop_state, ByteSet::single(b','), loop_item.start);
    Ok(Frag { start, end })
}

fn compile_string(builder: &mut NfaBuilder, node: &Node<'_, '_>) -> Result<Frag> {
    let min = node.min_length.unwrap_or(0);
    let max = node.max_length;
    if let Some(max) = max
        && max < min
    {
        return Err(invalid("string bounds are empty"));
    }
    let start = builder.state()?;
    let after_quote = builder.state()?;
    builder.add_trans(start, ByteSet::single(b'"'), after_quote);
    let end = builder.state()?;
    if let Some(max) = max {
        let mut at = Vec::with_capacity(max + 1);
        for _ in 0..=max {
            at.push(builder.state()?);
        }
        builder.add_eps(after_quote, at[0]);
        for count in 0..=max {
            if count >= min {
                builder.add_trans(at[count], ByteSet::single(b'"'), end);
            }
            if count < max {
                let character = build_json_char(builder)?;
                builder.add_eps(at[count], character.start);
                builder.add_eps(character.end, at[count + 1]);
            }
        }
        return Ok(Frag { start, end });
    }
    let mut current = after_quote;
    for _ in 0..min {
        let character = build_json_char(builder)?;
        builder.add_eps(current, character.start);
        let next = builder.state()?;
        builder.add_eps(character.end, next);
        current = next;
    }
    let loop_char = build_json_char(builder)?;
    let loop_state = builder.state()?;
    builder.add_eps(loop_char.end, loop_state);
    if min == 0 {
        builder.add_trans(after_quote, ByteSet::single(b'"'), end);
        builder.add_eps(after_quote, loop_char.start);
    } else {
        builder.add_trans(current, ByteSet::single(b'"'), end);
        builder.add_eps(current, loop_char.start);
    }
    builder.add_trans(loop_state, ByteSet::single(b'"'), end);
    builder.add_eps(loop_state, loop_char.start);
    Ok(Frag { start, end })
}

fn compile_integer(builder: &mut NfaBuilder, node: &Node<'_, '_>) -> Result<Frag> {
    let mut lower: Option<i128> = None;
    let mut upper: Option<i128> = None;
    if let Some(value) = &node.minimum {
        let bound = value.integer_bound(false, true)?;
        lower = Some(lower.map_or(bound, |old| old.max(bound)));
    }
    if let Some(value) = &node.exclusive_minimum {
        let bound = value.integer_bound(true, true)?;
        lower = Some(lower.map_or(bound, |old| old.max(bound)));
    }
    if let Some(value) = &node.maximum {
        let bound = value.integer_bound(false, false)?;
        upper = Some(upper.map_or(bound, |old| old.min(bound)));
    }
    if let Some(value) = &node.exclusive_maximum {
        let bound = value.integer_bound(true, false)?;
        upper = Some(upper.map_or(bound, |old| old.min(bound)));
    }
    if let (Some(lower), Some(upper)) = (lower, upper)
        && lower > upper
    {
        return Err(invalid("integer bounds are empty"));
    }
    if lower.is_none() && upper.is_none() {
        return build_json_number(builder, false);
    }
    build_integer_range(builder, lower, upper)
}

fn compile_schema<'a>(
    builder: &mut NfaBuilder,
    schema: &'a Value,
    exact: &ExactNumbers<'a>,
    depth: usize,
) -> Result<Frag> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(limit("schema depth limit exceeded"));
    }
    let object = schema
        .as_object()
        .ok_or_else(|| unsupported("schema must be a JSON object"))?;
    let node = parse_node(object, exact)?;
    if node.enum_values.is_some() || node.const_value.is_some() {
        return compile_enum_const(builder, &node, exact);
    }
    let types = node
        .types
        .as_ref()
        .ok_or_else(|| unsupported("schema requires type or enum/const"))?;
    let has_object = types.contains(&SchemaType::Object);
    let has_array = types.contains(&SchemaType::Array);
    let has_string = types.contains(&SchemaType::String);
    let has_number = types.contains(&SchemaType::Number);
    let has_integer = types.contains(&SchemaType::Integer);
    let object_keywords =
        node.properties.is_some() || node.required.is_some() || node.additional_properties;
    let array_keywords =
        node.items.is_some() || node.min_items.is_some() || node.max_items.is_some();
    let string_keywords = node.min_length.is_some() || node.max_length.is_some();
    let numeric_bounds = node.minimum.is_some()
        || node.maximum.is_some()
        || node.exclusive_minimum.is_some()
        || node.exclusive_maximum.is_some();
    if object_keywords && !has_object {
        return Err(unsupported("object keywords require object type"));
    }
    if array_keywords && !has_array {
        return Err(unsupported("array keywords require array type"));
    }
    if string_keywords && !has_string {
        return Err(unsupported("string bounds require string type"));
    }
    if numeric_bounds && has_number {
        return Err(unsupported(
            "numeric bounds are supported only for integer schemas",
        ));
    }
    if numeric_bounds && !has_integer {
        return Err(unsupported("numeric bounds require integer type"));
    }
    let mut branches = Vec::with_capacity(types.len());
    for &kind in types {
        let branch = match kind {
            SchemaType::Object => compile_object(builder, &node, exact, depth)?,
            SchemaType::Array => compile_array(builder, &node, exact, depth)?,
            SchemaType::String => compile_string(builder, &node)?,
            SchemaType::Number => build_json_number(builder, true)?,
            SchemaType::Integer => compile_integer(builder, &node)?,
            SchemaType::Boolean => {
                let yes = builder.literal(b"true")?;
                let no = builder.literal(b"false")?;
                builder.alt(&[yes, no])?
            }
            SchemaType::Null => builder.literal(b"null")?,
        };
        branches.push(branch);
    }
    if branches.len() == 1 {
        Ok(branches[0])
    } else {
        builder.alt(&branches)
    }
}

pub(crate) fn compile(schema: &[u8], builder: &mut NfaBuilder) -> Result<(u32, u32)> {
    if schema.is_empty() {
        return Err(invalid("schema is empty"));
    }
    if schema.len() > MAX_SCHEMA_BYTES {
        return Err(limit("schema exceeds byte limit"));
    }
    let value: Value =
        serde_json::from_slice(schema).map_err(|_| invalid("invalid schema JSON"))?;
    let raw_numbers = scan_schema(schema)?;
    let mut raw_iter = raw_numbers.into_iter();
    let value_ref = &value;
    let mut exact = HashMap::new();
    collect_exact(value_ref, &mut raw_iter, &mut exact)?;
    if raw_iter.next().is_some() {
        return Err(invalid("schema number scan mismatch"));
    }
    let fragment = compile_schema(builder, value_ref, &exact, 0)?;
    Ok((fragment.start, fragment.end))
}
