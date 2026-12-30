use std::collections::HashMap;
use std::fmt::Write as _;
use std::rc::Rc;

use minifield_engine_api::{ExecutorError, Result};

use super::bytes::ByteSet;

pub(crate) const DEAD: u32 = u32::MAX;
const MAX_NFA_STATES: usize = 32_768;
const MAX_DFA_STATES: usize = 4_096;
const MAX_CLOSURE_ENTRIES: usize = 1_000_000;
const MAX_DFA_WORK: usize = 8_000_000;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Frag {
    pub(crate) start: u32,
    pub(crate) end: u32,
}

#[derive(Default)]
pub(crate) struct NfaBuilder {
    eps: Vec<Vec<u32>>,
    trans: Vec<Vec<(ByteSet, u32)>>,
}

impl NfaBuilder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn state(&mut self) -> Result<u32> {
        if self.eps.len() >= MAX_NFA_STATES {
            return Err(ExecutorError::ResourceLimit(
                "schema grammar state limit exceeded",
            ));
        }
        let id = u32::try_from(self.eps.len())
            .map_err(|_| ExecutorError::Overflow("schema grammar state index"))?;
        self.eps.push(Vec::new());
        self.trans.push(Vec::new());
        Ok(id)
    }

    pub(crate) fn add_eps(&mut self, from: u32, to: u32) {
        self.eps[from as usize].push(to);
    }

    pub(crate) fn add_trans(&mut self, from: u32, bytes: ByteSet, to: u32) {
        if bytes.is_empty() {
            return;
        }
        self.trans[from as usize].push((bytes, to));
    }

    pub(crate) fn literal(&mut self, bytes: &[u8]) -> Result<Frag> {
        let start = self.state()?;
        let mut current = start;
        for &byte in bytes {
            let next = self.state()?;
            self.add_trans(current, ByteSet::single(byte), next);
            current = next;
        }
        Ok(Frag {
            start,
            end: current,
        })
    }

    pub(crate) fn byte_set(&mut self, bytes: ByteSet) -> Result<Frag> {
        let start = self.state()?;
        let end = self.state()?;
        self.add_trans(start, bytes, end);
        Ok(Frag { start, end })
    }

    pub(crate) fn seq(&mut self, left: Frag, right: Frag) -> Frag {
        self.add_eps(left.end, right.start);
        Frag {
            start: left.start,
            end: right.end,
        }
    }

    pub(crate) fn alt(&mut self, branches: &[Frag]) -> Result<Frag> {
        let start = self.state()?;
        let end = self.state()?;
        for branch in branches {
            self.add_eps(start, branch.start);
            self.add_eps(branch.end, end);
        }
        Ok(Frag { start, end })
    }

    pub(crate) fn star(&mut self, branch: Frag) -> Result<Frag> {
        let start = self.state()?;
        let end = self.state()?;
        self.add_eps(start, branch.start);
        self.add_eps(start, end);
        self.add_eps(branch.end, branch.start);
        self.add_eps(branch.end, end);
        Ok(Frag { start, end })
    }
}

pub(crate) struct Production {
    pub(crate) transitions: [u32; 256],
    pub(crate) accept: bool,
}

impl Production {
    pub(crate) fn is_finished(&self) -> bool {
        self.accept && self.transitions.iter().all(|&target| target == DEAD)
    }
}

fn epsilon_closures(builder: &NfaBuilder) -> Result<Vec<Vec<u32>>> {
    let count = builder.eps.len();
    let mut marks = vec![0_u32; count];
    let mut stamp = 0_u32;
    let mut total = 0_usize;
    let mut closures = Vec::with_capacity(count);
    for start in 0..count {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            marks.fill(0);
            stamp = 1;
        }
        let start_state = u32::try_from(start)
            .map_err(|_| ExecutorError::Overflow("schema grammar state index"))?;
        let mut stack = vec![start_state];
        let mut out = Vec::new();
        while let Some(state) = stack.pop() {
            let index = state as usize;
            if marks[index] != stamp {
                marks[index] = stamp;
                out.push(state);
                stack.extend_from_slice(&builder.eps[index]);
            }
        }
        out.sort_unstable();
        total = total
            .checked_add(out.len())
            .ok_or(ExecutorError::ResourceLimit(
                "schema closure storage limit exceeded",
            ))?;
        if total > MAX_CLOSURE_ENTRIES {
            return Err(ExecutorError::ResourceLimit(
                "schema closure storage limit exceeded",
            ));
        }
        closures.push(out);
    }
    Ok(closures)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn build_dfa(builder: &NfaBuilder, start: u32, accept: u32) -> Result<Vec<Production>> {
    let closures = epsilon_closures(builder)?;
    let start_subset: Rc<[u32]> = Rc::from(closures[start as usize].as_slice());
    let mut interned: HashMap<Rc<[u32]>, u32> = HashMap::new();
    let mut subsets: Vec<Rc<[u32]>> = Vec::new();
    let mut rows: Vec<[u32; 256]> = Vec::new();
    let start_id = u32::try_from(subsets.len())
        .map_err(|_| ExecutorError::Overflow("schema grammar DFA state"))?;
    interned.insert(Rc::clone(&start_subset), start_id);
    subsets.push(start_subset);
    let mut index = 0_usize;
    let mut work = 0_usize;
    while index < subsets.len() {
        let subset = Rc::clone(&subsets[index]);
        let mut row = [DEAD; 256];
        for byte in 0..=255_u8 {
            work = work
                .checked_add(subset.len())
                .ok_or(ExecutorError::ResourceLimit(
                    "schema grammar subset work limit exceeded",
                ))?;
            if work > MAX_DFA_WORK {
                return Err(ExecutorError::ResourceLimit(
                    "schema grammar subset work limit exceeded",
                ));
            }
            let mut next: Vec<u32> = Vec::new();
            for &state in subset.iter() {
                for (bytes, target) in &builder.trans[state as usize] {
                    if bytes.contains(byte) {
                        next.extend_from_slice(&closures[*target as usize]);
                    }
                }
            }
            if next.is_empty() {
                continue;
            }
            next.sort_unstable();
            next.dedup();
            let key: Rc<[u32]> = Rc::from(next.as_slice());
            let target = if let Some(&id) = interned.get(&key) {
                id
            } else {
                if subsets.len() >= MAX_DFA_STATES {
                    return Err(ExecutorError::ResourceLimit(
                        "schema grammar automaton state limit exceeded",
                    ));
                }
                let id = u32::try_from(subsets.len())
                    .map_err(|_| ExecutorError::Overflow("schema grammar DFA state"))?;
                interned.insert(Rc::clone(&key), id);
                subsets.push(key);
                id
            };
            row[usize::from(byte)] = target;
        }
        rows.push(row);
        index += 1;
    }
    let accepts: Vec<bool> = subsets
        .iter()
        .map(|subset| subset.binary_search(&accept).is_ok())
        .collect();
    let mut reverse: Vec<Vec<u32>> = vec![Vec::new(); subsets.len()];
    for (from, row) in rows.iter().enumerate() {
        let mut targets: Vec<u32> = row
            .iter()
            .copied()
            .filter(|&target| target != DEAD)
            .collect();
        targets.sort_unstable();
        targets.dedup();
        let from =
            u32::try_from(from).map_err(|_| ExecutorError::Overflow("schema grammar DFA state"))?;
        for target in targets {
            reverse[target as usize].push(from);
        }
    }
    let mut live = vec![false; subsets.len()];
    let mut stack: Vec<u32> = accepts
        .iter()
        .enumerate()
        .filter(|&(_, &accept)| accept)
        .map(|(index, _)| {
            u32::try_from(index).map_err(|_| ExecutorError::Overflow("schema grammar DFA state"))
        })
        .collect::<Result<Vec<_>>>()?;
    while let Some(state) = stack.pop() {
        let index = state as usize;
        if !live[index] {
            live[index] = true;
            stack.extend_from_slice(&reverse[index]);
        }
    }
    if !live[start_id as usize] {
        return Err(ExecutorError::InvalidArgument(
            "schema accepts no JSON document",
        ));
    }
    let mut mapping = vec![DEAD; subsets.len()];
    mapping[start_id as usize] = 0;
    let mut next_id = 1_u32;
    let mut order = vec![start_id as usize];
    for index in 0..subsets.len() {
        if index != start_id as usize && live[index] {
            mapping[index] = next_id;
            next_id = next_id
                .checked_add(1)
                .ok_or(ExecutorError::Overflow("schema grammar DFA state"))?;
            order.push(index);
        }
    }
    let mut productions = Vec::with_capacity(order.len());
    for index in order {
        let mut transitions = [DEAD; 256];
        for (byte, target) in rows[index].iter().copied().enumerate() {
            if target != DEAD && live[target as usize] {
                transitions[byte] = mapping[target as usize];
            }
        }
        productions.push(Production {
            transitions,
            accept: accepts[index],
        });
    }
    Ok(productions)
}

fn byte_runs(row: &[u32; 256], lo: u8, hi: u8) -> Vec<(u8, u8, u32)> {
    let mut runs: Vec<(u8, u8, u32)> = Vec::new();
    for byte in lo..=hi {
        let target = row[usize::from(byte)];
        if target == DEAD {
            continue;
        }
        if let Some(last) = runs.last_mut()
            && last.2 == target
            && last.1.checked_add(1) == Some(byte)
        {
            last.1 = byte;
        } else {
            runs.push((byte, byte, target));
        }
    }
    runs
}

fn push_scalar_range(ranges: &mut Vec<(u32, u32, u32)>, lo: u32, hi: u32, target: u32) {
    if let Some(last) = ranges.last_mut()
        && last.2 == target
        && last.1.checked_add(1) == Some(lo)
    {
        last.1 = hi;
    } else {
        ranges.push((lo, hi, target));
    }
}

fn scalar_value2(b1: u8, b2: u8) -> u32 {
    (u32::from(b1 & 0x1f) << 6) | u32::from(b2 & 0x3f)
}

fn scalar_value3(b1: u8, b2: u8, b3: u8) -> u32 {
    (u32::from(b1 & 0x0f) << 12) | (u32::from(b2 & 0x3f) << 6) | u32::from(b3 & 0x3f)
}

fn scalar_value4(b1: u8, b2: u8, b3: u8, b4: u8) -> u32 {
    (u32::from(b1 & 0x07) << 18)
        | (u32::from(b2 & 0x3f) << 12)
        | (u32::from(b3 & 0x3f) << 6)
        | u32::from(b4 & 0x3f)
}

#[allow(clippy::too_many_lines)]
fn scalar_ranges(productions: &[Production], state: u32) -> Vec<(u32, u32, u32)> {
    let mut ranges = Vec::new();
    let row = &productions[state as usize].transitions;
    for (lo, hi, target) in byte_runs(row, 0, 0x7f) {
        push_scalar_range(&mut ranges, u32::from(lo), u32::from(hi), target);
    }
    for b1 in 0xc2..=0xdf_u8 {
        let first = row[usize::from(b1)];
        if first == DEAD {
            continue;
        }
        let row1 = &productions[first as usize].transitions;
        for (lo, hi, target) in byte_runs(row1, 0x80, 0xbf) {
            push_scalar_range(
                &mut ranges,
                scalar_value2(b1, lo),
                scalar_value2(b1, hi),
                target,
            );
        }
    }
    for b1 in 0xe0..=0xef_u8 {
        let first = row[usize::from(b1)];
        if first == DEAD {
            continue;
        }
        let (b2_lo, b2_hi) = match b1 {
            0xe0 => (0xa0, 0xbf),
            0xed => (0x80, 0x9f),
            _ => (0x80, 0xbf),
        };
        let row1 = &productions[first as usize].transitions;
        for (run_lo, run_hi, second) in byte_runs(row1, b2_lo, b2_hi) {
            let row2 = &productions[second as usize].transitions;
            for (lo, hi, target) in byte_runs(row2, 0x80, 0xbf) {
                if lo == 0x80 && hi == 0xbf {
                    push_scalar_range(
                        &mut ranges,
                        scalar_value3(b1, run_lo, 0x80),
                        scalar_value3(b1, run_hi, 0xbf),
                        target,
                    );
                } else {
                    for b2 in run_lo..=run_hi {
                        push_scalar_range(
                            &mut ranges,
                            scalar_value3(b1, b2, lo),
                            scalar_value3(b1, b2, hi),
                            target,
                        );
                    }
                }
            }
        }
    }
    for b1 in 0xf0..=0xf4_u8 {
        let first = row[usize::from(b1)];
        if first == DEAD {
            continue;
        }
        let (b2_lo, b2_hi) = match b1 {
            0xf0 => (0x90, 0xbf),
            0xf4 => (0x80, 0x8f),
            _ => (0x80, 0xbf),
        };
        let row1 = &productions[first as usize].transitions;
        for (run_lo, run_hi, second) in byte_runs(row1, b2_lo, b2_hi) {
            let row2 = &productions[second as usize].transitions;
            for (third_lo, third_hi, third) in byte_runs(row2, 0x80, 0xbf) {
                let row3 = &productions[third as usize].transitions;
                for (lo, hi, target) in byte_runs(row3, 0x80, 0xbf) {
                    if lo == 0x80 && hi == 0xbf {
                        if third_lo == 0x80 && third_hi == 0xbf {
                            push_scalar_range(
                                &mut ranges,
                                scalar_value4(b1, run_lo, third_lo, 0x80),
                                scalar_value4(b1, run_hi, third_hi, 0xbf),
                                target,
                            );
                        } else {
                            for b2 in run_lo..=run_hi {
                                push_scalar_range(
                                    &mut ranges,
                                    scalar_value4(b1, b2, third_lo, 0x80),
                                    scalar_value4(b1, b2, third_hi, 0xbf),
                                    target,
                                );
                            }
                        }
                    } else {
                        for b2 in run_lo..=run_hi {
                            for b3 in third_lo..=third_hi {
                                push_scalar_range(
                                    &mut ranges,
                                    scalar_value4(b1, b2, b3, lo),
                                    scalar_value4(b1, b2, b3, hi),
                                    target,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    ranges
}

fn rule_name(mut index: usize) -> String {
    const LETTERS: &[u8; 26] = b"abcdefghijklmnopqrstuvwxyz";
    let mut suffix = Vec::new();
    loop {
        suffix.push(LETTERS[index % 26]);
        if index < 26 {
            break;
        }
        index = index / 26 - 1;
    }
    suffix.reverse();
    let mut name = String::from("r-");
    for byte in suffix {
        name.push(char::from(byte));
    }
    name
}

pub(crate) fn gbnf(productions: &[Production]) -> Result<String> {
    let mut ids: HashMap<u32, u32> = HashMap::new();
    let mut order: Vec<u32> = vec![0];
    ids.insert(0, 0);
    let mut scalar: Vec<Vec<(u32, u32, u32)>> = Vec::new();
    let mut accepts: Vec<bool> = Vec::new();
    let mut index = 0_usize;
    while index < order.len() {
        let state = order[index];
        let ranges = scalar_ranges(productions, state);
        let mut mapped = Vec::with_capacity(ranges.len());
        for (lo, hi, target) in ranges {
            let id = if let Some(&id) = ids.get(&target) {
                id
            } else {
                let id = u32::try_from(order.len())
                    .map_err(|_| ExecutorError::Overflow("schema grammar scalar state"))?;
                ids.insert(target, id);
                order.push(target);
                id
            };
            mapped.push((lo, hi, id));
        }
        accepts.push(productions[state as usize].accept);
        scalar.push(mapped);
        index += 1;
    }
    let mut rules = String::new();
    let mut uses_done = false;
    for (id, ranges) in scalar.iter().enumerate() {
        rules.push_str(&rule_name(id));
        rules.push_str(" ::= ");
        let mut first = true;
        if accepts[id] {
            if ranges.is_empty() {
                rules.push_str("\"\"");
            } else {
                rules.push_str("done");
                uses_done = true;
            }
            first = false;
        }
        for &(lo, hi, target) in ranges {
            if !first {
                rules.push_str(" | ");
            }
            first = false;
            rules.push_str(&gbnf_scalar_range(lo, hi));
            rules.push(' ');
            rules.push_str(&rule_name(target as usize));
        }
        if first {
            return Err(ExecutorError::InvalidArgument(
                "schema scalar grammar has a dead state",
            ));
        }
        rules.push('\n');
    }
    let mut out = String::new();
    out.push_str("root ::= ");
    out.push_str(&rule_name(0));
    out.push('\n');
    if uses_done {
        out.push_str("done ::= \"\"\n");
    }
    out.push_str(&rules);
    Ok(out)
}

fn gbnf_scalar_range(lo: u32, hi: u32) -> String {
    if lo == hi
        && let Some(character) = char::from_u32(lo)
        && (0x20..=0x7e).contains(&lo)
        && !matches!(character, '"' | '\\')
    {
        return format!("\"{character}\"");
    }
    let mut out = String::from("[");
    push_scalar_escape(&mut out, lo);
    if lo < hi {
        out.push('-');
        push_scalar_escape(&mut out, hi);
    }
    out.push(']');
    out
}

fn push_scalar_escape(out: &mut String, scalar: u32) {
    if (0x20..=0x7e).contains(&scalar)
        && scalar != 0x20
        && let Some(character) = char::from_u32(scalar)
    {
        if matches!(character, '\\' | ']' | '-' | '^') {
            out.push('\\');
        }
        out.push(character);
    } else if scalar <= 0xffff {
        let _ = write!(out, "\\u{scalar:04x}");
    } else {
        let _ = write!(out, "\\U{scalar:08x}");
    }
}
