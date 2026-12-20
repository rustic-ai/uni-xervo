// SPDX-License-Identifier: Apache-2.0
//! Typed values of number and time entities (`docs/values.md`, Amendment 1
//! A1): deterministic code over the output and the input text, no model.
//!
//! For each mention, the parser tokenises a little text around it, widens
//! the mention by the cue words before it (approximation, bounds,
//! currencies, signs) and the suffixes after it (scales, currencies,
//! percents, units, "ago", "of 2024"), scans that slice leftmost-longest
//! for value expressions, and keeps a value only when exactly one
//! expression overlaps the mention and its kind is in the entity's family.

use serde::{Deserialize, Serialize};

use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::core::output::{Bound, DateRange, Fiscal, Grain, OffsetUnit, Output, Span, Value, ValueKind};
use crate::provider::local_onnx::nlp_v8::vendor::core::text::offsets::{OffsetMap, Unit};
use crate::provider::local_onnx::nlp_v8::vendor::core::window::Input;

// ---------------------------------------------------------------- options

/// Which entities get values: `true` (the value types), `false`, or a list
/// of type names.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ValueTypes {
    /// `true`: `NUM`, `TIME` and number- or time-like type names.
    All(bool),
    /// These types, every kind.
    Types(Vec<String>),
    /// Off.
    #[default]
    #[serde(skip)]
    Off,
}

/// The `values` request options.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ValueOptions {
    /// Which entities get values.
    #[serde(default)]
    pub values: ValueTypes,
    /// ISO date relative times resolve against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_date: Option<String>,
}

impl ValueOptions {
    /// Whether the request asks for values.
    pub fn on(&self) -> bool {
        match &self.values {
            ValueTypes::All(b) => *b,
            ValueTypes::Types(t) => !t.is_empty(),
            ValueTypes::Off => false,
        }
    }
}

/// Kinds an entity's value may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// number, money, percent, duration.
    Number,
    /// date, period, duration.
    Time,
    /// Every kind.
    Any,
}

impl Family {
    fn admits(self, k: ValueKind) -> bool {
        match self {
            Family::Any => true,
            Family::Number => matches!(
                k,
                ValueKind::Number | ValueKind::Money | ValueKind::Percent | ValueKind::Duration
            ),
            Family::Time => matches!(k, ValueKind::Date | ValueKind::Period | ValueKind::Duration),
        }
    }
}

const NUMBER_NAMES: [&str; 20] = [
    "num",
    "number",
    "amount",
    "money",
    "price",
    "cost",
    "revenue",
    "income",
    "profit",
    "sales",
    "salary",
    "percent",
    "percentage",
    "rate",
    "share",
    "quantity",
    "count",
    "size",
    "weight",
    "distance",
];
const NUMBER_NAMES_2: [&str; 2] = ["length", "age"];
const TIME_NAMES: [&str; 5] = ["date", "time", "year", "period", "duration"];

/// The family of entity type `t` under `types`, or `None` when it gets no value.
pub fn family(t: &str, types: &ValueTypes) -> Option<Family> {
    match types {
        ValueTypes::Off | ValueTypes::All(false) => None,
        ValueTypes::Types(ts) => ts.iter().any(|x| x == t).then_some(Family::Any),
        ValueTypes::All(true) => {
            if t == "NUM" {
                return Some(Family::Number);
            }
            if t == "TIME" {
                return Some(Family::Time);
            }
            let words: Vec<String> = t
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(str::to_lowercase)
                .collect();
            let has = |list: &[&str]| words.iter().any(|w| list.contains(&w.as_str()));
            if has(&TIME_NAMES) {
                Some(Family::Time)
            } else if has(&NUMBER_NAMES) || has(&NUMBER_NAMES_2) {
                Some(Family::Number)
            } else {
                None
            }
        }
    }
}

// ---------------------------------------------------------------- dates

/// A calendar day.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Ymd {
    /// Year.
    pub y: i32,
    /// Month 1-12.
    pub m: u32,
    /// Day 1-31.
    pub d: u32,
}

fn leap(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn month_len(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => {
            if leap(y) {
                29
            } else {
                28
            }
        }
    }
}

/// Days since 1970-01-01 (proleptic Gregorian).
pub fn days(d: Ymd) -> i64 {
    let y = i64::from(d.y) - i64::from(d.m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(d.m);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + i64::from(d.d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The day `n` days after 1970-01-01.
pub fn from_days(n: i64) -> Ymd {
    let z = n + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    Ymd {
        y: i32::try_from(y).unwrap_or(0),
        m: u32::try_from(m).unwrap_or(1),
        d: u32::try_from(d).unwrap_or(1),
    }
}

/// The month `n` months after `y`-`m`; `None` outside the supported years.
fn add_months(y: i32, m: u32, n: i64) -> Option<(i32, u32)> {
    let t = (i64::from(y) * 12 + i64::from(m) - 1).checked_add(n)?;
    Some((
        supported_year(t.div_euclid(12))?,
        u32::try_from(t.rem_euclid(12)).unwrap_or(0) + 1,
    ))
}

/// Relative times resolve only to years 1..=9999; beyond that they are
/// invalid (and the arithmetic cannot overflow).
const MAX_SHIFT: i64 = 1_000_000_000;

fn supported_year(y: i64) -> Option<i32> {
    i32::try_from(y).ok().filter(|y| (1..=9999).contains(y))
}

fn iso(d: Ymd) -> String {
    format!("{:04}-{:02}-{:02}", d.y, d.m, d.d)
}

/// Parses an ISO date (`2026-12-07`).
pub fn parse_iso(s: &str) -> Option<Ymd> {
    let mut p = s.split('-');
    let y: i32 = p.next()?.parse().ok()?;
    let m: u32 = p.next()?.parse().ok()?;
    let d: u32 = p.next()?.parse().ok()?;
    if p.next().is_some() || !(1..=12).contains(&m) || d == 0 || d > month_len(y, m) {
        return None;
    }
    Some(Ymd { y, m, d })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Range {
    a: Ymd,
    b: Ymd,
    g: Grain,
}

fn year_range(y: i32) -> Range {
    Range {
        a: Ymd { y, m: 1, d: 1 },
        b: Ymd { y, m: 12, d: 31 },
        g: Grain::Year,
    }
}

fn month_range(y: i32, m: u32) -> Range {
    Range {
        a: Ymd { y, m, d: 1 },
        b: Ymd {
            y,
            m,
            d: month_len(y, m),
        },
        g: Grain::Month,
    }
}

fn day_range(d: Ymd) -> Range {
    Range {
        a: d,
        b: d,
        g: Grain::Day,
    }
}

fn quarter_range(y: i32, q: u32) -> Range {
    let m0 = (q - 1) * 3 + 1;
    Range {
        a: Ymd { y, m: m0, d: 1 },
        b: Ymd {
            y,
            m: m0 + 2,
            d: month_len(y, m0 + 2),
        },
        g: Grain::Quarter,
    }
}

fn half_range(y: i32, h: u32) -> Range {
    let m0 = (h - 1) * 6 + 1;
    Range {
        a: Ymd { y, m: m0, d: 1 },
        b: Ymd {
            y,
            m: m0 + 5,
            d: month_len(y, m0 + 5),
        },
        g: Grain::Half,
    }
}

fn decade_range(y: i32) -> Range {
    Range {
        a: Ymd { y, m: 1, d: 1 },
        b: Ymd {
            y: y + 9,
            m: 12,
            d: 31,
        },
        g: Grain::Decade,
    }
}

// ---------------------------------------------------------------- tokens

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tk {
    Num,
    Word,
    Sym,
}

#[derive(Debug, Clone)]
struct Tok {
    k: Tk,
    s: String,
    lo: String,
    start: usize,
    end: usize,
    /// Whitespace right before.
    sp: bool,
}

fn tokenize(text: &str, from: usize, to: usize) -> Vec<Tok> {
    let mut out = Vec::new();
    let b = text.as_bytes();
    let mut i = from;
    let mut sp = true;
    while i < to {
        let c = text[i..].chars().next().unwrap_or(' ');
        let cl = c.len_utf8();
        if c.is_whitespace() {
            sp = true;
            i += cl;
            continue;
        }
        let start = i;
        let k = if c.is_ascii_digit() {
            // digits with internal separators followed by a digit
            while i < to {
                let sep = (b[i] == b'.' || b[i] == b',') && i + 1 < to && b[i + 1].is_ascii_digit();
                if b[i].is_ascii_digit() || sep {
                    i += 1;
                } else {
                    break;
                }
            }
            Tk::Num
        } else if c.is_alphabetic() {
            while i < to {
                let c = text[i..].chars().next().unwrap_or(' ');
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            Tk::Word
        } else {
            i += cl;
            Tk::Sym
        };
        let s = text[start..i].to_string();
        out.push(Tok {
            k,
            lo: s.to_lowercase(),
            s,
            start,
            end: i,
            sp,
        });
        sp = false;
    }
    out
}

// ---------------------------------------------------------------- numbers

/// A number: an exact decimal (digits and a power of ten) or a float.
#[derive(Debug, Clone, PartialEq)]
enum N {
    Dec { neg: bool, digits: String, exp: i32 },
    F(f64),
}

impl N {
    fn int(n: i64) -> N {
        N::Dec {
            neg: n < 0,
            digits: n.unsigned_abs().to_string(),
            exp: 0,
        }
    }
    fn f(&self) -> f64 {
        match self {
            N::Dec { neg, digits, exp } => {
                let v: f64 = format!("{digits}e{exp}").parse().unwrap_or(f64::NAN);
                if *neg { -v } else { v }
            }
            N::F(x) => *x,
        }
    }
    fn scale(self, e: i32) -> N {
        match self {
            N::Dec { neg, digits, exp } => N::Dec {
                neg,
                digits,
                exp: exp + e,
            },
            N::F(x) => N::F(x * 10f64.powi(e)),
        }
    }
    fn neg(self) -> N {
        match self {
            N::Dec { neg, digits, exp } => N::Dec {
                neg: !neg,
                digits,
                exp,
            },
            N::F(x) => N::F(-x),
        }
    }
    fn add(self, o: N) -> N {
        // exact for the word grammar's integers and halves
        match (self, o) {
            (
                N::Dec {
                    neg: false,
                    digits: a,
                    exp: ea,
                },
                N::Dec {
                    neg: false,
                    digits: b,
                    exp: eb,
                },
            ) => {
                let e = ea.min(eb);
                let (Some(x), Some(y)) = (big(&a, ea - e), big(&b, eb - e)) else {
                    return N::F(f64::NAN);
                };
                N::Dec {
                    neg: false,
                    digits: (x + y).to_string(),
                    exp: e,
                }
            }
            (a, b) => N::F(a.f() + b.f()),
        }
    }
}

fn big(d: &str, shift: i32) -> Option<u128> {
    let v: u128 = d.parse().ok()?;
    v.checked_mul(10u128.checked_pow(u32::try_from(shift).ok()?)?)
}

/// Parses a digit token: `(value, ambiguous)`.
fn parse_digits(s: &str) -> Option<(N, bool)> {
    let dots = s.matches('.').count();
    let commas = s.matches(',').count();
    let groups = |sep: char| s.split(sep).collect::<Vec<_>>();
    // a head starting with 0 ("0,500") is not a thousands group
    let thousands = |parts: &[&str]| {
        parts.len() >= 2
            && (1..=3).contains(&parts[0].len())
            && !parts[0].starts_with('0')
            && parts[1..].iter().all(|p| p.len() == 3)
    };
    let dec = |int: &str, frac: &str| {
        let digits = format!("{int}{frac}").trim_start_matches('0').to_string();
        N::Dec {
            neg: false,
            digits: if digits.is_empty() {
                "0".into()
            } else {
                digits
            },
            exp: -i32::try_from(frac.len()).unwrap_or(0),
        }
    };
    match (dots, commas) {
        (0, 0) => Some((dec(s, ""), false)),
        (1, 0) => {
            let (a, b) = s.split_once('.')?;
            Some((
                dec(a, b),
                b.len() == 3 && (1..=3).contains(&a.len()) && !a.starts_with('0'),
            ))
        }
        (0, 1) => {
            let (a, b) = s.split_once(',')?;
            if b.len() == 3 && (1..=3).contains(&a.len()) && !a.starts_with('0') {
                Some((dec(&format!("{a}{b}"), ""), false))
            } else if b.len() == 3 && a.starts_with('0') {
                // "0,500": only a decimal comma reads it
                Some((dec(a, b), false))
            } else {
                Some((dec(a, b), true))
            }
        }
        (0, _) => thousands(&groups(',')).then(|| (dec(&s.replace(',', ""), ""), false)),
        (_, 0) => thousands(&groups('.')).then(|| (dec(&s.replace('.', ""), ""), false)),
        _ => {
            // both: the last separator is the decimal one
            let (ip, fp, sep) = match (s.rfind('.'), s.rfind(',')) {
                (Some(d), Some(c)) if d > c => (&s[..d], &s[d + 1..], ','),
                (Some(_), Some(c)) => (&s[..c], &s[c + 1..], '.'),
                _ => return None,
            };
            if ip.contains(if sep == ',' { '.' } else { ',' }) {
                return None;
            }
            thousands(&ip.split(sep).collect::<Vec<_>>())
                .then(|| (dec(&ip.replace(sep, ""), fp), false))
        }
    }
}

const UNITS: [&str; 20] = [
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
const TENS: [&str; 8] = [
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

fn unit_word(w: &str) -> Option<i64> {
    UNITS
        .iter()
        .position(|u| *u == w)
        .and_then(|p| i64::try_from(p).ok())
}

fn tens_word(w: &str) -> Option<i64> {
    TENS.iter()
        .position(|u| *u == w)
        .and_then(|p| i64::try_from(p).ok())
        .map(|p| (p + 2) * 10)
}

fn scale_word_value(w: &str) -> Option<i32> {
    match w {
        "thousand" => Some(3),
        "million" => Some(6),
        "billion" => Some(9),
        "trillion" => Some(12),
        _ => None,
    }
}

/// Denominator of a fraction word ("third", "quarters"), singular or plural.
fn fraction_word(w: &str) -> Option<i64> {
    let w = w.strip_suffix('s').unwrap_or(w);
    match w {
        "half" | "halve" => Some(2),
        "third" => Some(3),
        "quarter" => Some(4),
        "fifth" => Some(5),
        "sixth" => Some(6),
        "seventh" => Some(7),
        "eighth" => Some(8),
        "ninth" => Some(9),
        "tenth" => Some(10),
        _ => None,
    }
}

/// Month of a capitalised name or abbreviation.
fn month(t: &Tok) -> Option<u32> {
    if t.k != Tk::Word || !t.s.chars().next().is_some_and(char::is_uppercase) {
        return None;
    }
    let names = [
        ("january", "jan"),
        ("february", "feb"),
        ("march", "mar"),
        ("april", "apr"),
        ("may", "may"),
        ("june", "jun"),
        ("july", "jul"),
        ("august", "aug"),
        ("september", "sep"),
        ("october", "oct"),
        ("november", "nov"),
        ("december", "dec"),
    ];
    names
        .iter()
        .position(|(n, a)| t.lo == *n || t.lo == *a || (*a == "sep" && t.lo == "sept"))
        .and_then(|p| u32::try_from(p + 1).ok())
}

const CURRENCY_CODES: [&str; 25] = [
    "USD", "EUR", "GBP", "JPY", "CNY", "RMB", "INR", "CHF", "CAD", "AUD", "NZD", "HKD", "SGD",
    "SEK", "NOK", "DKK", "KRW", "BRL", "MXN", "ZAR", "RUB", "TRY", "ILS", "AED", "SAR",
];

fn code(t: &Tok) -> Option<&'static str> {
    if t.k != Tk::Word {
        return None;
    }
    if t.s == "PLN" {
        return Some("PLN");
    }
    CURRENCY_CODES
        .iter()
        .find(|c| **c == t.s)
        .map(|c| if *c == "RMB" { "CNY" } else { c })
}

fn symbol(s: &str) -> Option<(&'static str, bool)> {
    match s {
        "$" => Some(("USD", false)),
        "€" => Some(("EUR", false)),
        "£" => Some(("GBP", false)),
        "¥" => Some(("JPY", true)),
        "₹" => Some(("INR", false)),
        "₩" => Some(("KRW", false)),
        "₽" => Some(("RUB", false)),
        "₺" => Some(("TRY", false)),
        "₪" => Some(("ILS", false)),
        "₦" => Some(("NGN", false)),
        _ => None,
    }
}

fn dollar_prefix(w: &str) -> Option<&'static str> {
    match w {
        "US" => Some("USD"),
        "C" | "CA" => Some("CAD"),
        "A" | "AU" => Some("AUD"),
        "NZ" => Some("NZD"),
        "HK" => Some("HKD"),
        "S" => Some("SGD"),
        "R" => Some("BRL"),
        _ => None,
    }
}

// Units: (tokens as written, canonical symbol, ambiguous). Symbols match
// case-sensitively; words case-insensitively.
const UNIT_SYMBOLS: [(&str, &str); 30] = [
    ("mm", "mm"),
    ("cm", "cm"),
    ("km", "km"),
    ("in", "in"),
    ("ft", "ft"),
    ("yd", "yd"),
    ("mi", "mi"),
    ("mg", "mg"),
    ("g", "g"),
    ("kg", "kg"),
    ("t", "t"),
    ("lb", "lb"),
    ("lbs", "lb"),
    ("oz", "oz"),
    ("ml", "ml"),
    ("l", "l"),
    ("gal", "gal"),
    ("ha", "ha"),
    ("J", "J"),
    ("Wh", "Wh"),
    ("kWh", "kWh"),
    ("MWh", "MWh"),
    ("GWh", "GWh"),
    ("TWh", "TWh"),
    ("W", "W"),
    ("kW", "kW"),
    ("MW", "MW"),
    ("GW", "GW"),
    ("mph", "mph"),
    ("bbl", "bbl"),
];
const BYTE_UNITS: [&str; 5] = ["KB", "MB", "GB", "TB", "PB"];
const UNIT_WORDS: [(&str, &str); 22] = [
    ("mile", "mi"),
    ("miles", "mi"),
    ("metre", "m"),
    ("metres", "m"),
    ("meter", "m"),
    ("meters", "m"),
    ("kilometre", "km"),
    ("kilometres", "km"),
    ("kilometer", "km"),
    ("kilometers", "km"),
    ("tonne", "t"),
    ("tonnes", "t"),
    ("gallon", "gal"),
    ("gallons", "gal"),
    ("acre", "acre"),
    ("acres", "acre"),
    ("hectare", "ha"),
    ("hectares", "ha"),
    ("barrel", "bbl"),
    ("barrels", "bbl"),
    ("pound", "lb"),
    ("kilogram", "kg"),
];

const DURATION_UNITS: [(&str, &str); 18] = [
    ("second", "second"),
    ("seconds", "second"),
    ("minute", "minute"),
    ("minutes", "minute"),
    ("hour", "hour"),
    ("hours", "hour"),
    ("day", "day"),
    ("days", "day"),
    ("week", "week"),
    ("weeks", "week"),
    ("month", "month"),
    ("months", "month"),
    ("year", "year"),
    ("years", "year"),
    ("decade", "decade"),
    ("decades", "decade"),
    ("century", "century"),
    ("centuries", "century"),
];

fn duration_unit(w: &str) -> Option<&'static str> {
    DURATION_UNITS
        .iter()
        .find(|(a, _)| *a == w)
        .map(|(_, b)| *b)
}

// ---------------------------------------------------------------- expressions

/// A parsed expression before it becomes a [`Value`].
#[derive(Debug, Clone, PartialEq)]
struct X {
    kind: ValueKind,
    v: Option<f64>,
    range: Option<[f64; 2]>,
    unit: Option<String>,
    scale_word: Option<String>,
    date: Option<Range>,
    fiscal: Option<Fiscal>,
    approx: bool,
    bound: Option<Bound>,
    relative: bool,
    ambiguous: bool,
    /// An expression that gives no value (an impossible date, an inverted range).
    invalid: bool,
}

impl X {
    fn new(kind: ValueKind) -> X {
        X {
            kind,
            v: None,
            range: None,
            unit: None,
            scale_word: None,
            date: None,
            fiscal: None,
            approx: false,
            bound: None,
            relative: false,
            ambiguous: false,
            invalid: false,
        }
    }
    fn date(r: Range) -> X {
        X {
            date: Some(r),
            ..X::new(ValueKind::Date)
        }
    }
    fn period(r: Option<Range>) -> X {
        X {
            date: r,
            ..X::new(ValueKind::Period)
        }
    }
    fn invalid() -> X {
        X {
            invalid: true,
            ..X::new(ValueKind::Period)
        }
    }
}

/// A quantity in the making: number, then scale, currency, percent or unit.
#[derive(Debug, Clone)]
struct Qty {
    n: N,
    words: bool,
    scale_word: Option<String>,
    scale: i32,
    currency: Option<&'static str>,
    money: bool,
    percent: bool,
    unit: Option<String>,
    ambiguous: bool,
    duration: Option<&'static str>,
}

impl Qty {
    fn kind(&self) -> ValueKind {
        if self.duration.is_some() {
            ValueKind::Duration
        } else if self.money {
            ValueKind::Money
        } else if self.percent {
            ValueKind::Percent
        } else {
            ValueKind::Number
        }
    }
    fn value(&self) -> f64 {
        self.n.clone().scale(self.scale).f()
    }
    fn has_tail(&self) -> bool {
        self.money || self.percent || self.unit.is_some() || self.duration.is_some()
    }
}

struct P<'a> {
    t: &'a [Tok],
    reference: Option<Ymd>,
}

const BOUND_PHRASES: [(&[&str], Bound); 22] = [
    (&["more", "than"], Bound::Gt),
    (&["over"], Bound::Gt),
    (&["above"], Bound::Gt),
    (&["exceeding"], Bound::Gt),
    (&["in", "excess", "of"], Bound::Gt),
    (&["upwards", "of"], Bound::Gt),
    (&["at", "least"], Bound::Ge),
    (&["no", "less", "than"], Bound::Ge),
    (&["not", "less", "than"], Bound::Ge),
    (&["a", "minimum", "of"], Bound::Ge),
    (&["less", "than"], Bound::Lt),
    (&["under"], Bound::Lt),
    (&["below"], Bound::Lt),
    (&["fewer", "than"], Bound::Lt),
    (&["at", "most"], Bound::Le),
    (&["up", "to"], Bound::Le),
    (&["no", "more", "than"], Bound::Le),
    (&["not", "more", "than"], Bound::Le),
    (&["a", "maximum", "of"], Bound::Le),
    (&["no", "fewer", "than"], Bound::Ge),
    (&["not", "fewer", "than"], Bound::Ge),
    (&["a", "max", "of"], Bound::Le),
];
const APPROX_PHRASES: [&[&str]; 16] = [
    &["about"],
    &["around"],
    &["approximately"],
    &["approx", "."],
    &["approx"],
    &["roughly"],
    &["nearly"],
    &["almost"],
    &["some"],
    &["circa"],
    &["ca", "."],
    &["c", "."],
    &["~"],
    &["an", "estimated"],
    &["estimated"],
    &["close", "to"],
];

impl P<'_> {
    fn lo(&self, i: usize) -> &str {
        self.t.get(i).map_or("", |t| t.lo.as_str())
    }
    fn s(&self, i: usize) -> &str {
        self.t.get(i).map_or("", |t| t.s.as_str())
    }
    fn k(&self, i: usize) -> Option<Tk> {
        self.t.get(i).map(|t| t.k)
    }
    /// Token `i` follows token `i - 1` with no space.
    fn glued(&self, i: usize) -> bool {
        self.t.get(i).is_some_and(|t| !t.sp) && i > 0
    }
    fn phrase(&self, i: usize, p: &[&str]) -> Option<usize> {
        for (k, w) in p.iter().enumerate() {
            if self.lo(i + k) != *w {
                return None;
            }
        }
        Some(i + p.len())
    }
    fn digits(&self, i: usize) -> Option<&str> {
        let t = self.t.get(i)?;
        (t.k == Tk::Num && t.s.bytes().all(|b| b.is_ascii_digit())).then_some(t.s.as_str())
    }
    fn int(&self, i: usize) -> Option<i64> {
        self.digits(i)?.parse().ok()
    }

    // ------------------------------------------------ cues

    fn prefix(&self, i: usize) -> (usize, bool, Option<Bound>) {
        for (p, b) in BOUND_PHRASES {
            if let Some(j) = self.phrase(i, p) {
                return (j, false, Some(b));
            }
        }
        for p in APPROX_PHRASES {
            if let Some(j) = self.phrase(i, p) {
                return (j, true, None);
            }
        }
        (i, false, None)
    }

    fn suffix(&self, j: usize, x: &mut X) -> usize {
        if let Some(k) = self.phrase(j, &["or", "so"]) {
            x.approx = true;
            return k;
        }
        if let Some(k) = self.phrase(j, &["or", "more"]) {
            x.bound = Some(Bound::Ge);
            return k;
        }
        if let Some(k) = self
            .phrase(j, &["or", "less"])
            .or_else(|| self.phrase(j, &["or", "fewer"]))
        {
            x.bound = Some(Bound::Le);
            return k;
        }
        if self.s(j) == "-" && self.lo(j + 1) == "odd" && self.glued(j) {
            x.approx = true;
            return j + 2;
        }
        if self.s(j) == "+" && self.glued(j) && !matches!(self.k(j + 1), Some(Tk::Num)) {
            x.bound = Some(Bound::Ge);
            return j + 1;
        }
        j
    }

    // ------------------------------------------------ number atoms

    /// Number words from `i`: `(end, value, scale word)`.
    fn words(&self, i: usize) -> Option<(usize, N, Option<String>)> {
        let mut j = i;
        let mut total = N::int(0);
        let mut cur: Option<i64> = None;
        let mut last_scale: Option<String> = None;
        let mut any = false;
        let mut frac_half = false;
        loop {
            let w = self.lo(j);
            if self.k(j) != Some(Tk::Word) && w != "-" {
                break;
            }
            if let Some(u) = unit_word(w) {
                if cur.is_some_and(|c| c % 10 != 0 || c % 100 == 0 && c != 0 && c < 100) {
                    break;
                }
                cur = Some(cur.unwrap_or(0) + u);
                last_scale = None;
                any = true;
                j += 1;
            } else if let Some(t) = tens_word(w) {
                if cur.is_some_and(|c| c % 100 != 0) {
                    break;
                }
                cur = Some(cur.unwrap_or(0) + t);
                last_scale = None;
                any = true;
                j += 1;
            } else if w == "-"
                && cur.is_some_and(|c| c % 10 == 0 && c % 100 != 0)
                && unit_word(self.lo(j + 1)).is_some_and(|u| u > 0 && u < 10)
            {
                j += 1;
            } else if w == "hundred" {
                cur = Some(cur.unwrap_or(1) * 100);
                last_scale = None;
                any = true;
                j += 1;
            } else if let Some(e) = scale_word_value(w) {
                let base = N::int(cur.unwrap_or(1));
                total = total.add(base.scale(e));
                cur = None;
                last_scale = Some(self.s(j).to_string());
                any = true;
                j += 1;
            } else if (w == "a" || w == "an") && !any {
                // "a million", "a hundred"; "a dozen", "a third" elsewhere
                let n = self.lo(j + 1);
                if n == "hundred" || scale_word_value(n).is_some() {
                    cur = Some(1);
                    j += 1;
                    if n == "hundred" {
                        cur = Some(100);
                        j += 1;
                        any = true;
                    }
                } else {
                    break;
                }
            } else if w == "and" && any {
                if self.lo(j + 1) == "a" && self.lo(j + 2) == "half" {
                    frac_half = true;
                    j += 3;
                    break;
                }
                if unit_word(self.lo(j + 1)).is_some() || tens_word(self.lo(j + 1)).is_some() {
                    j += 1;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if !any {
            return None;
        }
        let mut v = total.add(N::int(cur.unwrap_or(0)));
        if frac_half {
            v = v.add(N::Dec {
                neg: false,
                digits: "5".into(),
                exp: -1,
            });
        }
        Some((j, v, last_scale))
    }

    /// A fraction or a "half" form: `(end, value, scale word)`.
    fn fraction(&self, i: usize) -> Option<(usize, N, Option<String>)> {
        let w = self.lo(i);
        if w == "half" {
            // "half a million"
            if self.lo(i + 1) == "a"
                && let Some(e) = scale_word_value(self.lo(i + 2))
            {
                return Some((
                    i + 3,
                    N::Dec {
                        neg: false,
                        digits: "5".into(),
                        exp: e - 1,
                    },
                    Some(self.s(i + 2).to_string()),
                ));
            }
            return Some((
                i + 1,
                N::Dec {
                    neg: false,
                    digits: "5".into(),
                    exp: -1,
                },
                None,
            ));
        }
        let (num, j) = if w == "a" || w == "an" {
            (1, i + 1)
        } else {
            let u = unit_word(w).filter(|u| *u > 0)?;
            (u, i + 1)
        };
        let den = fraction_word(self.lo(j))?;
        if den == 2 {
            return None;
        }
        let plural = self.lo(j).ends_with('s');
        if (num == 1) == plural {
            return None;
        }
        #[allow(clippy::cast_precision_loss)]
        let v = num as f64 / den as f64;
        let n = if den == 4 || den == 5 || den == 10 || den == 8 {
            // exact decimals
            #[allow(clippy::cast_possible_truncation)]
            let digits = format!("{}", (v * 1000.0).round() as i64);
            N::Dec {
                neg: false,
                digits,
                exp: -3,
            }
        } else {
            N::F(v)
        };
        Some((j + 1, n, None))
    }

    /// A number: digits (with a sign or accounting parentheses) or words.
    /// `(end, value, from words, ambiguous, scale word from the words)`.
    fn atom(&self, i: usize) -> Option<(usize, N, bool, bool, Option<String>)> {
        let s = self.s(i);
        // sign
        if matches!(s, "-" | "−" | "+") && self.k(i + 1) == Some(Tk::Num) && self.glued(i + 1) {
            let prev_num = i > 0 && self.k(i - 1) == Some(Tk::Num) && self.glued(i);
            if !prev_num {
                let (j, n, w, a, sw) = self.atom(i + 1)?;
                return Some((j, if s == "+" { n } else { n.neg() }, w, a, sw));
            }
        }
        if s == "(" && self.k(i + 1) == Some(Tk::Num) && self.s(i + 2) == ")" {
            let (n, a) = parse_digits(self.s(i + 1))?;
            return Some((i + 3, n.neg(), false, a, None));
        }
        if matches!(self.lo(i), "minus" | "negative") {
            let (j, n, w, a, sw) = self.atom(i + 1)?;
            return Some((j, n.neg(), w, a, sw));
        }
        if self.k(i) == Some(Tk::Num) {
            let (n, a) = parse_digits(s)?;
            return Some((i + 1, n, false, a, None));
        }
        if let Some(f) = self.fraction(i) {
            return Some((f.0, f.1, true, false, f.2));
        }
        if self.lo(i) == "a" && self.lo(i + 1) == "dozen" {
            return Some((i + 2, N::int(12), true, false, None));
        }
        let (j, n, sw) = self.words(i)?;
        Some((j, n, true, false, sw))
    }

    // ------------------------------------------------ quantities

    fn currency_before(&self, i: usize) -> Option<(usize, &'static str, bool)> {
        let s = self.s(i);
        if let Some((c, a)) = symbol(s) {
            return Some((i + 1, c, a));
        }
        if self.s(i + 1) == "$"
            && self.glued(i + 1)
            && let Some(c) = dollar_prefix(s)
        {
            return Some((i + 2, c, false));
        }
        if s == "Rs" {
            let j = if self.s(i + 1) == "." && self.glued(i + 1) {
                i + 2
            } else {
                i + 1
            };
            return Some((j, "INR", false));
        }
        if let Some(c) = self.t.get(i).and_then(code)
            && self.k(i + 1) == Some(Tk::Num)
        {
            return Some((i + 1, c, false));
        }
        None
    }

    /// A quantity from `i` (no range): currency, number, scale, then a tail.
    fn qty(&self, i: usize) -> Option<(usize, Qty)> {
        let mut j = i;
        let mut neg = false;
        if matches!(self.s(j), "-" | "−") && symbol(self.s(j + 1)).is_some() && self.glued(j + 1)
        {
            neg = true;
            j += 1;
        }
        let mut currency = None;
        let mut ambiguous = false;
        if let Some((k, c, a)) = self.currency_before(j) {
            currency = Some(c);
            ambiguous |= a;
            j = k;
        }
        let (k, mut n, words, a, wscale) = self.atom(j)?;
        if neg {
            n = n.neg();
        }
        ambiguous |= a;
        j = k;
        let mut q = Qty {
            n,
            words,
            scale_word: wscale,
            scale: 0,
            currency,
            money: currency.is_some(),
            percent: false,
            unit: None,
            ambiguous,
            duration: None,
        };
        // scale
        if q.scale_word.is_none() {
            let w = self.s(j);
            let glued = self.glued(j);
            let e = match w {
                "k" | "K" if glued || !words => Some(3),
                "M" | "MM" | "mn" => Some(6),
                "m" if q.money => Some(6),
                "B" | "bn" => Some(9),
                "b" if q.money => Some(9),
                "tn" | "trn" => Some(12),
                "T" if q.money => Some(12),
                _ => match self.lo(j) {
                    "thousand" => Some(3),
                    "million" => Some(6),
                    "billion" => Some(9),
                    "trillion" => Some(12),
                    "lakh" => Some(5),
                    "crore" => Some(7),
                    _ => None,
                },
            };
            if let Some(e) = e {
                if (w == "B") && !q.money {
                    q.ambiguous = true;
                }
                q.scale = e;
                q.scale_word = Some(w.to_string());
                j += 1;
            }
        } else if let Some(sw) = &q.scale_word {
            q.scale = 0;
            let _ = sw;
        }
        // tail
        j = self.tail(j, &mut q);
        Some((j, q))
    }

    fn tail(&self, j: usize, q: &mut Qty) -> usize {
        let w = self.s(j);
        let lw = self.lo(j);
        // currency after
        if q.currency.is_none() {
            if let Some((c, a)) = symbol(w) {
                q.currency = Some(c);
                q.money = true;
                q.ambiguous |= a;
                return j + 1;
            }
            if let Some(c) = code(&self.t.get(j).cloned().unwrap_or_else(|| Tok {
                k: Tk::Sym,
                s: String::new(),
                lo: String::new(),
                start: 0,
                end: 0,
                sp: true,
            })) {
                q.currency = Some(c);
                q.money = true;
                return j + 1;
            }
            let money_word = match lw {
                "dollar" | "dollars" => Some(("USD", false)),
                "euro" | "euros" => Some(("EUR", false)),
                "yen" => Some(("JPY", false)),
                "yuan" | "renminbi" => Some(("CNY", false)),
                "rupee" | "rupees" => Some(("INR", false)),
                _ => None,
            };
            if let Some((c, a)) = money_word {
                q.currency = Some(c);
                q.money = true;
                q.ambiguous |= a;
                return j + 1;
            }
            if lw == "pound" || lw == "pounds" {
                q.currency = Some("GBP");
                q.money = true;
                if self.lo(j + 1) == "sterling" {
                    return j + 2;
                }
                q.ambiguous = true;
                return j + 1;
            }
            if lw == "cent" || lw == "cents" {
                q.currency = Some("USD");
                q.money = true;
                q.ambiguous = true;
                q.scale -= 2;
                return j + 1;
            }
            if w == "kr" {
                q.money = true;
                q.ambiguous = true;
                return j + 1;
            }
        }
        if q.money {
            return j;
        }
        // percent
        if w == "%" {
            q.percent = true;
            q.scale -= 2;
            return j + 1;
        }
        if lw == "percent" {
            q.percent = true;
            q.scale -= 2;
            return j + 1;
        }
        if lw == "per" && self.lo(j + 1) == "cent" {
            q.percent = true;
            q.scale -= 2;
            return j + 2;
        }
        if lw == "bps" {
            q.percent = true;
            q.scale -= 4;
            q.scale_word = Some(w.to_string());
            return j + 1;
        }
        if lw == "basis" && self.lo(j + 1) == "points" {
            q.percent = true;
            q.scale -= 4;
            q.scale_word = Some(format!("{} {}", w, self.s(j + 1)));
            return j + 2;
        }
        if lw == "percentage" && self.lo(j + 1) == "points" {
            q.percent = true;
            q.scale -= 2;
            q.unit = Some("pp".into());
            return j + 2;
        }
        if lw == "pp" {
            q.percent = true;
            q.scale -= 2;
            q.unit = Some("pp".into());
            return j + 1;
        }
        // multiples
        if lw == "times" && q.words || lw == "times" && q.scale == 0 {
            q.unit = Some("x".into());
            return j + 1;
        }
        // durations
        if let Some(u) = duration_unit(lw) {
            q.duration = Some(u);
            return j + 1;
        }
        // units
        if w == "m" {
            q.unit = Some("m".into());
            if self.glued(j) {
                q.ambiguous = true;
            }
            if self.s(j + 1) == "2" && self.glued(j + 1) {
                q.unit = Some("m2".into());
                return j + 2;
            }
            return j + 1;
        }
        if w == "km" && self.s(j + 1) == "2" && self.glued(j + 1) {
            q.unit = Some("km2".into());
            return j + 2;
        }
        if w == "km" && self.s(j + 1) == "/" && self.s(j + 2) == "h" {
            q.unit = Some("km/h".into());
            return j + 3;
        }
        if w == "in" && matches!(self.k(j + 1), Some(Tk::Num)) {
            return j;
        }
        if let Some((_, u)) = UNIT_SYMBOLS.iter().find(|(a, _)| *a == w) {
            q.unit = Some((*u).to_string());
            return j + 1;
        }
        if BYTE_UNITS.contains(&w) {
            q.unit = Some(w.to_string());
            return j + 1;
        }
        if lw == "ton" || lw == "tons" {
            q.unit = Some("t".into());
            q.ambiguous = true;
            return j + 1;
        }
        if lw == "metric" && matches!(self.lo(j + 1), "ton" | "tons") {
            q.unit = Some("t".into());
            return j + 2;
        }
        if let Some((_, u)) = UNIT_WORDS.iter().find(|(a, _)| *a == lw) {
            q.unit = Some((*u).to_string());
            return j + 1;
        }
        if (lw == "square" && matches!(self.lo(j + 1), "feet" | "foot"))
            || (lw == "sq" && self.lo(j + 1) == "ft")
        {
            q.unit = Some("ft2".into());
            return j + 2;
        }
        if w == "°" && matches!(self.s(j + 1), "C" | "F") {
            q.unit = Some(if self.s(j + 1) == "C" { "degC" } else { "degF" }.into());
            return j + 2;
        }
        if lw == "degrees" && matches!(self.lo(j + 1), "celsius" | "fahrenheit") {
            q.unit = Some(
                if self.lo(j + 1) == "celsius" {
                    "degC"
                } else {
                    "degF"
                }
                .into(),
            );
            return j + 2;
        }
        j
    }

    fn qty_x(&self, q: &Qty) -> X {
        let mut x = X::new(q.kind());
        x.v = Some(q.value());
        x.unit = if let Some(d) = q.duration {
            Some(d.into())
        } else if q.money {
            q.currency.map(str::to_string)
        } else {
            q.unit.clone()
        };
        x.scale_word.clone_from(&q.scale_word);
        x.ambiguous = q.ambiguous;
        x
    }

    /// A quantity or a range of quantities, with cues.
    fn quantity(&self, i: usize) -> Vec<(usize, X)> {
        let mut out = Vec::new();
        let (j0, approx, bound) = self.prefix(i);
        let starts: Vec<usize> = if j0 > i { vec![i, j0] } else { vec![i] };
        for (si, &j) in starts.iter().enumerate() {
            let with_cues = si == 1;
            if !with_cues && j0 > i {
                // the cue words must be used when present
                continue;
            }
            // "between A and B", "from A to B"
            let opener = self.lo(j);
            if (opener == "between" || opener == "from")
                && let Some((k, q1)) = self.qty(j + 1)
            {
                let conn = if opener == "between" { "and" } else { "to" };
                if self.lo(k) == conn
                    && let Some((e, q2)) = self.qty(k + 1)
                    && let Some(mut x) = self.range(&q1, &q2)
                {
                    x.approx |= approx;
                    let e = self.suffix(e, &mut x);
                    out.push((e, x));
                }
            }
            if self.lo(j) == "twice" {
                let mut x = X::new(ValueKind::Number);
                x.v = Some(2.0);
                x.unit = Some("x".into());
                x.approx |= approx;
                x.bound = bound;
                out.push((j + 1, x));
            }
            if let Some((k, q1)) = self.qty(j) {
                // "for", "over", "during", "within" before a duration stay outside it
                if with_cues && q1.duration.is_some() && self.lo(i) == "over" {
                    continue;
                }
                let mut x = self.qty_x(&q1);
                x.approx |= approx;
                x.bound = bound;
                let e = self.suffix(k, &mut x);
                out.push((e, x));
                // A-B, A to B
                let conn = self.s(k);
                let is_conn = matches!(conn, "-" | "–" | "—") || self.lo(k) == "to";
                if is_conn
                    && !q1.words
                    && let Some((e, q2)) = self.qty(k + 1)
                    && !q2.words
                    && let Some(mut x) = self.range(&q1, &q2)
                {
                    x.approx |= approx;
                    let e = self.suffix(e, &mut x);
                    out.push((e, x));
                }
            }
        }
        out
    }

    fn range(&self, q1: &Qty, q2: &Qty) -> Option<X> {
        let mut a = q1.clone();
        // a currency before the first end applies to both ("$1-2 billion")
        let mut b = q2.clone();
        if a.money && !b.has_tail() {
            b.money = true;
            b.currency = a.currency;
            b.ambiguous |= a.ambiguous;
        }
        let q2 = &b;
        if a.scale_word.is_none() && q2.scale_word.is_some() {
            a.scale = q2.scale - (q2.scale_extra());
            a.scale += a.tail_scale();
            a.scale_word.clone_from(&q2.scale_word);
        }
        if !a.has_tail() {
            if q2.money && a.currency.is_none() {
                a.money = true;
                a.currency = q2.currency;
            }
            if q2.percent {
                a.percent = true;
                a.scale -= 2;
                a.unit.clone_from(&q2.unit);
            }
            if q2.unit.is_some() && !q2.percent {
                a.unit.clone_from(&q2.unit);
            }
            a.duration = q2.duration;
        }
        if a.kind() != q2.kind()
            || (a.money && q2.money && a.currency != q2.currency)
            || a.unit != q2.unit
        {
            return None;
        }
        let (lo, hi) = (a.value(), q2.value());
        let mut x = self.qty_x(q2);
        x.v = None;
        if lo > hi {
            return Some(X::invalid());
        }
        x.range = Some([lo, hi]);
        x.ambiguous = a.ambiguous || q2.ambiguous;
        Some(x)
    }
}

impl Qty {
    /// The part of `scale` that came from a tail (percent -2, cents -2, bps -4).
    fn scale_extra(&self) -> i32 {
        self.tail_scale()
    }
    fn tail_scale(&self) -> i32 {
        if self.percent {
            if self
                .scale_word
                .as_deref()
                .is_some_and(|s| s == "bps" || s.starts_with("basis"))
            {
                -4
            } else {
                -2
            }
        } else if self.money && self.currency == Some("USD") && self.ambiguous && self.scale < 0 {
            -2
        } else {
            0
        }
    }
}

// ---------------------------------------------------------------- dates

/// A date endpoint that may lack its year or month (for ranges).
#[derive(Debug, Clone, Copy)]
enum Part {
    Full(Range),
    /// A month without a year.
    Month(u32),
    /// A day and a month without a year.
    DayMonth(u32, u32),
    /// A day alone.
    Day(u32),
    /// A quarter without a year.
    Quarter(u32),
    /// A half without a year.
    Half(u32),
}

fn complete(p: Part, with: Range) -> Option<Range> {
    let y = with.a.y;
    match p {
        Part::Full(r) => Some(r),
        Part::Month(m) => Some(month_range(y, m)),
        Part::DayMonth(d, m) => (d <= month_len(y, m)).then(|| day_range(Ymd { y, m, d })),
        Part::Day(d) => {
            let m = with.a.m;
            (with.g == Grain::Day && d <= month_len(y, m)).then(|| day_range(Ymd { y, m, d }))
        }
        Part::Quarter(q) => Some(quarter_range(y, q)),
        Part::Half(h) => Some(half_range(y, h)),
    }
}

fn ordinal(w: &str) -> Option<u32> {
    match w {
        "first" => Some(1),
        "second" => Some(2),
        "third" => Some(3),
        "fourth" => Some(4),
        _ => None,
    }
}

const WEEKDAYS: [&str; 7] = [
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
];
const SEASONS: [&str; 5] = ["spring", "summer", "autumn", "fall", "winter"];

impl P<'_> {
    fn year4(&self, i: usize) -> Option<i32> {
        let d = self.digits(i)?;
        if d.len() != 4 {
            return None;
        }
        let y: i32 = d.parse().ok()?;
        (1000..=2999).contains(&y).then_some(y)
    }

    fn two_digit_year(n: i64) -> i32 {
        let n = i32::try_from(n).unwrap_or(0);
        if n < 50 { 2000 + n } else { 1900 + n }
    }

    /// `'98`, `'24`: `(end, year)`.
    fn apos_year(&self, i: usize) -> Option<(usize, i32)> {
        if matches!(self.s(i), "'" | "’") && self.glued(i + 1) {
            let d = self.digits(i + 1)?;
            if d.len() == 2 {
                return Some((i + 2, Self::two_digit_year(d.parse().ok()?)));
            }
        }
        None
    }

    /// A year: four digits, or `'NN` (ambiguous).
    fn year(&self, i: usize) -> Option<(usize, i32, bool)> {
        if let Some(y) = self.year4(i) {
            return Some((i + 1, y, false));
        }
        self.apos_year(i).map(|(j, y)| (j, y, true))
    }

    fn day_num(&self, i: usize) -> Option<(usize, u32)> {
        let d = self.digits(i)?;
        if d.len() > 2 {
            return None;
        }
        let n: u32 = d.parse().ok()?;
        if !(1..=31).contains(&n) {
            return None;
        }
        if matches!(self.lo(i + 1), "st" | "nd" | "rd" | "th") && self.glued(i + 1) {
            return Some((i + 2, n));
        }
        Some((i + 1, n))
    }

    fn month_tok(&self, i: usize) -> Option<(usize, u32)> {
        let m = month(self.t.get(i)?)?;
        if self.s(i + 1) == "." && self.glued(i + 1) && self.t[i].s.len() <= 4 {
            return Some((i + 2, m));
        }
        Some((i + 1, m))
    }

    /// Skips one optional token.
    fn opt(&self, i: usize, w: &str) -> usize {
        if self.lo(i) == w { i + 1 } else { i }
    }

    /// Absolute or partial date expressions at `i`: `(end, part, ambiguous)`.
    fn date_parts(&self, i: usize) -> Vec<(usize, Part, bool, bool)> {
        // (end, part, ambiguous, approx)
        let mut out = Vec::new();
        let i0 = i;
        let i = self.opt(i, "the");
        // early/mid/late
        for w in ["early", "mid", "late"] {
            if self.lo(i) == w {
                let j = if self.s(i + 1) == "-" { i + 2 } else { i + 1 };
                for (k, p, a, _) in self.date_parts(j) {
                    if let Part::Full(r) = p
                        && matches!(r.g, Grain::Year | Grain::Decade)
                    {
                        out.push((k, Part::Full(r), a, true));
                    }
                }
            }
        }
        // decades: 1990s, '90s
        if let Some(y) = self.year4(i)
            && y % 10 == 0
            && self.lo(i + 1) == "s"
            && self.glued(i + 1)
        {
            out.push((i + 2, Part::Full(decade_range(y)), false, false));
        }
        if let Some((j, y)) = self.apos_year(i)
            && y % 10 == 0
            && self.lo(j) == "s"
            && self.glued(j)
        {
            out.push((j + 1, Part::Full(decade_range(y)), false, false));
        }
        if i == i0 {
            // years
            if let Some((j, y, a)) = self.year(i) {
                out.push((j, Part::Full(year_range(y)), a, false));
            }
        }
        // ISO: 2021-03-03, 2021-03
        if let Some(y) = self.year4(i)
            && self.s(i + 1) == "-"
            && self.glued(i + 1)
            && self.glued(i + 2)
            && let Some(mm) = self.digits(i + 2).filter(|d| d.len() == 2)
        {
            let m: u32 = mm.parse().unwrap_or(0);
            if (1..=12).contains(&m) {
                if self.s(i + 3) == "-" && self.glued(i + 3) && self.glued(i + 4) {
                    if let Some(dd) = self.digits(i + 4).filter(|d| d.len() == 2) {
                        let d: u32 = dd.parse().unwrap_or(0);
                        if d >= 1 && d <= month_len(y, m) {
                            out.push((i + 5, Part::Full(day_range(Ymd { y, m, d })), false, false));
                        } else {
                            out.push((i + 5, Part::Full(invalid_range()), false, false));
                        }
                    }
                } else {
                    out.push((i + 3, Part::Full(month_range(y, m)), false, false));
                }
            }
        }
        // numeric: 3/4/2019, 3/4/19
        if let (Some(a), Some(b)) = (self.int(i), self.int(i + 2))
            && self.s(i + 1) == "/"
            && self.s(i + 3) == "/"
            && self.digits(i).is_some_and(|d| d.len() <= 2)
            && self.digits(i + 2).is_some_and(|d| d.len() <= 2)
        {
            let (y, ya) = if let Some(y) = self.year4(i + 4) {
                (Some(y), false)
            } else if let Some(d) = self.digits(i + 4).filter(|d| d.len() == 2) {
                (Some(Self::two_digit_year(d.parse().unwrap_or(0))), true)
            } else {
                (None, false)
            };
            if let Some(y) = y {
                let (a, b) = (u32::try_from(a).unwrap_or(0), u32::try_from(b).unwrap_or(0));
                let (m, d, amb) = if a <= 12 && b <= 12 {
                    (a, b, a != b)
                } else if a <= 12 {
                    (a, b, false)
                } else {
                    (b, a, false)
                };
                if (1..=12).contains(&m) && d >= 1 && d <= month_len(y, m) {
                    out.push((
                        i + 5,
                        Part::Full(day_range(Ymd { y, m, d })),
                        amb || ya,
                        false,
                    ));
                }
            }
        }
        // dotted: 03.04.2019 (one token)
        if let Some(t) = self.t.get(i)
            && t.k == Tk::Num
            && t.s.matches('.').count() == 2
            && !t.s.contains(',')
        {
            let p: Vec<&str> = t.s.split('.').collect();
            if p[0].len() <= 2 && p[1].len() <= 2 && p[2].len() == 4 {
                let (d, m, y) = (
                    p[0].parse().unwrap_or(0),
                    p[1].parse().unwrap_or(0),
                    p[2].parse().unwrap_or(0),
                );
                if (1..=12).contains(&m) && d >= 1 && d <= month_len(y, m) {
                    out.push((i + 1, Part::Full(day_range(Ymd { y, m, d })), false, false));
                }
            }
        }
        // Month [Day] [,] Year | Month [of|,] Year | Month Day | Month
        if let Some((j, m)) = self.month_tok(i) {
            let mut pushed = false;
            if let Some((k, d)) = self.day_num(j)
                && (self.year4(k).is_none() || !self.glued(k))
            {
                let k2 = self.opt(k, ",");
                if let Some((e, y, a)) = self.year(k2) {
                    let ok = d <= month_len(y, m);
                    out.push((
                        e,
                        if ok {
                            Part::Full(day_range(Ymd { y, m, d }))
                        } else {
                            Part::Full(invalid_range())
                        },
                        a,
                        false,
                    ));
                    pushed = true;
                } else {
                    out.push((k, Part::DayMonth(d, m), false, false));
                }
            }
            let k = self.opt(self.opt(j, "of"), ",");
            if let Some((e, y, a)) = self.year(k) {
                out.push((e, Part::Full(month_range(y, m)), a, false));
                pushed = true;
            }
            let _ = pushed;
            out.push((j, Part::Month(m), false, false));
        }
        // Day Month [,] Year | Day Month; the Day of Month Year
        if let Some((j, d)) = self.day_num(i) {
            let j2 = self.opt(j, "of");
            if let Some((k, m)) = self.month_tok(j2) {
                let k2 = self.opt(k, ",");
                if let Some((e, y, a)) = self.year(k2) {
                    let ok = d <= month_len(y, m);
                    out.push((
                        e,
                        if ok {
                            Part::Full(day_range(Ymd { y, m, d }))
                        } else {
                            Part::Full(invalid_range())
                        },
                        a,
                        false,
                    ));
                } else {
                    out.push((k, Part::DayMonth(d, m), false, false));
                }
            }
            out.push((j, Part::Day(d), false, false));
        }
        // quarters and halves
        for (q, j, half) in self.quarter_heads(i) {
            let k = self.opt(self.opt(j, "of"), ",");
            if let Some((e, y, a)) = self.year(k) {
                let r = if half {
                    half_range(y, q)
                } else {
                    quarter_range(y, q)
                };
                out.push((e, Part::Full(r), a, false));
            }
            out.push((
                j,
                if half {
                    Part::Half(q)
                } else {
                    Part::Quarter(q)
                },
                false,
                false,
            ));
        }
        // 3Q24, 1H24
        if let Some(q) = self.int(i) {
            let w = self.s(i + 1);
            if (w == "Q" || w == "H")
                && self.glued(i + 1)
                && self.glued(i + 2)
                && let Some(d) = self.digits(i + 2).filter(|d| d.len() == 2 || d.len() == 4)
            {
                let y = if d.len() == 4 {
                    d.parse().unwrap_or(0)
                } else {
                    Self::two_digit_year(d.parse().unwrap_or(0))
                };
                let q = u32::try_from(q).unwrap_or(0);
                let half = w == "H";
                if (half && (1..=2).contains(&q)) || (!half && (1..=4).contains(&q)) {
                    let r = if half {
                        half_range(y, q)
                    } else {
                        quarter_range(y, q)
                    };
                    out.push((i + 3, Part::Full(r), d.len() == 2, false));
                }
            }
        }
        out
    }

    /// "Q3", "H1", "third quarter", "first half": `(n, end, half)`.
    fn quarter_heads(&self, i: usize) -> Vec<(u32, usize, bool)> {
        let mut out = Vec::new();
        let w = self.s(i);
        if (w == "Q" || w == "H")
            && self.glued(i + 1)
            && let Some(n) = self.int(i + 1)
        {
            let n = u32::try_from(n).unwrap_or(0);
            let half = w == "H";
            if (half && (1..=2).contains(&n)) || (!half && (1..=4).contains(&n)) {
                out.push((n, i + 2, half));
            }
        }
        if let Some(n) = ordinal(self.lo(i)) {
            if self.lo(i + 1) == "quarter" {
                out.push((n, i + 2, false));
            }
            if self.lo(i + 1) == "half" && n <= 2 {
                out.push((n, i + 2, true));
            }
        }
        out
    }

    fn fiscal(&self, i: usize) -> Vec<(usize, X)> {
        let mut out = Vec::new();
        let mut push = |e: usize, year: i32, a: bool, half: Option<u8>, quarter: Option<u8>| {
            let mut x = X::period(None);
            x.fiscal = Some(Fiscal {
                year,
                half,
                quarter,
            });
            x.ambiguous = a;
            out.push((e, x));
        };
        // Q3 FY2025, H2 FY2026
        let heads = self.quarter_heads(i);
        let mut starts: Vec<(usize, Option<u8>, Option<u8>)> = vec![(i, None, None)];
        for (n, j, half) in heads {
            let n8 = u8::try_from(n).ok();
            starts.push((
                j,
                if half { n8 } else { None },
                if half { None } else { n8 },
            ));
        }
        for (j, h, q) in starts {
            if self.s(j) == "FY" {
                let k = j + 1;
                if (self.glued(k) || self.k(k) == Some(Tk::Num))
                    && let Some(d) = self.digits(k)
                {
                    if d.len() == 4 {
                        let y: i32 = d.parse().unwrap_or(0);
                        if self.s(k + 1) == "/" && self.digits(k + 2).is_some_and(|d| d.len() == 2)
                        {
                            push(k + 3, y + 1, false, h, q);
                        } else {
                            push(k + 1, y, false, h, q);
                        }
                    } else if d.len() == 2 {
                        push(
                            k + 1,
                            Self::two_digit_year(d.parse().unwrap_or(0)),
                            true,
                            h,
                            q,
                        );
                    }
                }
            }
            if self.lo(j) == "fiscal" {
                let k = self.opt(j + 1, "year");
                if let Some(y) = self.year4(k) {
                    push(k + 1, y, false, h, q);
                }
            }
        }
        out
    }

    fn rel_unit(w: &str) -> Option<&'static str> {
        match w {
            "day" | "days" => Some("day"),
            "week" | "weeks" => Some("week"),
            "month" | "months" => Some("month"),
            "quarter" | "quarters" => Some("quarter"),
            "year" | "years" => Some("year"),
            _ => None,
        }
    }

    /// The range `n` units from the reference (negative: back); the
    /// invalid range when it falls outside years 1..=9999.
    fn shift(&self, unit: &str, n: i64) -> Option<Range> {
        let r = self.reference?;
        let n = n.clamp(-MAX_SHIFT, MAX_SHIFT);
        let day = |k: i64| {
            let d = from_days(days(r) + k);
            supported_year(i64::from(d.y)).map(|_| day_range(d))
        };
        let got = match unit {
            "day" => day(n),
            "week" => day(7 * n),
            "month" => add_months(r.y, r.m, n).map(|(y, m)| month_range(y, m)),
            "quarter" => {
                let t = i64::from(r.y) * 4 + i64::from((r.m - 1) / 3) + n;
                supported_year(t.div_euclid(4))
                    .map(|y| quarter_range(y, u32::try_from(t.rem_euclid(4)).unwrap_or(0) + 1))
            }
            _ => supported_year(i64::from(r.y) + n).map(year_range),
        };
        Some(got.unwrap_or_else(invalid_range))
    }

    fn week(&self, n: i64) -> Option<Range> {
        let r = self.reference?;
        let d = days(r);
        // 1970-01-01 was a Thursday; Monday-based weekday 0..6
        let wd = (d + 3).rem_euclid(7);
        let monday = d - wd + 7 * n;
        let (a, b) = (from_days(monday), from_days(monday + 6));
        if supported_year(i64::from(a.y)).is_none() || supported_year(i64::from(b.y)).is_none() {
            return Some(invalid_range());
        }
        Some(Range {
            a,
            b,
            g: Grain::Day,
        })
    }

    fn relative(&self, i: usize) -> Vec<(usize, X)> {
        let mut out = Vec::new();
        let rel = |r: Option<Range>| match r {
            Some(r) if r == invalid_range() => X::invalid(),
            Some(r) => X {
                relative: true,
                ..X::date(r)
            },
            None => X::period(None),
        };
        let w = self.lo(i);
        let fixed = match w {
            "today" | "now" => Some(0),
            "yesterday" => Some(-1),
            "tomorrow" => Some(1),
            _ => None,
        };
        if let Some(n) = fixed {
            out.push((i + 1, rel(self.shift("day", n))));
        }
        if matches!(w, "this" | "last" | "next") {
            let n = match w {
                "last" => -1,
                "next" => 1,
                _ => 0,
            };
            if let Some(u) =
                Self::rel_unit(self.lo(i + 1)).filter(|_| !self.lo(i + 1).ends_with('s'))
            {
                let r = if u == "week" {
                    self.week(n)
                } else {
                    self.shift(u, n)
                };
                out.push((i + 2, rel(r)));
            }
        }
        // N units ago; in N units
        let count = |j: usize| -> Option<(usize, i64)> {
            if let Some(n) = self.int(j) {
                return Some((j + 1, n));
            }
            if matches!(self.lo(j), "a" | "an") {
                return Some((j + 1, 1));
            }
            let (e, n, _) = self.words(j)?;
            // saturating; `shift` bounds it
            #[allow(clippy::cast_possible_truncation)]
            let v = n.f() as i64;
            Some((e, v))
        };
        if w == "in"
            && let Some((j, n)) = count(i + 1)
            && let Some(u) = Self::rel_unit(self.lo(j))
        {
            let r = if u == "week" {
                self.shift("day", n.clamp(-MAX_SHIFT, MAX_SHIFT) * 7)
            } else {
                self.shift(u, n)
            };
            out.push((j + 1, rel(r)));
        }
        if let Some((j, n)) = count(i)
            && let Some(u) = Self::rel_unit(self.lo(j))
            && self.lo(j + 1) == "ago"
        {
            let r = if u == "week" {
                self.shift("day", n.clamp(-MAX_SHIFT, MAX_SHIFT) * -7)
            } else {
                self.shift(u, n.saturating_neg())
            };
            out.push((j + 2, rel(r)));
        }
        out
    }

    /// Times with no date: weekdays, seasons, parts of a day, other-relative
    /// phrases, bare unit words.
    fn vague(&self, i: usize) -> Vec<(usize, X)> {
        let mut out = Vec::new();
        let w = self.lo(i);
        if WEEKDAYS.contains(&w) && self.t[i].s.chars().next().is_some_and(char::is_uppercase) {
            out.push((i + 1, X::period(None)));
        }
        if SEASONS.contains(&w) {
            let e = if self.year4(i + 1).is_some() {
                i + 2
            } else {
                i + 1
            };
            out.push((e, X::period(None)));
        }
        if w == "tonight" {
            out.push((i + 1, X::period(None)));
        }
        if matches!(w, "this" | "that")
            && matches!(
                self.lo(i + 1),
                "morning" | "afternoon" | "evening" | "night"
            )
        {
            out.push((i + 2, X::period(None)));
        }
        if matches!(w, "a" | "an" | "one")
            && Self::rel_unit(self.lo(i + 1)).is_some()
            && matches!(self.lo(i + 2), "earlier" | "later" | "before" | "after")
        {
            out.push((i + 3, X::period(None)));
        }
        if matches!(w, "the" | "that") {
            if matches!(
                self.lo(i + 1),
                "following" | "previous" | "next" | "same" | "prior" | "preceding"
            ) && Self::rel_unit(self.lo(i + 2)).is_some()
            {
                out.push((i + 3, X::period(None)));
            }
            if Self::rel_unit(self.lo(i + 1)).is_some() && !self.lo(i + 1).ends_with('s') {
                out.push((i + 2, X::period(None)));
            }
        }
        if Self::rel_unit(w).is_some() && !w.ends_with('s') {
            out.push((i + 1, X::period(None)));
        }
        out
    }

    /// A date part as a value: partial parts resolve against the reference.
    fn part_x(&self, p: Part, amb: bool, approx: bool) -> X {
        let mut x = match p {
            Part::Full(r) if r == invalid_range() => X::invalid(),
            Part::Full(r) => X::date(r),
            Part::Month(m) => match self.reference {
                Some(r) => X {
                    relative: true,
                    ..X::date(month_range(r.y, m))
                },
                None => X::period(None),
            },
            Part::DayMonth(d, m) => match self.reference {
                Some(r) if d <= month_len(r.y, m) => X {
                    relative: true,
                    ..X::date(day_range(Ymd { y: r.y, m, d }))
                },
                Some(_) => X::invalid(),
                None => X::period(None),
            },
            Part::Quarter(_) | Part::Half(_) => X::period(None),
            Part::Day(_) => X::invalid(),
        };
        x.ambiguous |= amb;
        x.approx |= approx;
        x
    }

    fn dates(&self, i: usize) -> Vec<(usize, X)> {
        let mut out = Vec::new();
        for (e, p, a, ap) in self.date_parts(i) {
            if matches!(p, Part::Day(_)) {
                continue;
            }
            out.push((e, self.part_x(p, a, ap)));
        }
        out.extend(self.fiscal(i));
        out.extend(self.relative(i));
        out.extend(self.vague(i));
        out.extend(self.date_ranges(i));
        out
    }

    fn date_ranges(&self, i: usize) -> Vec<(usize, X)> {
        let mut out = Vec::new();
        let opener = self.lo(i);
        let (j, conns): (usize, &[&str]) = match opener {
            "from" => (i + 1, &["to", "until", "through", "-", "–", "—"]),
            "between" => (i + 1, &["and"]),
            _ => (i, &["to", "until", "through", "-", "–", "—"]),
        };
        for (k, p1, a1, _) in self.date_parts(j) {
            let c = self.lo(k);
            if !conns.contains(&c) {
                // 2019/20
                if c == "/"
                    && opener != "between"
                    && let Part::Full(r1) = p1
                    && r1.g == Grain::Year
                    && let Some(d) = self.digits(k + 1).filter(|d| d.len() == 2)
                {
                    let y2 = r1.a.y / 100 * 100 + d.parse::<i32>().unwrap_or(0);
                    if y2 == r1.a.y + 1 {
                        let mut x = X::period(Some(Range {
                            a: r1.a,
                            b: year_range(y2).b,
                            g: Grain::Year,
                        }));
                        x.ambiguous = true;
                        out.push((k + 2, x));
                    }
                }
                continue;
            }
            let mut seconds = self.date_parts(k + 1);
            // 2019–21: a two-digit end year
            if let Part::Full(r1) = p1
                && r1.g == Grain::Year
                && let Some(d) = self.digits(k + 1).filter(|d| d.len() == 2)
            {
                let y2 = r1.a.y / 100 * 100 + d.parse::<i32>().unwrap_or(0);
                if y2 > r1.a.y {
                    seconds.push((k + 2, Part::Full(year_range(y2)), false, false));
                }
            }
            for (e, p2, a2, _) in seconds {
                let Part::Full(r2) = p2 else { continue };
                if r2 == invalid_range() {
                    continue;
                }
                let Some(r1) = complete(p1, r2) else { continue };
                if r1 == invalid_range() {
                    continue;
                }
                if matches!(p1, Part::Full(_))
                    && r1.g != r2.g
                    && !(r1.g == Grain::Year && r2.g == Grain::Year)
                {
                    // different grains are not a range of one kind
                    if !matches!((r1.g, r2.g), (Grain::Decade, Grain::Decade)) {
                        continue;
                    }
                }
                if r2.b < r1.a {
                    out.push((e, X::invalid()));
                    continue;
                }
                let mut x = X::period(Some(Range {
                    a: r1.a,
                    b: r2.b,
                    g: r1.g,
                }));
                x.ambiguous = a1 || a2;
                out.push((e, x));
            }
        }
        out
    }

    fn durations(&self, i: usize) -> Vec<(usize, X)> {
        let mut out = Vec::new();
        // "a day and a half", "a decade", "one year"
        if matches!(self.lo(i), "a" | "an")
            && let Some(u) = duration_unit(self.lo(i + 1))
        {
            if self.phrase(i + 2, &["and", "a", "half"]).is_some() {
                let mut x = X::new(ValueKind::Duration);
                x.v = Some(1.5);
                x.unit = Some(u.into());
                out.push((i + 5, x));
            } else if !self.lo(i + 1).ends_with('s') || u == "century" {
                let mut x = X::new(ValueKind::Duration);
                x.v = Some(1.0);
                x.unit = Some(u.into());
                out.push((i + 2, x));
            }
        }
        out
    }

    /// Every candidate expression starting at `i`.
    fn candidates(&self, i: usize) -> Vec<(usize, X)> {
        let mut out = self.quantity(i);
        out.extend(self.dates(i));
        let (j, approx, bound) = self.prefix(i);
        for (e, mut x) in self.durations(j) {
            x.approx |= approx;
            x.bound = x.bound.or(bound);
            let e = self.suffix(e, &mut x);
            out.push((e, x));
        }
        if j > i {
            for (e, mut x) in self.dates(j) {
                if x.kind == ValueKind::Date || x.kind == ValueKind::Period {
                    x.approx |= approx;
                    out.push((e, x));
                }
            }
        }
        out.retain(|(e, _)| *e > i);
        out
    }
}

fn invalid_range() -> Range {
    Range {
        a: Ymd { y: 0, m: 1, d: 1 },
        b: Ymd { y: 0, m: 1, d: 1 },
        g: Grain::Day,
    }
}

// ---------------------------------------------------------------- slices

const LEFT_WORDS: [&str; 40] = [
    "about",
    "around",
    "approximately",
    "approx",
    "roughly",
    "nearly",
    "almost",
    "some",
    "circa",
    "ca",
    "c",
    "an",
    "estimated",
    "close",
    "to",
    "more",
    "than",
    "over",
    "above",
    "exceeding",
    "in",
    "excess",
    "of",
    "upwards",
    "at",
    "least",
    "no",
    "not",
    "less",
    "a",
    "minimum",
    "maximum",
    "max",
    "under",
    "below",
    "fewer",
    "up",
    "most",
    "minus",
    "negative",
];

fn left_cue(t: &Tok) -> bool {
    match t.k {
        Tk::Word => {
            LEFT_WORDS.contains(&t.lo.as_str())
                || code(t).is_some()
                || t.s == "Rs"
                || dollar_prefix(&t.s).is_some()
        }
        Tk::Sym => {
            symbol(&t.s).is_some()
                || matches!(t.s.as_str(), "~" | "-" | "−" | "+" | "(" | "." | "$")
        }
        Tk::Num => false,
    }
}

/// Words after a mention that may complete its value.
fn right_cue(p: &P<'_>, j: usize, prev_month_like: bool) -> Option<usize> {
    let t = p.t.get(j)?;
    let lo = t.lo.as_str();
    let s = t.s.as_str();
    let scale = matches!(
        s,
        "k" | "K" | "M" | "MM" | "mn" | "m" | "B" | "bn" | "b" | "tn" | "trn" | "T"
    ) || matches!(
        lo,
        "thousand" | "million" | "billion" | "trillion" | "lakh" | "crore"
    );
    let money = symbol(s).is_some()
        || code(t).is_some()
        || matches!(
            lo,
            "dollar"
                | "dollars"
                | "euro"
                | "euros"
                | "pound"
                | "pounds"
                | "sterling"
                | "yen"
                | "yuan"
                | "renminbi"
                | "rupee"
                | "rupees"
                | "cent"
                | "cents"
                | "kr"
        );
    let percent = s == "%"
        || matches!(
            lo,
            "percent" | "per" | "cent" | "bps" | "basis" | "points" | "percentage" | "pp"
        );
    let unit = UNIT_SYMBOLS.iter().any(|(a, _)| *a == s && *a != "in")
        || BYTE_UNITS.contains(&s)
        || UNIT_WORDS.iter().any(|(a, _)| *a == lo)
        || matches!(
            lo,
            "ton"
                | "tons"
                | "metric"
                | "square"
                | "feet"
                | "sq"
                | "degrees"
                | "celsius"
                | "fahrenheit"
        )
        || matches!(s, "°" | "C" | "F" | "/" | "h" | "2");
    let cue = matches!(
        lo,
        "ago" | "or" | "so" | "more" | "less" | "fewer" | "odd" | "times"
    ) || (s == "-" && p.lo(j + 1) == "odd")
        || s == "+";
    let dur = duration_unit(lo).is_some();
    if scale || money || percent || unit || cue || dur {
        return Some(j + 1);
    }
    if prev_month_like {
        if matches!(lo, "of" | ",") {
            return p.year(j + 1).map(|(e, _, _)| e);
        }
        return p.year(j).map(|(e, _, _)| e);
    }
    None
}

/// The value of the mention `[start, end)` (bytes of `text`).
pub fn parse(
    text: &str,
    start: usize,
    end: usize,
    fam: Family,
    reference: Option<Ymd>,
) -> Option<(Value, usize, usize)> {
    let from = floor(text, start.saturating_sub(120));
    let to = ceil(text, (end + 120).min(text.len()));
    let toks = tokenize(text, from, to);
    let first = toks.iter().position(|t| t.end > start)?;
    let last = toks.iter().rposition(|t| t.start < end)?;
    if last < first {
        return None;
    }
    let p0 = P {
        t: &toks,
        reference,
    };
    // widen left over cue tokens (at most four words)
    let mut a = first;
    let mut words = 0;
    while a > 0 && left_cue(&toks[a - 1]) && words < 4 {
        a -= 1;
        if toks[a].k == Tk::Word {
            words += 1;
        }
    }
    // widen right over suffixes
    let mut b = last + 1;
    for _ in 0..4 {
        let prev = &toks[b - 1];
        let month_like = month(prev).is_some()
            || matches!(prev.lo.as_str(), "quarter" | "half")
            || (prev.k == Tk::Num
                && toks
                    .get(b.wrapping_sub(2))
                    .is_some_and(|q| matches!(q.s.as_str(), "Q" | "H")))
            || SEASONS.contains(&prev.lo.as_str());
        match right_cue(&p0, b, month_like) {
            Some(e) if e > b => b = e,
            _ => break,
        }
    }
    let slice = &toks[a..b];
    let p = P {
        t: slice,
        reference,
    };
    let (m0, m1) = (first - a, last - a + 1);
    // scan leftmost-longest, preferring the entity's family
    let mut found: Vec<(usize, usize, X)> = Vec::new();
    let mut i = 0;
    while i < slice.len() {
        let cands = p.candidates(i);
        if cands.is_empty() {
            i += 1;
            continue;
        }
        let best_in = cands
            .iter()
            .filter(|(_, x)| fam.admits(x.kind) || x.invalid)
            .max_by_key(|(e, _)| *e);
        let best_any = cands.iter().max_by_key(|(e, _)| *e);
        let (e, x) = best_in.or(best_any)?.clone();
        found.push((i, e, x));
        i = e;
    }
    let over: Vec<&(usize, usize, X)> = found
        .iter()
        .filter(|(s, e, _)| *s < m1 && *e > m0)
        .collect();
    if over.len() != 1 {
        return None;
    }
    let (s, e, x) = over[0];
    if x.invalid || !fam.admits(x.kind) {
        return None;
    }
    let (bs, be) = (slice[*s].start, slice[e - 1].end);
    let v = Value {
        kind: x.kind,
        v: x.v,
        range: x.range,
        unit: x.unit.clone(),
        scale_word: x.scale_word.clone(),
        date: x.date.map(|r| DateRange {
            start: iso(r.a),
            end: iso(r.b),
            grain: r.g,
        }),
        fiscal: x.fiscal.clone(),
        approx: x.approx,
        bound: x.bound,
        relative: x.relative,
        ambiguous: x.ambiguous,
        span: Span {
            turn: None,
            start: 0,
            end: 0,
            end_turn: None,
        },
    };
    if v.v.is_some_and(|f| !f.is_finite())
        || v.range
            .is_some_and(|r| !r[0].is_finite() || !r[1].is_finite())
    {
        return None;
    }
    Some((v, bs, be))
}

fn floor(s: &str, mut i: usize) -> usize {
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil(s: &str, mut i: usize) -> usize {
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Adds `value` to the entities of `out` under `opts`. Mentions are read
/// from `input` at their spans (in the output's offset unit).
pub fn annotate(out: &mut Output, input: Input<'_>, opts: &ValueOptions) -> Result<()> {
    if !opts.on() {
        return Ok(());
    }
    let reference = match &opts.reference_date {
        Some(d) => Some(
            parse_iso(d)
                .ok_or_else(|| Error::Input(format!("reference_date: not an ISO date: {d}")))?,
        ),
        None => None,
    };
    let unit = match out.offsets {
        OffsetUnit::Utf8 => Unit::Byte,
        OffsetUnit::Codepoint => Unit::CodePoint,
        OffsetUnit::Utf16 => Unit::Utf16,
    };
    let texts: Vec<&str> = match input {
        Input::Text(t) => vec![t],
        Input::Turns(ts) => ts.iter().map(|(_, t)| t.as_str()).collect(),
    };
    let maps: Vec<OffsetMap> = texts.iter().map(|t| OffsetMap::new(t)).collect();
    for e in &mut out.entities {
        if e.speaker {
            continue;
        }
        let Some(fam) = family(&e.kind, &opts.values) else {
            continue;
        };
        for m in &e.mentions {
            let turn = m.span.turn.map_or(0, |t| t as usize);
            if m.span.end_turn.is_some_and(|t| t as usize != turn) || turn >= texts.len() {
                continue;
            }
            let (text, map) = (texts[turn], &maps[turn]);
            let to_b =
                |x: u64| map.convert(usize::try_from(x).unwrap_or(usize::MAX), unit, Unit::Byte);
            let (Ok(s), Ok(t)) = (to_b(m.span.start), to_b(m.span.end)) else {
                continue;
            };
            if let Some((mut v, bs, be)) = parse(text, s, t, fam, reference) {
                v.span = Span {
                    turn: m.span.turn,
                    start: map.convert(bs, Unit::Byte, unit)? as u64,
                    end: map.convert(be, Unit::Byte, unit)? as u64,
                    end_turn: None,
                };
                e.value = Some(v);
                break;
            }
        }
    }
    Ok(())
}
