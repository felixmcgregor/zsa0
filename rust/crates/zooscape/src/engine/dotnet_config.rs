//! The parts of `Microsoft.Extensions.Configuration` (9.0, binder 8.0.2) that decide what
//! settings the engine runs with when they come from JSON files: how a settings file is read
//! (`File.ReadAllText`-style decoding, `System.Text.Json` with comments and trailing commas,
//! `JsonConfigurationFileParser`), how providers are layered (`GetChildKeys`, the key order of
//! `ConfigurationKeyComparer` and `List.Sort`, `AsEnumerable`), and the string conversions of
//! the `ConfigurationBinder` (`Int32Converter`, `DoubleConverter`).
//!
//! [`Settings::with_layers`](super::settings::Settings::with_layers) binds `GameSettings` on top
//! of this. Every behaviour here was checked against the oracle, which builds its settings with
//! the real libraries (`dotnet/Oracle/GameOptions.cs`); the cases are kept in
//! `tests/scenarios/engine-fix/settings_binding.json` and replayed by `cargo test` and
//! `zs-verify settings`.

use std::cmp::Ordering;
use std::collections::HashMap;

// ---- text files ---------------------------------------------------------------------------------

/// `File.ReadAllText(path)` / `new StreamReader(stream)`: UTF-8 unless a byte order mark says
/// otherwise (UTF-8, UTF-16 LE/BE, UTF-32 LE/BE); the mark is dropped and invalid sequences
/// become U+FFFD.
pub fn read_all_text(bytes: &[u8]) -> String {
    fn utf16(bytes: &[u8], big_endian: bool) -> String {
        let units: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|p| {
                if big_endian {
                    u16::from_be_bytes([p[0], p[1]])
                } else {
                    u16::from_le_bytes([p[0], p[1]])
                }
            })
            .collect();
        let mut text = String::from_utf16_lossy(&units);
        if bytes.len() % 2 == 1 {
            text.push('\u{FFFD}');
        }
        text
    }
    fn utf32(bytes: &[u8], big_endian: bool) -> String {
        let mut text: String = bytes
            .chunks_exact(4)
            .map(|p| {
                let value = if big_endian {
                    u32::from_be_bytes([p[0], p[1], p[2], p[3]])
                } else {
                    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
                };
                char::from_u32(value).unwrap_or('\u{FFFD}')
            })
            .collect();
        if !bytes.len().is_multiple_of(4) {
            text.push('\u{FFFD}');
        }
        text
    }
    match bytes {
        [0xFE, 0xFF, rest @ ..] => utf16(rest, true),
        [0xFF, 0xFE, 0, 0, rest @ ..] => utf32(rest, false),
        [0xFF, 0xFE, rest @ ..] => utf16(rest, false),
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        [0, 0, 0xFE, 0xFF, rest @ ..] => utf32(rest, true),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

// ---- OrdinalIgnoreCase ------------------------------------------------------------------------

/// The upper-case mapping of `StringComparison.OrdinalIgnoreCase` (`OrdinalCasing.ToUpper`):
/// Unicode's simple upper-case mapping, except that U+0131 (dotless i) and U+017F (long s) are
/// left alone so that no non-ASCII letter equals an ASCII one.
pub fn ordinal_upper(c: char) -> char {
    if c.is_ascii() {
        return c.to_ascii_uppercase();
    }
    let code = c as u32;
    match code {
        0x0131 | 0x017F => return c,
        // Simple mappings of the Greek letters with ypogegrammeni, whose full mapping (the one
        // `char::to_uppercase` gives) has two characters.
        0x1F80..=0x1F87 | 0x1F90..=0x1F97 | 0x1FA0..=0x1FA7 => {
            return char::from_u32(code + 8).unwrap_or(c)
        }
        0x1FB3 => return '\u{1FBC}',
        0x1FC3 => return '\u{1FCC}',
        0x1FF3 => return '\u{1FFC}',
        _ => {}
    }
    let mut upper = c.to_uppercase();
    match (upper.next(), upper.next()) {
        (Some(u), None) => u,
        _ => c,
    }
}

/// The key a case-insensitive dictionary files `key` under.
pub fn fold_key(key: &str) -> String {
    key.chars().map(ordinal_upper).collect()
}

/// `string.Equals(a, b, StringComparison.OrdinalIgnoreCase)`.
pub fn eq_ignore_case(a: &str, b: &str) -> bool {
    a.chars()
        .map(ordinal_upper)
        .eq(b.chars().map(ordinal_upper))
}

/// `a.CompareTo(b, StringComparison.OrdinalIgnoreCase)` (UTF-16 code units of the upper-cased
/// strings, then length).
pub fn cmp_ignore_case(a: &str, b: &str) -> Ordering {
    let units = |s: &str| -> Vec<u16> {
        let mut buffer = [0u16; 2];
        s.chars()
            .flat_map(|c| ordinal_upper(c).encode_utf16(&mut buffer).to_vec())
            .collect()
    };
    units(a).cmp(&units(b))
}

/// `key.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)`: the rest of `key`.
pub fn strip_prefix_ignore_case<'a>(key: &'a str, prefix: &str) -> Option<&'a str> {
    let wanted = prefix.encode_utf16().count();
    let mut units = 0;
    let mut end = 0;
    for (i, c) in key.char_indices() {
        if units >= wanted {
            break;
        }
        units += c.len_utf16();
        end = i + c.len_utf8();
    }
    (units == wanted && eq_ignore_case(&key[..end], prefix)).then(|| &key[end..])
}

// ---- number parsing ---------------------------------------------------------------------------

/// White space of `NumberStyles.AllowLeadingWhite` / `AllowTrailingWhite`.
fn is_number_white(c: char) -> bool {
    matches!(c, '\u{9}'..='\u{D}' | ' ')
}

/// `int.TryParse(s, NumberStyles.Integer, invariant or en-US)`: optional white space, an
/// optional sign, ASCII digits, optional white space, then nothing but `'\0'`s.
pub fn parse_int_integer_style(s: &str) -> Option<i32> {
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() && is_number_white(chars[i]) {
        i += 1;
    }
    let mut negative = false;
    if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
        negative = chars[i] == '-';
        i += 1;
    }
    let start = i;
    let mut value: i64 = 0;
    while i < chars.len() && chars[i].is_ascii_digit() {
        value = value * 10 + (chars[i] as i64 - '0' as i64);
        if value > 1 << 31 {
            return None; // overflow (keeps reading in C#, but the result is an error either way)
        }
        i += 1;
    }
    if i == start {
        return None;
    }
    while i < chars.len() && is_number_white(chars[i]) {
        i += 1;
    }
    if chars[i..].iter().any(|&c| c != '\0') {
        return None;
    }
    let value = if negative { -value } else { value };
    i32::try_from(value).ok()
}

/// `Convert.ToInt32(s, 16)` (`ParseNumbers.StringToInt` with `IsTight`).
fn parse_hex_int32(s: &str) -> Option<i32> {
    let chars: Vec<char> = s.chars().collect();
    if chars.is_empty() {
        return None; // ArgumentOutOfRangeException
    }
    let mut i = 0;
    match chars[0] {
        '-' => return None, // "cannot have a negative value" for radix 16
        '+' => i += 1,
        _ => {}
    }
    if i + 1 < chars.len() && chars[i] == '0' && (chars[i + 1] == 'x' || chars[i + 1] == 'X') {
        i += 2;
    }
    let start = i;
    let mut result: u32 = 0;
    while i < chars.len() {
        let Some(digit) = chars[i].to_digit(16) else {
            break;
        };
        if result > u32::MAX / 16 {
            return None;
        }
        result = result * 16 + digit;
        i += 1;
    }
    if i == start || i < chars.len() {
        return None;
    }
    Some(result as i32)
}

/// `Int32Converter.ConvertFromInvariantString` (what the binder does with a configuration value
/// for an `int` property): trimmed; `#`, `0x` and `&h` prefixes mean hexadecimal.
pub fn convert_int32(value: &str) -> Option<i32> {
    let text = value.trim();
    if let Some(hex) = text.strip_prefix('#') {
        return parse_hex_int32(hex);
    }
    let lower: String = text
        .chars()
        .take(2)
        .collect::<String>()
        .to_ascii_lowercase();
    if lower == "0x" || lower == "&h" {
        return parse_hex_int32(&text[2..]);
    }
    parse_int_integer_style(text)
}

/// `double.Parse(s, NumberStyles.Float, CultureInfo.InvariantCulture)` (.NET Core 3.0+):
/// `[ws][sign]digits[.digits][e[sign]digits][ws]` then only `'\0'`s, correctly rounded, too
/// large = infinity; otherwise (trimmed, case-insensitive) `Infinity`, `-Infinity`, `NaN`,
/// `+Infinity`, `+NaN` or `-NaN`.
pub fn parse_double_float_style(s: &str) -> Option<f64> {
    if let Some(value) = parse_double_number(s) {
        return Some(value);
    }
    let t = s.trim();
    if eq_ignore_case(t, "Infinity") {
        return Some(f64::INFINITY);
    }
    if eq_ignore_case(t, "-Infinity") {
        return Some(f64::NEG_INFINITY);
    }
    if eq_ignore_case(t, "NaN") {
        return Some(f64::NAN);
    }
    if let Some(rest) = t.strip_prefix('+') {
        if eq_ignore_case(rest, "Infinity") {
            return Some(f64::INFINITY);
        }
        if eq_ignore_case(rest, "NaN") {
            return Some(f64::NAN);
        }
        return None;
    }
    if let Some(rest) = t.strip_prefix('-') {
        if eq_ignore_case(rest, "NaN") {
            return Some(f64::NAN);
        }
    }
    None
}

fn parse_double_number(s: &str) -> Option<f64> {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n && is_number_white(chars[i]) {
        i += 1;
    }
    let mut negative = false;
    if i < n && (chars[i] == '+' || chars[i] == '-') {
        negative = chars[i] == '-';
        i += 1;
    }
    let mut integral = String::new();
    while i < n && chars[i].is_ascii_digit() {
        integral.push(chars[i]);
        i += 1;
    }
    let mut fraction = String::new();
    if i < n && chars[i] == '.' {
        i += 1;
        while i < n && chars[i].is_ascii_digit() {
            fraction.push(chars[i]);
            i += 1;
        }
    }
    if integral.is_empty() && fraction.is_empty() {
        return None;
    }
    let mut exponent = String::from("0");
    if i < n && (chars[i] == 'e' || chars[i] == 'E') {
        let mut j = i + 1;
        let mut sign = "";
        if j < n && (chars[j] == '+' || chars[j] == '-') {
            sign = if chars[j] == '-' { "-" } else { "" };
            j += 1;
        }
        if j < n && chars[j].is_ascii_digit() {
            let mut digits = String::new();
            while j < n && chars[j].is_ascii_digit() {
                digits.push(chars[j]);
                j += 1;
            }
            exponent = format!("{sign}{digits}");
            i = j;
        }
        // else: the 'e' is not part of the number (and then trailing junk)
    }
    while i < n && is_number_white(chars[i]) {
        i += 1;
    }
    if chars[i..].iter().any(|&c| c != '\0') {
        return None;
    }
    // Rust's parser is correctly rounded like .NET's and saturates huge exponents.
    let normalized = format!(
        "{}{}.{}e{}",
        if negative { "-" } else { "" },
        if integral.is_empty() { "0" } else { &integral },
        if fraction.is_empty() { "0" } else { &fraction },
        exponent
    );
    normalized.parse::<f64>().ok()
}

/// `DoubleConverter.ConvertFromInvariantString`: trimmed, then `double.Parse` as above (no
/// hexadecimal forms: `&h...` fails like any other junk).
pub fn convert_double(value: &str) -> Option<f64> {
    parse_double_float_style(value.trim())
}

/// How .NET prints a double that is not a JSON number (`"R"` format / System.Text.Json's named
/// floating-point literals).
pub fn non_finite_name(value: f64) -> Option<&'static str> {
    if value.is_nan() {
        Some("NaN")
    } else if value == f64::INFINITY {
        Some("Infinity")
    } else if value == f64::NEG_INFINITY {
        Some("-Infinity")
    } else {
        None
    }
}

// ---- configuration keys -----------------------------------------------------------------------

/// `ConfigurationKeyComparer.Compare` (sign only): path parts compared one by one, integers
/// (`int.TryParse`) numerically and before strings, strings with `OrdinalIgnoreCase`.
pub fn configuration_key_compare(x: &str, y: &str) -> i32 {
    fn skip_delimiters(s: &str) -> &str {
        s.trim_start_matches(':')
    }
    fn compare_part(a: &str, b: &str) -> i32 {
        match (parse_int_integer_style(a), parse_int_integer_style(b)) {
            (None, None) => match cmp_ignore_case(a, b) {
                Ordering::Less => -1,
                Ordering::Equal => 0,
                Ordering::Greater => 1,
            },
            // `value1 - value2` in unchecked C# arithmetic
            (Some(a), Some(b)) => a.wrapping_sub(b),
            (Some(_), None) => -1,
            (None, Some(_)) => 1,
        }
    }
    let mut x = skip_delimiters(x);
    let mut y = skip_delimiters(y);
    while !x.is_empty() && !y.is_empty() {
        let xi = x.find(':');
        let yi = y.find(':');
        let result = compare_part(xi.map_or(x, |k| &x[..k]), yi.map_or(y, |k| &y[..k]));
        if result != 0 {
            return result;
        }
        x = xi.map_or("", |k| skip_delimiters(&x[k + 1..]));
        y = yi.map_or("", |k| skip_delimiters(&y[k + 1..]));
    }
    if x.is_empty() {
        if y.is_empty() {
            0
        } else {
            -1
        }
    } else {
        1
    }
}

// ---- List<T>.Sort(Comparison<T>) ----------------------------------------------------------------

/// `List<T>.Sort(comparison)` = `ArraySortHelper<T>.IntrospectiveSort`: insertion sort up to 16
/// elements (special cases for 2 and 3), else median-of-three quicksort with a heapsort
/// fallback. Not stable, and the order of equal elements is part of what the binder produces.
pub fn dotnet_list_sort<T: Clone>(keys: &mut [T], cmp: &dyn Fn(&T, &T) -> i32) {
    if keys.len() > 1 {
        let depth_limit = 2 * ((keys.len() as u32).ilog2() as i32 + 1);
        intro_sort(keys, depth_limit, cmp);
    }
}

fn intro_sort<T: Clone>(keys: &mut [T], mut depth_limit: i32, cmp: &dyn Fn(&T, &T) -> i32) {
    let mut partition_size = keys.len();
    while partition_size > 1 {
        if partition_size <= 16 {
            if partition_size == 2 {
                swap_if_greater(keys, cmp, 0, 1);
                return;
            }
            if partition_size == 3 {
                swap_if_greater(keys, cmp, 0, 1);
                swap_if_greater(keys, cmp, 0, 2);
                swap_if_greater(keys, cmp, 1, 2);
                return;
            }
            insertion_sort(&mut keys[..partition_size], cmp);
            return;
        }
        if depth_limit == 0 {
            heap_sort(&mut keys[..partition_size], cmp);
            return;
        }
        depth_limit -= 1;
        let p = pick_pivot_and_partition(&mut keys[..partition_size], cmp);
        intro_sort(&mut keys[p + 1..partition_size], depth_limit, cmp);
        partition_size = p;
    }
}

fn swap_if_greater<T>(keys: &mut [T], cmp: &dyn Fn(&T, &T) -> i32, i: usize, j: usize) {
    if cmp(&keys[i], &keys[j]) > 0 {
        keys.swap(i, j);
    }
}

fn pick_pivot_and_partition<T: Clone>(keys: &mut [T], cmp: &dyn Fn(&T, &T) -> i32) -> usize {
    let hi = keys.len() - 1;
    let middle = hi >> 1;
    swap_if_greater(keys, cmp, 0, middle);
    swap_if_greater(keys, cmp, 0, hi);
    swap_if_greater(keys, cmp, middle, hi);
    let pivot = keys[middle].clone();
    keys.swap(middle, hi - 1);
    let mut left = 0usize;
    let mut right = hi - 1;
    while left < right {
        loop {
            left += 1;
            if cmp(&keys[left], &pivot) >= 0 {
                break;
            }
        }
        loop {
            right -= 1;
            if cmp(&pivot, &keys[right]) >= 0 {
                break;
            }
        }
        if left >= right {
            break;
        }
        keys.swap(left, right);
    }
    if left != hi - 1 {
        keys.swap(left, hi - 1);
    }
    left
}

fn heap_sort<T: Clone>(keys: &mut [T], cmp: &dyn Fn(&T, &T) -> i32) {
    let n = keys.len();
    for i in (1..=n >> 1).rev() {
        down_heap(keys, i, n, cmp);
    }
    for i in (2..=n).rev() {
        keys.swap(0, i - 1);
        down_heap(keys, 1, i - 1, cmp);
    }
}

fn down_heap<T: Clone>(keys: &mut [T], mut i: usize, n: usize, cmp: &dyn Fn(&T, &T) -> i32) {
    let d = keys[i - 1].clone();
    while i <= n >> 1 {
        let mut child = 2 * i;
        if child < n && cmp(&keys[child - 1], &keys[child]) < 0 {
            child += 1;
        }
        if cmp(&d, &keys[child - 1]) >= 0 {
            break;
        }
        keys[i - 1] = keys[child - 1].clone();
        i = child;
    }
    keys[i - 1] = d;
}

fn insertion_sort<T: Clone>(keys: &mut [T], cmp: &dyn Fn(&T, &T) -> i32) {
    for i in 0..keys.len() - 1 {
        let t = keys[i + 1].clone();
        let mut j = i as isize;
        while j >= 0 && cmp(&t, &keys[j as usize]) < 0 {
            keys[j as usize + 1] = keys[j as usize].clone();
            j -= 1;
        }
        keys[(j + 1) as usize] = t;
    }
}

// ---- providers ----------------------------------------------------------------------------------

/// The data of one configuration provider: keys (case-insensitive, first spelling kept) and
/// values (`None` = the JSON `{}` / `[]` placeholder), in insertion order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProviderData {
    entries: Vec<(String, Option<String>)>,
    index: HashMap<String, usize>,
}

impl ProviderData {
    pub fn new() -> ProviderData {
        ProviderData::default()
    }

    pub fn entries(&self) -> &[(String, Option<String>)] {
        &self.entries
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(&fold_key(key))
    }

    /// `Data[key] = value`: an existing key keeps its spelling and position.
    pub fn set(&mut self, key: &str, value: Option<String>) {
        let folded = fold_key(key);
        match self.index.get(&folded) {
            Some(&k) => self.entries[k].1 = value,
            None => {
                self.index.insert(folded, self.entries.len());
                self.entries.push((key.to_string(), value));
            }
        }
    }

    /// `TryGet`: `Some(value)` if the key exists (the value may be `None`).
    pub fn get(&self, key: &str) -> Option<&Option<String>> {
        self.index.get(&fold_key(key)).map(|&k| &self.entries[k].1)
    }

    /// `ConfigurationProvider.GetChildKeys(earlierKeys, parentPath)`: this provider's next path
    /// segment below `parent` (one per key, duplicates included), then `earlier`, sorted.
    pub fn child_keys(&self, earlier: Vec<String>, parent: Option<&str>) -> Vec<String> {
        let segment = |rest: &str| rest.split(':').next().unwrap_or("").to_string();
        let mut results: Vec<String> = Vec::new();
        for (key, _) in &self.entries {
            match parent {
                None => results.push(segment(key)),
                Some(parent) => {
                    if let Some(rest) = strip_prefix_ignore_case(key, parent) {
                        if let Some(rest) = rest.strip_prefix(':') {
                            results.push(segment(rest));
                        }
                    }
                }
            }
        }
        results.extend(earlier);
        dotnet_list_sort(&mut results, &|a: &String, b: &String| {
            configuration_key_compare(a, b)
        });
        results
    }
}

/// `ConfigurationRoot.GetChildren` below `parent` over providers in registration order: the
/// providers' `GetChildKeys` chained, then `Distinct(StringComparer.OrdinalIgnoreCase)`.
pub fn child_keys(providers: &[&ProviderData], parent: Option<&str>) -> Vec<String> {
    let mut keys = Vec::new();
    for provider in providers {
        keys = provider.child_keys(keys, parent);
    }
    let mut seen = std::collections::HashSet::new();
    keys.retain(|key| seen.insert(fold_key(key)));
    keys
}

/// `ConfigurationRoot[key]`: the value of the last provider that has the key.
pub fn value<'a>(providers: &[&'a ProviderData], key: &str) -> Option<&'a str> {
    providers
        .iter()
        .rev()
        .find_map(|provider| provider.get(key))
        .and_then(|value| value.as_deref())
}

/// `configuration.AsEnumerable(makePathsRelative: true)` of the root (`section = None`) or of a
/// section of a one-provider configuration: every section below it (depth first, children in
/// reverse key order, the way the stack-based C# visits them) with its relative path and value.
pub fn as_enumerable(data: &ProviderData, section: Option<&str>) -> Vec<(String, Option<String>)> {
    let providers = [data];
    let prefix_len = section.map_or(0, |s| s.len() + 1);
    let mut stack: Vec<Option<String>> = vec![section.map(str::to_string)];
    let mut out = Vec::new();
    let mut first = true;
    while let Some(path) = stack.pop() {
        if !first {
            let path = path.as_deref().unwrap_or("");
            out.push((
                path[prefix_len.min(path.len())..].to_string(),
                value(&providers, path).map(str::to_string),
            ));
        }
        first = false;
        for child in child_keys(&providers, path.as_deref()) {
            stack.push(Some(match &path {
                Some(path) => format!("{path}:{child}"),
                None => child,
            }));
        }
    }
    out
}

// ---- JSON configuration files -----------------------------------------------------------------

/// Why a JSON configuration file cannot be loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonConfigError {
    /// `JsonException` / `FormatException`: not valid JSON configuration (the oracle exits 2).
    Format(String),
    /// `InvalidOperationException` from unescaping a string with a broken surrogate pair (the
    /// oracle does not catch it: exit 1).
    InvalidOperation(String),
}

#[derive(Debug)]
enum Node {
    Object(Vec<(JsonString, Node)>),
    Array(Vec<Node>),
    /// Raw number text (`JsonElement.ToString()` of a number).
    Number(String),
    String(JsonString),
    True,
    False,
    Null,
}

/// An unescaped JSON string, or the error `GetString()` would throw.
#[derive(Debug)]
struct JsonString(Result<String, String>);

struct Reader<'a> {
    bytes: &'a [u8],
    text: &'a str,
    pos: usize,
    depth: usize,
}

const MAX_DEPTH: usize = 64;

impl<'a> Reader<'a> {
    fn error<T>(&self, message: &str) -> Result<T, JsonConfigError> {
        Err(JsonConfigError::Format(format!(
            "{message} (byte {})",
            self.pos
        )))
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_white(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    /// White space and comments (`JsonCommentHandling.Skip`).
    fn skip_white_and_comments(&mut self) -> Result<(), JsonConfigError> {
        loop {
            self.skip_white();
            if self.peek() != Some(b'/') {
                return Ok(());
            }
            match self.bytes.get(self.pos + 1) {
                Some(b'/') => {
                    let start = self.pos + 2;
                    let end = self.bytes[start..]
                        .iter()
                        .position(|&b| b == b'\n' || b == b'\r')
                        .map_or(self.bytes.len(), |k| start + k);
                    if self.text[start..end].contains(['\u{2028}', '\u{2029}']) {
                        return self.error(
                            "Found invalid line or paragraph separator character while reading a comment.",
                        );
                    }
                    self.pos = end;
                }
                Some(b'*') => {
                    let start = self.pos + 2;
                    match self.text[start..].find("*/") {
                        Some(k) => {
                            if self.text[start..start + k].contains(['\u{2028}', '\u{2029}']) {
                                return self.error(
                                    "Found invalid line or paragraph separator character while reading a comment.",
                                );
                            }
                            self.pos = start + k + 2;
                        }
                        None => {
                            return self
                                .error("Expected end of comment, but instead reached end of data.")
                        }
                    }
                }
                _ => return self.error("'/' is an invalid start of a value."),
            }
        }
    }

    fn expect_delimiter(&self) -> Result<(), JsonConfigError> {
        match self.peek() {
            None | Some(b' ' | b'\t' | b'\n' | b'\r' | b',' | b'}' | b']' | b'/') => Ok(()),
            Some(_) => self.error("invalid character after a value"),
        }
    }

    fn value(&mut self) -> Result<Node, JsonConfigError> {
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Node::String(self.string()?)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(b't') => self.literal("true", Node::True),
            Some(b'f') => self.literal("false", Node::False),
            Some(b'n') => self.literal("null", Node::Null),
            None => self.error("Expected a value, but reached end of data."),
            Some(_) => self.error("invalid start of a value"),
        }
    }

    fn enter(&mut self) -> Result<(), JsonConfigError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return self.error("The maximum configured depth of 64 has been exceeded.");
        }
        self.pos += 1;
        Ok(())
    }

    fn object(&mut self) -> Result<Node, JsonConfigError> {
        self.enter()?;
        let mut members = Vec::new();
        self.skip_white_and_comments()?;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Node::Object(members));
        }
        loop {
            if self.peek() != Some(b'"') {
                return self.error("invalid start of a property name. Expected a '\"'.");
            }
            let name = self.string()?;
            // Only white space (no comments) between a property name and its ':'.
            self.skip_white();
            if self.peek() != Some(b':') {
                return self.error("invalid character after a property name. Expected a ':'.");
            }
            self.pos += 1;
            self.skip_white_and_comments()?;
            let value = self.value()?;
            members.push((name, value));
            self.skip_white_and_comments()?;
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_white_and_comments()?;
                    if self.peek() == Some(b'}') {
                        // AllowTrailingCommas
                        self.pos += 1;
                        break;
                    }
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return self.error("expected ',' or '}' after a property value"),
            }
        }
        self.depth -= 1;
        Ok(Node::Object(members))
    }

    fn array(&mut self) -> Result<Node, JsonConfigError> {
        self.enter()?;
        let mut items = Vec::new();
        self.skip_white_and_comments()?;
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Node::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_white_and_comments()?;
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_white_and_comments()?;
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        break;
                    }
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return self.error("expected ',' or ']' after an array item"),
            }
        }
        self.depth -= 1;
        Ok(Node::Array(items))
    }

    fn literal(&mut self, word: &str, node: Node) -> Result<Node, JsonConfigError> {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            self.expect_delimiter()?;
            Ok(node)
        } else {
            self.error("invalid literal")
        }
    }

    fn number(&mut self) -> Result<Node, JsonConfigError> {
        let start = self.pos;
        let digits = |r: &mut Reader| {
            let begin = r.pos;
            while matches!(r.peek(), Some(b'0'..=b'9')) {
                r.pos += 1;
            }
            r.pos - begin
        };
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return self.error("Invalid leading zero before a digit.");
                }
            }
            Some(b'1'..=b'9') => {
                digits(self);
            }
            _ => return self.error("expected a digit after a sign"),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if digits(self) == 0 {
                return self.error("expected a digit after a decimal point");
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if digits(self) == 0 {
                return self.error("expected a digit in the exponent");
            }
        }
        self.expect_delimiter()?;
        Ok(Node::Number(self.text[start..self.pos].to_string()))
    }

    fn string(&mut self) -> Result<JsonString, JsonConfigError> {
        self.pos += 1; // opening quote
        let mut units: Vec<u16> = Vec::new();
        let mut from_escape: Vec<bool> = Vec::new();
        let mut buffer = [0u16; 2];
        loop {
            let Some(&b) = self.bytes.get(self.pos) else {
                return self.error("Expected end of string, but instead reached end of data.");
            };
            match b {
                b'"' => {
                    self.pos += 1;
                    break;
                }
                0..=0x1F => return self.error("invalid character within a JSON string"),
                b'\\' => {
                    let escape = self.bytes.get(self.pos + 1).copied();
                    let simple = match escape {
                        Some(b'"') => Some(b'"'),
                        Some(b'\\') => Some(b'\\'),
                        Some(b'/') => Some(b'/'),
                        Some(b'b') => Some(8),
                        Some(b'f') => Some(12),
                        Some(b'n') => Some(b'\n'),
                        Some(b'r') => Some(b'\r'),
                        Some(b't') => Some(b'\t'),
                        _ => None,
                    };
                    if let Some(c) = simple {
                        units.push(c as u16);
                        from_escape.push(false);
                        self.pos += 2;
                    } else if escape == Some(b'u') {
                        let hex = self.text.get(self.pos + 2..self.pos + 6).unwrap_or("");
                        if hex.len() != 4 || !hex.bytes().all(|h| h.is_ascii_hexdigit()) {
                            return self.error("invalid \\u escape within a JSON string");
                        }
                        units.push(u16::from_str_radix(hex, 16).unwrap_or(0));
                        from_escape.push(true);
                        self.pos += 6;
                    } else {
                        return self.error("invalid escapable character within a JSON string");
                    }
                }
                _ => {
                    let c = self.text[self.pos..].chars().next().unwrap_or('\u{FFFD}');
                    let encoded = c.encode_utf16(&mut buffer);
                    from_escape.extend(std::iter::repeat_n(false, encoded.len()));
                    units.extend_from_slice(encoded);
                    self.pos += c.len_utf8();
                }
            }
        }
        Ok(JsonString(unescape_units(&units, &from_escape)))
    }
}

/// `JsonReaderHelper.TryUnescape`'s surrogate rules for `\\u` escapes: a low surrogate first,
/// a high one not followed by a `\\u` escape, or followed by one that is not a low surrogate,
/// throw `InvalidOperationException` (when the string is read, not when the file is parsed).
fn unescape_units(units: &[u16], from_escape: &[bool]) -> Result<String, String> {
    let invalid = |u: u16| {
        format!(
            "Cannot read invalid UTF-16 JSON text as string. Invalid surrogate value: '0x{u:02X}'."
        )
    };
    let mut k = 0;
    while k < units.len() {
        let u = units[k];
        if from_escape[k] && (0xD800..=0xDFFF).contains(&u) {
            if u >= 0xDC00 {
                return Err(invalid(u));
            }
            match (units.get(k + 1), from_escape.get(k + 1)) {
                (Some(&low), Some(true)) => {
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(invalid(low));
                    }
                    k += 2;
                    continue;
                }
                _ => return Err(
                    "Cannot read incomplete UTF-16 JSON text as string with missing low surrogate."
                        .to_string(),
                ),
            }
        }
        k += 1;
    }
    Ok(String::from_utf16_lossy(units))
}

/// `JsonConfigurationFileParser.Parse`: the file's flattened keys (`a:b:0`) with their values
/// (`JsonElement.ToString()`: raw number text, `True`/`False`, `""` for null) in document
/// order; `{}` and `[]` give a `None` value; a scalar for a key that is already there is an
/// error (`A duplicate key 'X' was found.`), keys compared case-insensitively.
pub fn parse_json_configuration(text: &str) -> Result<ProviderData, JsonConfigError> {
    let mut reader = Reader {
        bytes: text.as_bytes(),
        text,
        pos: 0,
        depth: 0,
    };
    reader.skip_white_and_comments()?;
    if reader.peek().is_none() {
        return Err(JsonConfigError::Format(
            "The input does not contain any JSON tokens.".to_string(),
        ));
    }
    let root = reader.value()?;
    reader.skip_white_and_comments()?;
    if reader.peek().is_some() {
        return reader.error("invalid after a single JSON value. Expected end of data.");
    }
    let members = match root {
        Node::Object(members) => members,
        other => {
            let kind = match other {
                Node::Array(_) => "Array",
                Node::Number(_) => "Number",
                Node::String(_) => "String",
                Node::True => "True",
                Node::False => "False",
                _ => "Null",
            };
            return Err(JsonConfigError::Format(format!(
                "Top-level JSON element must be an object. Instead, '{kind}' was found."
            )));
        }
    };
    let mut data = ProviderData::new();
    let mut paths: Vec<String> = Vec::new();
    visit_object(&members, &mut paths, &mut data)?;
    Ok(data)
}

fn name_of(name: &JsonString) -> Result<&str, JsonConfigError> {
    name.0
        .as_deref()
        .map_err(|e| JsonConfigError::InvalidOperation(e.clone()))
}

fn visit_object(
    members: &[(JsonString, Node)],
    paths: &mut Vec<String>,
    data: &mut ProviderData,
) -> Result<(), JsonConfigError> {
    for (name, value) in members {
        let name = name_of(name)?;
        let path = match paths.last() {
            Some(parent) => format!("{parent}:{name}"),
            None => name.to_string(),
        };
        paths.push(path);
        visit_value(value, paths, data)?;
        paths.pop();
    }
    if members.is_empty() {
        if let Some(path) = paths.last() {
            data.set(path, None);
        }
    }
    Ok(())
}

fn visit_value(
    value: &Node,
    paths: &mut Vec<String>,
    data: &mut ProviderData,
) -> Result<(), JsonConfigError> {
    match value {
        Node::Object(members) => visit_object(members, paths, data),
        Node::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                let path = format!("{}:{index}", paths.last().map_or("", String::as_str));
                paths.push(path);
                visit_value(item, paths, data)?;
                paths.pop();
            }
            if items.is_empty() {
                if let Some(path) = paths.last() {
                    data.set(path, None);
                }
            }
            Ok(())
        }
        scalar => {
            let key = paths.last().cloned().unwrap_or_default();
            if data.contains_key(&key) {
                return Err(JsonConfigError::Format(format!(
                    "A duplicate key '{key}' was found."
                )));
            }
            let text = match scalar {
                Node::Number(raw) => raw.clone(),
                Node::String(s) => s.0.clone().map_err(JsonConfigError::InvalidOperation)?,
                Node::True => "True".to_string(),
                Node::False => "False".to_string(),
                _ => String::new(),
            };
            data.set(&key, Some(text));
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_all_text_handles_byte_order_marks() {
        assert_eq!(read_all_text(b"\xEF\xBB\xBFab"), "ab");
        assert_eq!(read_all_text(b"\xFF\xFEa\x00b\x00"), "ab");
        assert_eq!(read_all_text(b"\xFE\xFF\x00a\x00b"), "ab");
        assert_eq!(read_all_text(b"\xFF\xFE\x00\x00a\x00\x00\x00"), "a");
        assert_eq!(read_all_text(b"\x00\x00\xFE\xFF\x00\x00\x00a"), "a");
        assert_eq!(read_all_text(b"\xEF\xBB\xBF\xEF\xBB\xBFx"), "\u{FEFF}x");
        assert_eq!(read_all_text(b"x\xFFy"), "x\u{FFFD}y");
    }

    #[test]
    fn ordinal_ignore_case_matches_dotnet() {
        assert!(eq_ignore_case("maxTicks", "MaxTicks"));
        assert!(!eq_ignore_case("MaxT\u{131}cks", "MaxTicks"));
        assert!(!eq_ignore_case("MaxTick\u{17F}", "MaxTicks"));
        assert!(!eq_ignore_case("MaxTic\u{212A}s", "MaxTicks"));
        for (a, b) in [
            ("\u{C4}", "\u{E4}"),
            ("\u{3C3}", "\u{3C2}"),
            ("\u{B5}", "\u{39C}"),
            ("\u{FF}", "\u{178}"),
            ("\u{10428}", "\u{10400}"),
            ("\u{1C5}", "\u{1C4}"),
            ("\u{1FB3}", "\u{1FBC}"),
        ] {
            assert!(eq_ignore_case(a, b), "{a} {b}");
        }
        assert_eq!(
            strip_prefix_ignore_case("gamesettings:X", "GameSettings"),
            Some(":X")
        );
        assert_eq!(strip_prefix_ignore_case("Game", "GameSettings"), None);
    }

    #[test]
    fn int32_converter_cases() {
        let ok = [
            ("12", 12),
            (" 12 ", 12),
            ("+12", 12),
            ("0x1F", 31),
            ("#1F", 31),
            ("&h1F", 31),
            ("&H1f", 31),
            ("0X1f", 31),
            (" #1F ", 31),
            ("0x0x10", 16),
            ("0x+10", 16),
            ("&h0x10", 16),
            ("0xFFFFFFFF", -1),
            ("0x7FFFFFFF", i32::MAX),
            ("0x80000000", i32::MIN),
            ("0x000000000000000001", 1),
            ("#ff", 255),
            ("5\0", 5),
            ("5 \0", 5),
            ("5\0 ", 5),
            ("5 \0 ", 5),
            ("\u{a0}5", 5),
            ("\t7\n", 7),
            ("00012", 12),
            ("-0", 0),
            ("-2147483648", i32::MIN),
        ];
        for (text, expected) in ok {
            assert_eq!(convert_int32(text), Some(expected), "{text:?}");
        }
        let bad = [
            "",
            "1e3",
            "12.0",
            "True",
            "0x",
            "#-5",
            "0x100000000",
            "#",
            "0x 10",
            "1_000",
            "\u{663}",
            "-",
            "12 34",
            "-0x10",
            "\u{ff17}",
            "2147483648",
            "-2147483649",
            "5\0x",
            "0x1F\0",
            "0x1G",
            "- 5",
            "--5",
            "+-5",
        ];
        for text in bad {
            assert_eq!(convert_int32(text), None, "{text:?}");
        }
    }

    #[test]
    fn double_converter_cases() {
        let ok: [(&str, f64); 12] = [
            ("2.5", 2.5),
            ("  2.5  ", 2.5),
            ("+.5", 0.5),
            ("5.", 5.0),
            ("1E+2", 100.0),
            ("2.5\0", 2.5),
            ("2.5\0\0", 2.5),
            ("2.5\0 ", 2.5),
            ("1e-99999999999", 0.0),
            ("0e99999999999", 0.0),
            (
                "0.1000000000000000055511151231257827021181583404541015625",
                0.1,
            ),
            (
                "2.00000000000000011102230246251565404236316680908203125",
                2.0,
            ),
        ];
        for (text, expected) in ok {
            assert_eq!(
                convert_double(text).map(f64::to_bits),
                Some(expected.to_bits()),
                "{text:?}"
            );
        }
        assert_eq!(
            convert_double("-0").map(f64::to_bits),
            Some((-0.0f64).to_bits())
        );
        assert_eq!(convert_double("Infinity"), Some(f64::INFINITY));
        assert_eq!(convert_double("+Infinity"), Some(f64::INFINITY));
        assert_eq!(convert_double("-infinity"), Some(f64::NEG_INFINITY));
        assert_eq!(convert_double("1e400"), Some(f64::INFINITY));
        assert!(convert_double("nan").unwrap().is_nan());
        assert!(convert_double("-NaN").unwrap().is_nan());
        let bad = [
            "&h2.5", "&h25", "&H25", "1,000.5", "0x10", "1e", ".", "\u{221e}", "inf", "1e+",
            "\u{0}2.5", "NaN\0", "(2)", "2-", "\u{a4}2", "",
        ];
        for text in bad {
            assert_eq!(convert_double(text), None, "{text:?}");
        }
    }

    #[test]
    fn json_configuration_parser() {
        let data = parse_json_configuration(
            "// c\n{\"a\": {\"b\": 1, \"c\": [true, null, \"x\"]}, /*d*/ \"e\": {}, \"f\": 1e3,}",
        )
        .unwrap();
        let entries: Vec<(&str, Option<&str>)> = data
            .entries()
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_deref()))
            .collect();
        assert_eq!(
            entries,
            vec![
                ("a:b", Some("1")),
                ("a:c:0", Some("True")),
                ("a:c:1", Some("")),
                ("a:c:2", Some("x")),
                ("e", None),
                ("f", Some("1e3")),
            ]
        );
        let format = |text: &str| {
            matches!(
                parse_json_configuration(text),
                Err(JsonConfigError::Format(_))
            )
        };
        assert!(format("{\"MaxTicks\": 1, \"maxTicks\": 2}"));
        assert!(format("{\"a\": {}, \"a\": 1}"));
        assert!(!format("{\"a\": 1, \"a\": {}}"));
        assert!(format("{\"a:b\": 1, \"a\": {\"b\": 2}}"));
        assert!(format("{\"a\"/*x*/: 1}"));
        assert!(!format("{\"a\":/*x*/1/*y*/,/*z*/}"));
        assert!(format("[1]"));
        assert!(format(""));
        assert!(format("{,}"));
        assert!(format("{\"x\": [,]}"));
        assert!(format("{\"a\": 012}"));
        assert!(format("{\"a\": 2.}"));
        assert!(format("{\"a\": 1} x"));
        assert!(format("{\"a\": 1} /* x"));
        assert!(format("{\"a\": \"\t\"}"));
        assert!(format("{\u{b}\"a\": 1}"));
        let deep = |n: usize| format!("{{\"x\":{}1{}}}", "[".repeat(n - 1), "]".repeat(n - 1));
        assert!(!format(&deep(64)));
        assert!(format(&deep(65)));
        assert!(matches!(
            parse_json_configuration("{\"a\": \"\\ud800\"}"),
            Err(JsonConfigError::InvalidOperation(_))
        ));
        assert!(matches!(
            parse_json_configuration("{\"\\udc00\": 1}"),
            Err(JsonConfigError::InvalidOperation(_))
        ));
    }

    #[test]
    fn introsort_matches_a_correct_sort_on_distinct_keys() {
        let mut rng = 12345u64;
        for n in 0..200usize {
            let mut keys: Vec<i32> = (0..n as i32).collect();
            for k in (1..keys.len()).rev() {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                keys.swap(k, (rng >> 33) as usize % (k + 1));
            }
            dotnet_list_sort(&mut keys, &|a: &i32, b: &i32| a - b);
            assert!(keys.windows(2).all(|w| w[0] < w[1]), "n = {n}");
        }
    }

    #[test]
    fn as_enumerable_visits_in_reverse_key_order() {
        let data = parse_json_configuration("{\"b\": {\"y\": 1, \"x\": 2}, \"a\": 3}").unwrap();
        let pairs = as_enumerable(&data, None);
        let keys: Vec<&str> = pairs.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, vec!["b", "b:y", "b:x", "a"]);
    }
}
