use std::collections::{BTreeMap, HashMap};

pub struct PreprocessOutput {
    pub source: String,
    pub defines: HashMap<String, String>,
    pub is_glsl3: bool,
    pub unrolled_loops: u32,
    pub warnings: Vec<String>,
}

/// Strip `//` and `/* ... */` comments while preserving newlines.
pub fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;
    while i < len {
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < len {
                i += 2;
            }
            out.push(' ');
        } else {
            // Copy UTF-8 character safely
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Join backslash-continued lines (standard GLSL preprocessor phase 2).
fn join_line_continuations(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut chars = src.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if chars.peek() == Some(&'\r') {
                chars.next();
                if chars.peek() == Some(&'\n') {
                    chars.next();
                    continue;
                }
            } else if chars.peek() == Some(&'\n') {
                chars.next();
                continue;
            }
        }
        out.push(c);
    }
    out
}

#[derive(Clone, Copy)]
struct CondFrame {
    parent_active: bool,
    branch_active: bool,
    any_taken: bool,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Evaluate a preprocessor `#if` / `#elif` integer constant expression.
pub fn eval_pp_expr(expr: &str, defines: &HashMap<String, String>) -> i64 {
    let expanded = expand_pp_cond_macros(expr, defines, 0);
    let tokens = tokenize_pp_expr(&expanded);
    let mut pos = 0;
    parse_or(&tokens, &mut pos)
}

fn expand_pp_cond_macros(expr: &str, defines: &HashMap<String, String>, depth: usize) -> String {
    if depth > 12 {
        return expr.to_string();
    }
    let bytes = expr.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;
    while i < len {
        if is_ident_start(bytes[i]) {
            let start = i;
            while i < len && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &expr[start..i];
            if ident == "defined" {
                // Consume `defined(NAME)` or `defined NAME`
                let mut j = i;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let has_paren = j < len && bytes[j] == b'(';
                if has_paren {
                    j += 1;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                }
                let nstart = j;
                while j < len && is_ident_cont(bytes[j]) {
                    j += 1;
                }
                let name = &expr[nstart..j];
                if has_paren {
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && bytes[j] == b')' {
                        j += 1;
                    }
                }
                i = j;
                out.push(if defines.contains_key(name) { '1' } else { '0' });
            } else if let Some(val) = defines.get(ident) {
                let replacement = if val.trim().is_empty() { "1" } else { val.trim() };
                if replacement == ident {
                    out.push_str(replacement);
                } else {
                    out.push('(');
                    out.push_str(&expand_pp_cond_macros(replacement, defines, depth + 1));
                    out.push(')');
                }
            } else if ident == "true" {
                out.push('1');
            } else if ident == "false" {
                out.push('0');
            } else {
                // Unknown identifiers evaluate to 0 per GLSL preprocessor spec
                out.push('0');
            }
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
enum PpTok {
    Num(i64),
    Op(&'static str),
    LParen,
    RParen,
}

fn tokenize_pp_expr(s: &str) -> Vec<PpTok> {
    let b = s.as_bytes();
    let len = b.len();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < len {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i].is_ascii_digit() {
            let start = i;
            if b[i] == b'0' && i + 1 < len && (b[i + 1] == b'x' || b[i + 1] == b'X') {
                i += 2;
                while i < len && b[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let val = i64::from_str_radix(&s[start + 2..i], 16).unwrap_or(0);
                // skip u/U suffix
                if i < len && (b[i] == b'u' || b[i] == b'U') {
                    i += 1;
                }
                toks.push(PpTok::Num(val));
            } else {
                while i < len && b[i].is_ascii_digit() {
                    i += 1;
                }
                let val = s[start..i].parse::<i64>().unwrap_or(0);
                if i < len && (b[i] == b'u' || b[i] == b'U') {
                    i += 1;
                }
                toks.push(PpTok::Num(val));
            }
            continue;
        }
        if i + 1 < len {
            let two = &s[i..i + 2];
            let matched = match two {
                "||" => Some("||"),
                "&&" => Some("&&"),
                "==" => Some("=="),
                "!=" => Some("!="),
                "<=" => Some("<="),
                ">=" => Some(">="),
                "<<" => Some("<<"),
                ">>" => Some(">>"),
                _ => None,
            };
            if let Some(op) = matched {
                toks.push(PpTok::Op(op));
                i += 2;
                continue;
            }
        }
        match b[i] {
            b'(' => toks.push(PpTok::LParen),
            b')' => toks.push(PpTok::RParen),
            b'!' => toks.push(PpTok::Op("!")),
            b'~' => toks.push(PpTok::Op("~")),
            b'+' => toks.push(PpTok::Op("+")),
            b'-' => toks.push(PpTok::Op("-")),
            b'*' => toks.push(PpTok::Op("*")),
            b'/' => toks.push(PpTok::Op("/")),
            b'%' => toks.push(PpTok::Op("%")),
            b'<' => toks.push(PpTok::Op("<")),
            b'>' => toks.push(PpTok::Op(">")),
            b'&' => toks.push(PpTok::Op("&")),
            b'|' => toks.push(PpTok::Op("|")),
            b'^' => toks.push(PpTok::Op("^")),
            _ => {}
        }
        i += 1;
    }
    toks
}

fn parse_or(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_and(t, p);
    while t.get(*p) == Some(&PpTok::Op("||")) {
        *p += 1;
        let r = parse_and(t, p);
        v = if v != 0 || r != 0 { 1 } else { 0 };
    }
    v
}

fn parse_and(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_bitor(t, p);
    while t.get(*p) == Some(&PpTok::Op("&&")) {
        *p += 1;
        let r = parse_bitor(t, p);
        v = if v != 0 && r != 0 { 1 } else { 0 };
    }
    v
}

fn parse_bitor(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_bitxor(t, p);
    while t.get(*p) == Some(&PpTok::Op("|")) {
        *p += 1;
        v |= parse_bitxor(t, p);
    }
    v
}

fn parse_bitxor(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_bitand(t, p);
    while t.get(*p) == Some(&PpTok::Op("^")) {
        *p += 1;
        v ^= parse_bitand(t, p);
    }
    v
}

fn parse_bitand(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_eq(t, p);
    while t.get(*p) == Some(&PpTok::Op("&")) {
        *p += 1;
        v &= parse_eq(t, p);
    }
    v
}

fn parse_eq(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_rel(t, p);
    loop {
        match t.get(*p) {
            Some(PpTok::Op("==")) => {
                *p += 1;
                let r = parse_rel(t, p);
                v = if v == r { 1 } else { 0 };
            }
            Some(PpTok::Op("!=")) => {
                *p += 1;
                let r = parse_rel(t, p);
                v = if v != r { 1 } else { 0 };
            }
            _ => break,
        }
    }
    v
}

fn parse_rel(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_shift(t, p);
    loop {
        match t.get(*p) {
            Some(PpTok::Op("<")) => {
                *p += 1;
                let r = parse_shift(t, p);
                v = if v < r { 1 } else { 0 };
            }
            Some(PpTok::Op("<=")) => {
                *p += 1;
                let r = parse_shift(t, p);
                v = if v <= r { 1 } else { 0 };
            }
            Some(PpTok::Op(">")) => {
                *p += 1;
                let r = parse_shift(t, p);
                v = if v > r { 1 } else { 0 };
            }
            Some(PpTok::Op(">=")) => {
                *p += 1;
                let r = parse_shift(t, p);
                v = if v >= r { 1 } else { 0 };
            }
            _ => break,
        }
    }
    v
}

fn parse_shift(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_add(t, p);
    loop {
        match t.get(*p) {
            Some(PpTok::Op("<<")) => {
                *p += 1;
                let r = parse_add(t, p);
                v = v.wrapping_shl((r & 63) as u32);
            }
            Some(PpTok::Op(">>")) => {
                *p += 1;
                let r = parse_add(t, p);
                v = v.wrapping_shr((r & 63) as u32);
            }
            _ => break,
        }
    }
    v
}

fn parse_add(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_mul(t, p);
    loop {
        match t.get(*p) {
            Some(PpTok::Op("+")) => {
                *p += 1;
                v = v.wrapping_add(parse_mul(t, p));
            }
            Some(PpTok::Op("-")) => {
                *p += 1;
                v = v.wrapping_sub(parse_mul(t, p));
            }
            _ => break,
        }
    }
    v
}

fn parse_mul(t: &[PpTok], p: &mut usize) -> i64 {
    let mut v = parse_unary(t, p);
    loop {
        match t.get(*p) {
            Some(PpTok::Op("*")) => {
                *p += 1;
                v = v.wrapping_mul(parse_unary(t, p));
            }
            Some(PpTok::Op("/")) => {
                *p += 1;
                let r = parse_unary(t, p);
                v = if r != 0 { v / r } else { 0 };
            }
            Some(PpTok::Op("%")) => {
                *p += 1;
                let r = parse_unary(t, p);
                v = if r != 0 { v % r } else { 0 };
            }
            _ => break,
        }
    }
    v
}

fn parse_unary(t: &[PpTok], p: &mut usize) -> i64 {
    match t.get(*p) {
        Some(PpTok::Op("!")) => {
            *p += 1;
            if parse_unary(t, p) == 0 { 1 } else { 0 }
        }
        Some(PpTok::Op("~")) => {
            *p += 1;
            !parse_unary(t, p)
        }
        Some(PpTok::Op("-")) => {
            *p += 1;
            parse_unary(t, p).wrapping_neg()
        }
        Some(PpTok::Op("+")) => {
            *p += 1;
            parse_unary(t, p)
        }
        _ => parse_primary(t, p),
    }
}

fn parse_primary(t: &[PpTok], p: &mut usize) -> i64 {
    match t.get(*p) {
        Some(PpTok::Num(n)) => {
            *p += 1;
            *n
        }
        Some(PpTok::LParen) => {
            *p += 1;
            let v = parse_or(t, p);
            if t.get(*p) == Some(&PpTok::RParen) {
                *p += 1;
            }
            v
        }
        _ => 0,
    }
}

/// Preprocess a GLSL shader:
/// 1. Strip comments + join line continuations
/// 2. Evaluate `#ifdef`/`#ifndef`/`#if`/`#elif`/`#else`/`#endif`, `#define`, `#undef`
/// 3. Expand `#include <chunk_name>` recursively (only in active branches)
/// 4. Unroll `#pragma unroll_loop_start` ... `#pragma unroll_loop_end` loops
pub fn preprocess_glsl(
    src: &str,
    explicit_version: Option<&str>,
    user_defines: &BTreeMap<String, serde_json::Value>,
    chunks: &BTreeMap<String, String>,
) -> PreprocessOutput {
    let mut defines: HashMap<String, String> = HashMap::new();
    let mut active_define_lines: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut is_glsl3 = explicit_version
        .map(|v| {
            let vl = v.to_ascii_lowercase();
            vl.contains("300") || vl.contains("glsl3") || vl.contains("450")
        })
        .unwrap_or(false);

    // Seed user defines
    for (k, v) in user_defines {
        match v {
            serde_json::Value::Null | serde_json::Value::Bool(false) => {}
            serde_json::Value::Bool(true) => {
                defines.insert(k.clone(), "1".to_string());
                active_define_lines.push(format!("#define {} 1", k));
            }
            serde_json::Value::Number(n) => {
                let s = n.to_string();
                defines.insert(k.clone(), s.clone());
                active_define_lines.push(format!("#define {} {}", k, s));
            }
            serde_json::Value::String(s) => {
                defines.insert(k.clone(), s.clone());
                if s.is_empty() {
                    active_define_lines.push(format!("#define {}", k));
                } else {
                    active_define_lines.push(format!("#define {} {}", k, s));
                }
            }
            other => {
                let s = other.to_string();
                defines.insert(k.clone(), s.clone());
                active_define_lines.push(format!("#define {} {}", k, s));
            }
        }
    }

    let mut out_lines: Vec<String> = active_define_lines;
    let mut cond_stack: Vec<CondFrame> = Vec::new();

    fn process_source(
        raw: &str,
        chunks: &BTreeMap<String, String>,
        defines: &mut HashMap<String, String>,
        cond_stack: &mut Vec<CondFrame>,
        out_lines: &mut Vec<String>,
        is_glsl3: &mut bool,
        warnings: &mut Vec<String>,
        depth: usize,
    ) {
        if depth > 32 {
            warnings.push("Maximum #include recursion depth (32) exceeded".to_string());
            return;
        }
        let cleaned = join_line_continuations(&strip_comments(raw));
        for line in cleaned.lines() {
            let trimmed = line.trim();
            let is_active = cond_stack.last().map(|f| f.branch_active).unwrap_or(true);

            if let Some(rest) = trimmed.strip_prefix('#') {
                let rest = rest.trim_start();
                // Extract directive keyword
                let kw_end = rest
                    .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .unwrap_or(rest.len());
                let kw = &rest[..kw_end];
                let arg = rest[kw_end..].trim();

                match kw {
                    "ifdef" => {
                        let name = arg.split_whitespace().next().unwrap_or("");
                        let cond = is_active && defines.contains_key(name);
                        cond_stack.push(CondFrame {
                            parent_active: is_active,
                            branch_active: cond,
                            any_taken: cond,
                        });
                        continue;
                    }
                    "ifndef" => {
                        let name = arg.split_whitespace().next().unwrap_or("");
                        let cond = is_active && !defines.contains_key(name);
                        cond_stack.push(CondFrame {
                            parent_active: is_active,
                            branch_active: cond,
                            any_taken: cond,
                        });
                        continue;
                    }
                    "if" => {
                        let cond = is_active && eval_pp_expr(arg, defines) != 0;
                        cond_stack.push(CondFrame {
                            parent_active: is_active,
                            branch_active: cond,
                            any_taken: cond,
                        });
                        continue;
                    }
                    "elif" => {
                        if let Some(frame) = cond_stack.last_mut() {
                            if frame.parent_active && !frame.any_taken {
                                let cond = eval_pp_expr(arg, defines) != 0;
                                frame.branch_active = cond;
                                frame.any_taken = cond;
                            } else {
                                frame.branch_active = false;
                            }
                        }
                        continue;
                    }
                    "else" => {
                        if let Some(frame) = cond_stack.last_mut() {
                            if frame.parent_active && !frame.any_taken {
                                frame.branch_active = true;
                                frame.any_taken = true;
                            } else {
                                frame.branch_active = false;
                            }
                        }
                        continue;
                    }
                    "endif" => {
                        cond_stack.pop();
                        continue;
                    }
                    _ => {}
                }

                if !is_active {
                    continue;
                }

                match kw {
                    "version" => {
                        if arg.contains("300") || arg.contains("450") {
                            *is_glsl3 = true;
                        }
                        // Strip #version; final GLSL 450 header emits `#version 450`
                        continue;
                    }
                    "extension" => {
                        // Strip WebGL 1/2 legacy extensions unsupported/unneeded in Vulkan GLSL 450
                        continue;
                    }
                    "include" => {
                        let chunk_name = arg
                            .trim_start_matches('<')
                            .trim_start_matches('"')
                            .trim_end_matches('>')
                            .trim_end_matches('"')
                            .trim();
                        if let Some(chunk_src) = chunks.get(chunk_name) {
                            out_lines.push(format!("// --- begin include <{}> ---", chunk_name));
                            process_source(
                                chunk_src,
                                chunks,
                                defines,
                                cond_stack,
                                out_lines,
                                is_glsl3,
                                warnings,
                                depth + 1,
                            );
                            out_lines.push(format!("// --- end include <{}> ---", chunk_name));
                        } else {
                            warnings.push(format!("Missing #include <{}>", chunk_name));
                            out_lines.push(format!("// missing include <{}>", chunk_name));
                        }
                        continue;
                    }
                    "define" => {
                        // Parse `#define NAME ...` or `#define NAME(args) ...`
                        let name_end = arg
                            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                            .unwrap_or(arg.len());
                        let name = &arg[..name_end];
                        let after = &arg[name_end..];
                        if !name.is_empty() {
                            if after.starts_with('(') {
                                // Function-like macro: mark defined for `#ifdef` and forward to naga pp-rs
                                defines.insert(name.to_string(), "1".to_string());
                            } else {
                                let val = after.trim();
                                defines.insert(
                                    name.to_string(),
                                    if val.is_empty() { "1".to_string() } else { val.to_string() },
                                );
                            }
                            out_lines.push(line.to_string());
                        }
                        continue;
                    }
                    "undef" => {
                        let name = arg.split_whitespace().next().unwrap_or("");
                        if !name.is_empty() {
                            defines.remove(name);
                            out_lines.push(line.to_string());
                        }
                        continue;
                    }
                    "pragma" => {
                        // Preserve unroll_loop pragmas for the unroll pass below; drop unknown pragmas
                        if arg.starts_with("unroll_loop") {
                            out_lines.push(line.to_string());
                        }
                        continue;
                    }
                    _ => {
                        continue;
                    }
                }
            }

            if !is_active {
                continue;
            }
            out_lines.push(line.to_string());
        }
    }

    process_source(
        src,
        chunks,
        &mut defines,
        &mut cond_stack,
        &mut out_lines,
        &mut is_glsl3,
        &mut warnings,
        0,
    );

    let joined = out_lines.join("\n");
    let (unrolled, unrolled_loops) = unroll_pragma_loops(&joined, &defines, &mut warnings);

    PreprocessOutput {
        source: unrolled,
        defines,
        is_glsl3,
        unrolled_loops,
        warnings,
    }
}

/// Unroll Three.js `#pragma unroll_loop_start` ... `#pragma unroll_loop_end` loops.
fn unroll_pragma_loops(
    src: &str,
    defines: &HashMap<String, String>,
    warnings: &mut Vec<String>,
) -> (String, u32) {
    let mut out = String::with_capacity(src.len());
    let mut count = 0u32;
    let mut rest = src;

    while let Some(start_pos) = rest.find("#pragma unroll_loop_start") {
        out.push_str(&rest[..start_pos]);
        let after_start = &rest[start_pos + "#pragma unroll_loop_start".len()..];
        let Some(end_pos) = after_start.find("#pragma unroll_loop_end") else {
            warnings.push("Unmatched #pragma unroll_loop_start without #pragma unroll_loop_end".to_string());
            out.push_str(after_start);
            return (out, count);
        };
        let block = after_start[..end_pos].trim();
        rest = &after_start[end_pos + "#pragma unroll_loop_end".len()..];

        if let Some(expanded) = expand_single_for_loop(block, defines) {
            out.push_str(&expanded);
            count += 1;
        } else {
            warnings.push("Could not statically unroll #pragma unroll_loop block; keeping original loop".to_string());
            out.push_str(block);
        }
    }
    out.push_str(rest);
    (out, count)
}

fn expand_single_for_loop(block: &str, defines: &HashMap<String, String>) -> Option<String> {
    let for_pos = block.find("for")?;
    let prefix = block[..for_pos].trim();
    let after_for = block[for_pos + 3..].trim_start();
    if !after_for.starts_with('(') {
        return None;
    }
    // Find matching ')'
    let mut depth = 0i32;
    let mut close_paren = None;
    for (idx, ch) in after_for.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close_paren = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_paren = close_paren?;
    let header = &after_for[1..close_paren];
    let after_header = after_for[close_paren + 1..].trim();

    // Extract body inside `{ ... }` or single statement
    let body = if after_header.starts_with('{') {
        let mut bdepth = 0i32;
        let mut close_brace = None;
        for (idx, ch) in after_header.char_indices() {
            match ch {
                '{' => bdepth += 1,
                '}' => {
                    bdepth -= 1;
                    if bdepth == 0 {
                        close_brace = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let close_brace = close_brace?;
        &after_header[1..close_brace]
    } else {
        after_header
    };

    // Parse header: `int i = START ; i < END ; i ++`
    let parts: Vec<&str> = header.split(';').collect();
    if parts.len() != 3 {
        return None;
    }
    let init = parts[0].trim();
    let cond = parts[1].trim();
    let step = parts[2].trim();

    // Parse init: `[int|uint] <var> = <expr>`
    let eq_pos = init.find('=')?;
    let lhs = init[..eq_pos].trim();
    let var_name = lhs.split_whitespace().last()?.trim();
    if var_name.is_empty() {
        return None;
    }
    let start_val = eval_pp_expr(init[eq_pos + 1..].trim(), defines);

    // Parse cond: `<var> <op> <end_expr>`
    let (cmp_op, end_expr) = if let Some(p) = cond.find("<=") {
        ("<=", &cond[p + 2..])
    } else if let Some(p) = cond.find(">=") {
        (">=", &cond[p + 2..])
    } else if let Some(p) = cond.find('<') {
        ("<", &cond[p + 1..])
    } else if let Some(p) = cond.find('>') {
        (">", &cond[p + 1..])
    } else {
        return None;
    };
    let end_val = eval_pp_expr(end_expr.trim(), defines);

    // Parse step: `i++`, `++i`, `i--`, `--i`, `i += k`, `i -= k`
    let step_val: i64 = if step.contains("++") {
        1
    } else if step.contains("--") {
        -1
    } else if let Some(p) = step.find("+=") {
        eval_pp_expr(step[p + 2..].trim(), defines)
    } else if let Some(p) = step.find("-=") {
        -eval_pp_expr(step[p + 2..].trim(), defines)
    } else {
        return None;
    };
    if step_val == 0 {
        return None;
    }

    let mut result = String::new();
    if !prefix.is_empty() {
        result.push_str(prefix);
        result.push('\n');
    }

    let mut cur = start_val;
    let mut iters = 0usize;
    while iters < 256 {
        let keep = match cmp_op {
            "<" => cur < end_val,
            "<=" => cur <= end_val,
            ">" => cur > end_val,
            ">=" => cur >= end_val,
            _ => false,
        };
        if !keep {
            break;
        }
        let val_str = cur.to_string();
        let replaced = replace_loop_var(body, var_name, &val_str);
        result.push_str("{\n");
        result.push_str(&replaced);
        result.push_str("\n}\n");
        cur += step_val;
        iters += 1;
    }
    Some(result)
}

/// Replace `UNROLLED_LOOP_INDEX`, `[ var ]`, and standalone `var` identifier tokens (not member `.var`).
fn replace_loop_var(body: &str, var_name: &str, val_str: &str) -> String {
    let bytes = body.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 32);
    let mut i = 0;
    let mut prev_non_ws: u8 = 0;
    while i < len {
        if is_ident_start(bytes[i]) {
            let start = i;
            while i < len && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &body[start..i];
            if ident == "UNROLLED_LOOP_INDEX" || (ident == var_name && prev_non_ws != b'.') {
                out.push_str(val_str);
            } else {
                out.push_str(ident);
            }
            prev_non_ws = bytes[i - 1];
        } else {
            let ch = body[i..].chars().next().unwrap();
            if !ch.is_ascii_whitespace() {
                prev_non_ws = bytes[i];
            }
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}
