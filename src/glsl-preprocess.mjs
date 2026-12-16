// Pre-Naga GLSL 100 / 300 es compatibility passes for WebGPU 1.0 transpilation:
//  1. Automatic injection of Three.js color-space helpers (`sRGBTransferOETF`, `sRGBTransferEOTF`,
//     `LinearToSRGB`, `SRGBToLinear`) when referenced without `#include <common>`.
//  2. Monomorphization / specialization of GLSL helper functions taking `sampler*` parameters
//     (Naga's GLSL frontend rejects sampler-typed function parameters; WebGPU requires module-scope bindings).

const SAMPLER_TYPE_RE = /^(?:[iu]?sampler(?:1D|2D|3D|Cube|2DArray|1DArray|2DMS|2DMSArray|CubeArray|Buffer)|sampler(?:1D|2D|Cube|2DArray|1DArray|CubeArray)Shadow)$/;

const PARAM_QUALIFIERS = new Set([
  'in', 'out', 'inout', 'const', 'highp', 'mediump', 'lowp',
  'flat', 'smooth', 'noperspective', 'centroid', 'invariant', 'precise',
]);

const NON_RETURN_KEYWORDS = new Set([
  'if', 'else', 'for', 'while', 'do', 'switch', 'case', 'default', 'return',
  'break', 'continue', 'discard', 'struct', 'uniform', 'attribute', 'varying',
  'in', 'out', 'inout', 'layout', 'precision', 'const', 'buffer', 'shared',
]);

const GLSL_IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

const COLORSPACE_HELPERS = {
  sRGBTransferOETF: `vec4 sRGBTransferOETF( vec4 value ) {
  vec3 c = max( value.rgb, vec3( 0.0 ) );
  return vec4( mix( pow( c, vec3( 0.41666 ) ) * 1.055 - vec3( 0.055 ), c * 12.92, vec3( lessThanEqual( c, vec3( 0.0031308 ) ) ) ), value.a );
}`,
  sRGBTransferEOTF: `vec4 sRGBTransferEOTF( vec4 value ) {
  vec3 c = max( value.rgb, vec3( 0.0 ) );
  return vec4( mix( pow( c * 0.9478672986 + vec3( 0.0521327014 ), vec3( 2.4 ) ), c * 0.0773993808, vec3( lessThanEqual( c, vec3( 0.04045 ) ) ) ), value.a );
}`,
  LinearToSRGB: `vec4 LinearToSRGB( vec4 value ) {
  return sRGBTransferOETF( value );
}`,
  SRGBToLinear: `vec4 SRGBToLinear( vec4 value ) {
  return sRGBTransferEOTF( value );
}`,
};

/**
 * Replace `//` and `/* ... *\/` comments with spaces while preserving exact character indices and newlines.
 */
export function maskGlslComments(src) {
  const n = src.length;
  let out = '';
  let last = 0;
  let i = 0;
  while (i < n) {
    const ch = src.charCodeAt(i);
    if (ch === 47 /* / */ && i + 1 < n) {
      const next = src.charCodeAt(i + 1);
      if (next === 47 /* / */) {
        out += src.slice(last, i);
        let j = i + 2;
        while (j < n && src.charCodeAt(j) !== 10 /* \n */) j++;
        out += ' '.repeat(j - i);
        i = j;
        last = i;
        continue;
      }
      if (next === 42 /* * */) {
        out += src.slice(last, i);
        let j = i + 2;
        let pad = '  ';
        while (j < n) {
          if (src.charCodeAt(j) === 42 && j + 1 < n && src.charCodeAt(j + 1) === 47) {
            pad += '  ';
            j += 2;
            break;
          }
          pad += src.charCodeAt(j) === 10 ? '\n' : ' ';
          j++;
        }
        out += pad;
        i = j;
        last = i;
        continue;
      }
    }
    i++;
  }
  if (last === 0) return src;
  return out + src.slice(last);
}

function isIdentChar(code) {
  return (code >= 65 && code <= 90)
    || (code >= 97 && code <= 122)
    || (code >= 48 && code <= 57)
    || code === 95;
}

function isIdentStart(code) {
  return (code >= 65 && code <= 90)
    || (code >= 97 && code <= 122)
    || code === 95;
}

function findInsertionOffsetAfterPreamble(src) {
  const masked = maskGlslComments(src);
  const n = masked.length;
  let i = 0;
  while (i < n) {
    // Skip whitespace
    while (i < n && /\s/.test(masked[i])) i++;
    if (i >= n) break;
    // Skip leading `#version` / `#extension` lines
    if (masked[i] === '#') {
      const rest = masked.slice(i);
      const m = rest.match(/^#\s*(?:version|extension)\b[^\n]*(?:\n|$)/);
      if (m) {
        i += m[0].length;
        continue;
      }
      break;
    }
    // Skip leading `precision ...;` declarations
    const rest = masked.slice(i);
    const pm = rest.match(/^precision\s+(?:highp|mediump|lowp)\s+[A-Za-z_][A-Za-z0-9_]*\s*;\s*/);
    if (pm) {
      i += pm[0].length;
      continue;
    }
    break;
  }
  return i;
}

function collectTransitiveChunkSource(src, chunks) {
  if (!chunks || typeof chunks !== 'object' || src.indexOf('#include') === -1) return '';
  const includeRe = /#include\s+<([^>\s]+)>/g;
  const seen = new Set();
  const queue = [];
  const scan = (text) => {
    if (!text || text.indexOf('#include') === -1) return;
    includeRe.lastIndex = 0;
    let m;
    while ((m = includeRe.exec(text)) !== null) {
      const name = m[1];
      if (!seen.has(name) && Object.hasOwn(chunks, name)) {
        seen.add(name);
        queue.push(name);
      }
    }
  };
  scan(src);
  let out = '';
  for (let qi = 0; qi < queue.length; qi++) {
    const body = String(chunks[queue[qi]] ?? '');
    out += '\n' + body;
    scan(body);
  }
  return out;
}

/**
 * Automatically inject Three.js color-space transfer helpers (`sRGBTransferOETF`, `sRGBTransferEOTF`,
 * `LinearToSRGB`, `SRGBToLinear`) when called in a shader that neither defines them nor includes
 * a chunk (e.g. `#include <common>`) that defines them.
 */
export function injectMissingColorSpaceHelpers(glsl, chunks = null) {
  if (!glsl || typeof glsl !== 'string') return glsl;
  if (
    glsl.indexOf('sRGBTransferOETF') === -1
    && glsl.indexOf('sRGBTransferEOTF') === -1
    && glsl.indexOf('LinearToSRGB') === -1
    && glsl.indexOf('SRGBToLinear') === -1
  ) {
    return glsl;
  }

  const masked = maskGlslComments(glsl);
  const includedText = chunks ? maskGlslComments(collectTransitiveChunkSource(masked, chunks)) : '';
  const combined = includedText ? `${masked}\n${includedText}` : masked;

  const isDefined = (name) => new RegExp(`\\bvec4\\s+${name}\\s*\\(`).test(combined);
  const isCalled = (name) => new RegExp(`(?<![A-Za-z0-9_.])\\b${name}\\s*\\(`).test(masked);

  const needLinearToSRGB = isCalled('LinearToSRGB') && !isDefined('LinearToSRGB');
  const needSRGBToLinear = isCalled('SRGBToLinear') && !isDefined('SRGBToLinear');
  const needOETF = (isCalled('sRGBTransferOETF') || needLinearToSRGB) && !isDefined('sRGBTransferOETF');
  const needEOTF = (isCalled('sRGBTransferEOTF') || needSRGBToLinear) && !isDefined('sRGBTransferEOTF');

  if (!needOETF && !needEOTF && !needLinearToSRGB && !needSRGBToLinear) {
    return glsl;
  }

  const parts = [];
  if (needOETF) parts.push(COLORSPACE_HELPERS.sRGBTransferOETF);
  if (needEOTF) parts.push(COLORSPACE_HELPERS.sRGBTransferEOTF);
  if (needLinearToSRGB) parts.push(COLORSPACE_HELPERS.LinearToSRGB);
  if (needSRGBToLinear) parts.push(COLORSPACE_HELPERS.SRGBToLinear);

  const insertAt = findInsertionOffsetAfterPreamble(glsl);
  const injected = `${parts.join('\n')}\n`;
  return glsl.slice(0, insertAt) + injected + glsl.slice(insertAt);
}

function findMatchingClose(masked, openIdx, openChar, closeChar) {
  let depth = 0;
  for (let i = openIdx; i < masked.length; i++) {
    const c = masked[i];
    if (c === openChar) depth++;
    else if (c === closeChar) {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function splitTopLevelCommas(text) {
  const out = [];
  let depthParen = 0;
  let depthBracket = 0;
  let depthBrace = 0;
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '(') depthParen++;
    else if (c === ')') depthParen--;
    else if (c === '[') depthBracket++;
    else if (c === ']') depthBracket--;
    else if (c === '{') depthBrace++;
    else if (c === '}') depthBrace--;
    else if (c === ',' && depthParen === 0 && depthBracket === 0 && depthBrace === 0) {
      out.push(text.slice(start, i));
      start = i + 1;
    }
  }
  const tail = text.slice(start);
  if (out.length > 0 || tail.trim().length > 0) out.push(tail);
  return out;
}

function parseParameterList(rawParams) {
  const trimmed = rawParams.trim();
  if (!trimmed || trimmed === 'void') return [];
  const parts = splitTopLevelCommas(rawParams);
  const params = [];
  for (let i = 0; i < parts.length; i++) {
    const raw = parts[i].trim();
    if (!raw) return null;
    const tokens = raw.split(/\s+/);
    let ti = 0;
    while (ti < tokens.length && PARAM_QUALIFIERS.has(tokens[ti])) ti++;
    const typeTok = tokens[ti] ?? '';
    const isSampler = SAMPLER_TYPE_RE.test(typeTok);
    let name = '';
    if (ti + 1 < tokens.length) {
      name = tokens[ti + 1].replace(/\[.*$/, '');
    }
    params.push({ raw, type: typeTok, name, isSampler });
  }
  return params;
}

function parseSamplerParamFunctions(src, masked) {
  const defs = [];
  const protos = [];
  const n = masked.length;
  let braceDepth = 0;
  let i = 0;

  while (i < n) {
    const ch = masked[i];
    if (ch === '{') {
      braceDepth++;
      i++;
      continue;
    }
    if (ch === '}') {
      braceDepth = Math.max(0, braceDepth - 1);
      i++;
      continue;
    }
    if (braceDepth !== 0) {
      i++;
      continue;
    }
    // Skip preprocessor lines at top level
    if (ch === '#') {
      while (i < n && masked[i] !== '\n') i++;
      continue;
    }
    if (!isIdentStart(masked.charCodeAt(i))) {
      i++;
      continue;
    }

    const start = i;
    // Read first token (optional precision qualifier or return type)
    let j = i;
    while (j < n && isIdentChar(masked.charCodeAt(j))) j++;
    let tok1 = masked.slice(i, j);
    if (NON_RETURN_KEYWORDS.has(tok1)) {
      i = j;
      continue;
    }

    // Allow optional leading precision qualifier (`highp vec4 fn(...)`)
    let k = j;
    while (k < n && /\s/.test(masked[k])) k++;
    let retTypeEnd = j;
    if (tok1 === 'highp' || tok1 === 'mediump' || tok1 === 'lowp') {
      if (k >= n || !isIdentStart(masked.charCodeAt(k))) {
        i = j;
        continue;
      }
      let k2 = k;
      while (k2 < n && isIdentChar(masked.charCodeAt(k2))) k2++;
      const tok2 = masked.slice(k, k2);
      if (NON_RETURN_KEYWORDS.has(tok2)) {
        i = k2;
        continue;
      }
      retTypeEnd = k2;
      k = k2;
      while (k < n && /\s/.test(masked[k])) k++;
    }

    // Read function name
    if (k >= n || !isIdentStart(masked.charCodeAt(k))) {
      i = j;
      continue;
    }
    const nameStart = k;
    let nameEnd = k;
    while (nameEnd < n && isIdentChar(masked.charCodeAt(nameEnd))) nameEnd++;
    const fnName = masked.slice(nameStart, nameEnd);
    if (NON_RETURN_KEYWORDS.has(fnName)) {
      i = nameEnd;
      continue;
    }

    let pOpen = nameEnd;
    while (pOpen < n && /\s/.test(masked[pOpen])) pOpen++;
    if (pOpen >= n || masked[pOpen] !== '(') {
      i = nameEnd;
      continue;
    }

    const pClose = findMatchingClose(masked, pOpen, '(', ')');
    if (pClose < 0) {
      i = pOpen + 1;
      continue;
    }

    let afterParen = pClose + 1;
    while (afterParen < n && /\s/.test(masked[afterParen])) afterParen++;
    const follower = masked[afterParen];
    if (follower !== '{' && follower !== ';') {
      i = pClose + 1;
      continue;
    }

    const params = parseParameterList(masked.slice(pOpen + 1, pClose));
    const samplerIndices = [];
    if (params) {
      for (let pi = 0; pi < params.length; pi++) {
        if (params[pi].isSampler) samplerIndices.push(pi);
      }
    }

    if (follower === ';') {
      if (samplerIndices.length > 0) {
        protos.push({ name: fnName, paramCount: params.length, start, end: afterParen + 1 });
      }
      i = afterParen + 1;
      continue;
    }

    // Function definition `{ ... }`
    const bodyClose = findMatchingClose(masked, afterParen, '{', '}');
    if (bodyClose < 0) {
      i = afterParen + 1;
      continue;
    }
    if (samplerIndices.length > 0) {
      defs.push({
        name: fnName,
        retType: src.slice(start, retTypeEnd).trim(),
        params,
        samplerIndices,
        body: src.slice(afterParen + 1, bodyClose),
        start,
        end: bodyClose + 1,
      });
    }
    i = bodyClose + 1;
  }

  return { defs, protos };
}

/**
 * Replace identifier occurrences in `body` (outside comments and not preceded by `.`).
 */
function substituteIdentifiersInBody(body, replacements) {
  const masked = maskGlslComments(body);
  const n = masked.length;
  let out = '';
  let last = 0;
  let i = 0;
  while (i < n) {
    if (isIdentStart(masked.charCodeAt(i))) {
      let j = i + 1;
      while (j < n && isIdentChar(masked.charCodeAt(j))) j++;
      const ident = masked.slice(i, j);
      if (replacements.has(ident)) {
        // Ensure not preceded by `.` (member / swizzle access)
        let prev = i - 1;
        while (prev >= 0 && /\s/.test(masked[prev])) prev--;
        if (prev < 0 || masked[prev] !== '.') {
          out += body.slice(last, i) + replacements.get(ident);
          last = j;
        }
      }
      i = j;
      continue;
    }
    i++;
  }
  return last === 0 ? body : out + body.slice(last);
}

function makeSpecializedName(fnName, samplerArgs) {
  const suffix = samplerArgs.map((s) => s.replace(/[^A-Za-z0-9_]/g, '_')).join('_');
  return `__g4_spec_${fnName}_${suffix}`;
}

/**
 * Rewrite all call sites in `segment` to sampler-parameter functions whose sampler arguments are
 * concrete uniform identifiers, recording every needed specialization into `def.specializations`.
 */
function rewriteCallsInSegment(segment, defsByName, blockedSamplerNames = null, skipRanges = null) {
  const masked = maskGlslComments(segment);
  const n = masked.length;
  let out = '';
  let last = 0;
  let changed = false;
  let i = 0;

  const isSkipped = (pos) => {
    if (!skipRanges) return false;
    for (let r = 0; r < skipRanges.length; r++) {
      if (pos >= skipRanges[r].start && pos < skipRanges[r].end) return true;
    }
    return false;
  };

  while (i < n) {
    if (skipRanges) {
      let jumped = false;
      for (let r = 0; r < skipRanges.length; r++) {
        if (i >= skipRanges[r].start && i < skipRanges[r].end) {
          i = skipRanges[r].end;
          jumped = true;
          break;
        }
      }
      if (jumped) continue;
    }

    if (!isIdentStart(masked.charCodeAt(i))) {
      i++;
      continue;
    }
    let j = i + 1;
    while (j < n && isIdentChar(masked.charCodeAt(j))) j++;
    const ident = masked.slice(i, j);
    const overloads = defsByName.get(ident);
    if (!overloads) {
      i = j;
      continue;
    }

    // Must not be a member access `.fn(`
    let prev = i - 1;
    while (prev >= 0 && /\s/.test(masked[prev])) prev--;
    if (prev >= 0 && masked[prev] === '.') {
      i = j;
      continue;
    }

    let pOpen = j;
    while (pOpen < n && /\s/.test(masked[pOpen])) pOpen++;
    if (pOpen >= n || masked[pOpen] !== '(') {
      i = j;
      continue;
    }

    const pClose = findMatchingClose(masked, pOpen, '(', ')');
    if (pClose < 0) {
      i = pOpen + 1;
      continue;
    }

    // Skip function declarations/definitions (`retType fn(...) {` or `;`)
    let after = pClose + 1;
    while (after < n && /\s/.test(masked[after])) after++;
    if (after < n && masked[after] === '{') {
      i = j;
      continue;
    }

    const rawArgsText = segment.slice(pOpen + 1, pClose);
    const rawArgs = splitTopLevelCommas(rawArgsText);
    const def = overloads.find((d) => d.params.length === rawArgs.length);
    if (!def) {
      i = j;
      continue;
    }

    // Recursively rewrite any nested calls inside argument expressions first
    const rewrittenArgs = rawArgs.map((arg) => {
      const inner = rewriteCallsInSegment(arg, defsByName, blockedSamplerNames, null);
      if (inner.changed) changed = true;
      return inner.text;
    });

    const samplerArgs = [];
    let allConcrete = true;
    for (let si = 0; si < def.samplerIndices.length; si++) {
      const argIdx = def.samplerIndices[si];
      const argIdent = rewrittenArgs[argIdx].trim();
      if (!GLSL_IDENT_RE.test(argIdent) || (blockedSamplerNames && blockedSamplerNames.has(argIdent))) {
        allConcrete = false;
        break;
      }
      samplerArgs.push(argIdent);
    }

    if (!allConcrete || isSkipped(i)) {
      // Still preserve any nested rewrites in arguments
      const joined = rewrittenArgs.join(',');
      if (joined !== rawArgsText) {
        out += segment.slice(last, pOpen + 1) + joined + segment.slice(pClose, pClose + 1);
        last = pClose + 1;
      }
      i = pClose + 1;
      continue;
    }

    const specKey = samplerArgs.join('|');
    let spec = def.specializations.get(specKey);
    if (!spec) {
      const specName = makeSpecializedName(def.name, samplerArgs);
      const nonSamplerParams = [];
      const repl = new Map();
      let sCursor = 0;
      for (let pi = 0; pi < def.params.length; pi++) {
        if (def.params[pi].isSampler) {
          if (def.params[pi].name) repl.set(def.params[pi].name, samplerArgs[sCursor]);
          sCursor++;
        } else {
          nonSamplerParams.push(def.params[pi].raw);
        }
      }
      const specBody = substituteIdentifiersInBody(def.body, repl);
      spec = {
        name: specName,
        retType: def.retType,
        paramSig: nonSamplerParams.join(', '),
        body: specBody,
      };
      def.specializations.set(specKey, spec);
    }

    const callArgs = [];
    for (let ai = 0; ai < rewrittenArgs.length; ai++) {
      if (!def.params[ai].isSampler) callArgs.push(rewrittenArgs[ai].trim());
    }
    out += segment.slice(last, i) + `${spec.name}(${callArgs.join(', ')})`;
    last = pClose + 1;
    i = pClose + 1;
    changed = true;
  }

  return {
    text: last === 0 ? segment : out + segment.slice(last),
    changed,
  };
}

/**
 * Monomorphize / specialize all GLSL helper functions taking `sampler*` parameters into concrete
 * per-uniform functions before sending GLSL to Rust Naga.
 * Handles multiple call sites with different sampler uniforms, multiple sampler parameters,
 * chained sampler helpers (`A(sampler2D)` calling `B(sampler2D)`), nested calls, and comments.
 */
export function specializeSamplerParamFunctions(glsl) {
  if (!glsl || typeof glsl !== 'string') return glsl;
  if (glsl.indexOf('sampler') === -1) return glsl;

  const masked = maskGlslComments(glsl);
  const { defs, protos } = parseSamplerParamFunctions(glsl, masked);
  if (defs.length === 0 && protos.length === 0) return glsl;

  const defsByName = new Map();
  for (let i = 0; i < defs.length; i++) {
    defs[i].specializations = new Map();
    const list = defsByName.get(defs[i].name);
    if (list) list.push(defs[i]);
    else defsByName.set(defs[i].name, [defs[i]]);
  }

  // Regions belonging to original unspecialized definitions/prototypes are skipped during call-site rewriting
  const skipRanges = [
    ...defs.map((d) => ({ start: d.start, end: d.end })),
    ...protos.map((p) => ({ start: p.start, end: p.end })),
  ].sort((a, b) => a.start - b.start);

  // 1. Rewrite all call sites outside the unspecialized sampler-param function definitions
  let rewrittenOutside = glsl;
  const outsideRes = rewriteCallsInSegment(rewrittenOutside, defsByName, null, skipRanges);
  rewrittenOutside = outsideRes.text;

  // 2. Fixed-point pass over generated specialized bodies (resolves chained helpers A(sampler2D) -> B(sampler2D)!)
  for (let pass = 0; pass < 8; pass++) {
    let anyChanged = false;
    for (let i = 0; i < defs.length; i++) {
      for (const spec of defs[i].specializations.values()) {
        const res = rewriteCallsInSegment(spec.body, defsByName, null, null);
        if (res.changed) {
          spec.body = res.text;
          anyChanged = true;
        }
      }
    }
    if (!anyChanged) break;
  }

  // 3. Re-locate exact spans of the original unspecialized definitions & prototypes in `rewrittenOutside`
  //    and replace each original definition IN PLACE with its specialized variants (preserving GLSL order!).
  const finalMasked = maskGlslComments(rewrittenOutside);
  const { defs: finalDefs, protos: finalProtos } = parseSamplerParamFunctions(rewrittenOutside, finalMasked);

  const edits = [];
  for (let i = 0; i < finalProtos.length; i++) {
    const fp = finalProtos[i];
    const matchingDefs = defsByName.get(fp.name) ?? [];
    const protoSpecs = [];
    for (let di = 0; di < matchingDefs.length; di++) {
      if (matchingDefs[di].params.length !== fp.paramCount) continue;
      for (const s of matchingDefs[di].specializations.values()) {
        protoSpecs.push(`${s.retType} ${s.name}(${s.paramSig});`);
      }
    }
    edits.push({ start: fp.start, end: fp.end, replacement: protoSpecs.join('\n') });
  }
  for (let i = 0; i < finalDefs.length; i++) {
    const fd = finalDefs[i];
    const orig = defs[i];
    const specs = orig ? Array.from(orig.specializations.values()) : [];
    const replacement = specs
      .map((s) => `${s.retType} ${s.name}(${s.paramSig}){${s.body}}`)
      .join('\n');
    edits.push({ start: fd.start, end: fd.end, replacement });
  }

  edits.sort((a, b) => a.start - b.start);
  let out = '';
  let cursor = 0;
  for (let i = 0; i < edits.length; i++) {
    const e = edits[i];
    if (e.start < cursor) continue;
    out += rewrittenOutside.slice(cursor, e.start) + e.replacement;
    cursor = e.end;
  }
  out += rewrittenOutside.slice(cursor);
  return out;
}

/**
 * Run all pre-Naga GLSL compatibility transforms cleanly on a single stage source.
 */
export function preprocessGlslForNaga(glsl, chunks = null) {
  if (!glsl || typeof glsl !== 'string') return glsl;
  let out = specializeSamplerParamFunctions(glsl);
  out = injectMissingColorSpaceHelpers(out, chunks);
  return out;
}
