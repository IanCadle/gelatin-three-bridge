// @gelatin/three-bridge/migrate — Cross-File TypeChecker Symbol Table & Tier Classifier
// Walks every JS/TS source file using ts.TypeChecker to classify every Three.js import,
// constructor, class extension, method call, property access, and TSL node call as tier1/tier2/tier3.

const TIER3_TYPES = new Set([
  'PhysicalLightingModel',
  'LightingModel',
  'EnvironmentNode',
  'AnalyticLightNode',
  'LightingNode',
  'LightsNode',
  'Node',
  'TempNode',
  'ShaderNode',
  'MaterialNode',
  'ContextNode',
]);

const TIER3_SUBCLASS_BASES = new Set([
  ...TIER3_TYPES,
  'ShaderMaterial',
  'RawShaderMaterial',
  'WebGLRenderer',
  'WebGPURenderer',
]);

const TIER3_METHODS = new Set([
  'getContext',
  'getContextAttributes',
  'forceContextLoss',
  'readRenderTargetPixels',
  'readRenderTargetPixelsAsync',
]);

const TIER2_TYPES = new Set([
  'ShaderMaterial',
  'RawShaderMaterial',
  'ShadowMaterial',
  'NodeMaterial',
  'MeshStandardNodeMaterial',
  'MeshPhysicalNodeMaterial',
  'MeshBasicNodeMaterial',
  'MeshLambertNodeMaterial',
  'MeshPhongNodeMaterial',
  'MeshNormalNodeMaterial',
  'MeshMatcapNodeMaterial',
  'MeshToonNodeMaterial',
  'PointsNodeMaterial',
  'SpriteNodeMaterial',
  'LineBasicNodeMaterial',
  'LineDashedNodeMaterial',
  'WebGLRenderTarget',
  'RenderTarget',
  'WebGLCubeRenderTarget',
  'WebGL3DRenderTarget',
  'WebGLArrayRenderTarget',
  'DepthTexture',
  'QuadMesh',
  'FullScreenQuad',
  'EffectComposer',
  'RenderPass',
  'ShaderPass',
  'Pass',
  'UnrealBloomPass',
  'SSAOPass',
  'SSRPass',
  'TAARenderPass',
  'OutputPass',
  'SMAAPass',
  'BokehPass',
  'ClearPass',
  'CopyShader',
  'FXAAShader',
  'WebGPURenderer',
  'PostProcessing',
  'CompressedTexture',
  'CompressedArrayTexture',
  'StorageBufferAttribute',
  'StorageInstancedBufferAttribute',
  'StorageTexture',
]);

const TIER2_METHODS = new Set([
  'setRenderTarget',
  'getRenderTarget',
  'copyFramebufferToTexture',
  'compileAsync',
  'compute',
  'computeAsync',
  'addPass',
]);

const TIER2_PROPERTIES = new Set([
  'onBeforeCompile',
  'customProgramCacheKey',
  'colorNode',
  'roughnessNode',
  'metalnessNode',
  'emissiveNode',
  'aoNode',
  'clearcoatNode',
  'clearcoatRoughnessNode',
  'clearcoatNormalNode',
  'normalNode',
  'positionNode',
  'opacityNode',
  'alphaTestNode',
  'fragmentNode',
  'vertexNode',
  'backdropNode',
  'backdropAlphaNode',
  'outputNode',
  'envNode',
  'lightsNode',
  'castShadowNode',
  'receivedShadowNode',
  'iridescenceNode',
  'sheenNode',
  'transmissionNode',
  'thicknessNode',
  'specularColorNode',
  'specularIntensityNode',
  'depthTexture',
]);

// Strictly Three.js-specific methods safe to infer on untyped JS `any` parameters
// (generic names like `set`, `get`, `add`, `clear`, `copy`, `clone`, `dispose` are intentionally excluded!)
const UNAMBIGUOUS_THREE_METHODS_FOR_ANY = new Map([
  ['setRenderTarget', { receiverType: 'WebGLRenderer', tier: 'tier2' }],
  ['getRenderTarget', { receiverType: 'WebGLRenderer', tier: 'tier2' }],
  ['copyFramebufferToTexture', { receiverType: 'WebGLRenderer', tier: 'tier2' }],
  ['compileAsync', { receiverType: 'WebGPURenderer', tier: 'tier2' }],
  ['readRenderTargetPixels', { receiverType: 'WebGLRenderer', tier: 'tier3' }],
  ['readRenderTargetPixelsAsync', { receiverType: 'WebGLRenderer', tier: 'tier3' }],
  ['getContext', { receiverType: 'WebGLRenderer', tier: 'tier3' }],
  ['getDrawingBufferSize', { receiverType: 'WebGLRenderer', tier: 'tier1' }],
  ['getPixelRatio', { receiverType: 'WebGLRenderer', tier: 'tier1' }],
  ['setPixelRatio', { receiverType: 'WebGLRenderer', tier: 'tier1' }],
  ['getClearColor', { receiverType: 'WebGLRenderer', tier: 'tier1' }],
  ['getClearAlpha', { receiverType: 'WebGLRenderer', tier: 'tier1' }],
  ['setClearColor', { receiverType: 'WebGLRenderer', tier: 'tier1' }],
  ['applyMatrix4', { receiverType: 'Vector3', tier: 'tier1' }],
  ['applyQuaternion', { receiverType: 'Vector3', tier: 'tier1' }],
  ['setFromAxisAngle', { receiverType: 'Quaternion', tier: 'tier1' }],
  ['setFromMatrixPosition', { receiverType: 'Vector3', tier: 'tier1' }],
  ['setFromMatrix4', { receiverType: 'Matrix3', tier: 'tier1' }],
  ['multiplyMatrices', { receiverType: 'Matrix4', tier: 'tier1' }],
  ['transformDirection', { receiverType: 'Vector3', tier: 'tier1' }],
  ['updateWorldMatrix', { receiverType: 'Object3D', tier: 'tier1' }],
  ['updateMatrixWorld', { receiverType: 'Object3D', tier: 'tier1' }],
  ['updateProjectionMatrix', { receiverType: 'Camera', tier: 'tier1' }],
  ['traverseVisible', { receiverType: 'Object3D', tier: 'tier1' }],
  ['computeBoundingSphere', { receiverType: 'BufferGeometry', tier: 'tier1' }],
  ['computeVertexNormals', { receiverType: 'BufferGeometry', tier: 'tier1' }],
  ['addGroup', { receiverType: 'BufferGeometry', tier: 'tier1' }],
  ['clearGroups', { receiverType: 'BufferGeometry', tier: 'tier1' }],
  ['enableAll', { receiverType: 'Layers', tier: 'tier1' }],
  ['disableAll', { receiverType: 'Layers', tier: 'tier1' }],
]);

const TIER_RANK = { none: 0, tier1: 1, tier2: 2, tier3: 3 };

export function maxTier(a, b) {
  return (TIER_RANK[a] ?? 0) >= (TIER_RANK[b] ?? 0) ? a : b;
}

export function classifyThreeModuleSpecifier(specifier) {
  if (!specifier || typeof specifier !== 'string') return null;
  if (specifier === 'three') return 'three-core';
  if (specifier === 'three/webgpu') return 'three-webgpu';
  if (specifier === 'three/tsl') return 'three-tsl';
  if (specifier === 'three/addons' || specifier.startsWith('three/addons/') || specifier.startsWith('three/examples/jsm/')) {
    return 'three-addons';
  }
  if (specifier.startsWith('three/src/')) return 'three-internal';
  if (specifier.startsWith('three/')) return 'three-subpath';
  if (specifier === '@react-three/fiber' || specifier.startsWith('@react-three/fiber/')) return 'r3f';
  if (specifier === '@react-three/drei' || specifier.startsWith('@react-three/drei/')) return 'r3f-drei';
  if (specifier === '@react-three/postprocessing' || specifier.startsWith('@react-three/postprocessing/')) return 'r3f-postprocessing';
  if (specifier === '@react-three/rapier' || specifier.startsWith('@react-three/rapier/')) return 'r3f-rapier';
  if (specifier === 'postprocessing' || specifier.startsWith('postprocessing/') || specifier === 'n8ao' || specifier.startsWith('n8ao/')) {
    return 'postprocessing';
  }
  if (specifier === 'troika-three-text' || specifier.startsWith('troika-three-text/')) return 'troika-three-text';
  if (specifier === 'cannon-es' || specifier.startsWith('cannon-es/')) return 'cannon-es';
  return null;
}

export function classifyThreeSymbol(typeName, opts = {}) {
  const { context = 'type', family = null, methodName = null, propertyName = null, samplerUniformCount = 0 } = opts;

  if (family === 'three-tsl') {
    if (TIER3_TYPES.has(typeName)) return { tier: 'tier3', reason: `tsl_internal_${typeName}` };
    return { tier: 'tier2', reason: 'tsl_node_graph' };
  }

  if (context === 'subclass') {
    if (TIER3_SUBCLASS_BASES.has(typeName)) {
      return { tier: 'tier3', reason: `subclass_${typeName}` };
    }
    if (TIER2_TYPES.has(typeName)) {
      return { tier: 'tier2', reason: `subclass_${typeName}` };
    }
    return { tier: 'tier1', reason: `subclass_${typeName}` };
  }

  if (context === 'method' && methodName) {
    if (TIER3_METHODS.has(methodName)) {
      return { tier: 'tier3', reason: `escape_hatch_${methodName}` };
    }
    if (TIER2_METHODS.has(methodName)) {
      return { tier: 'tier2', reason: `pass_or_gpu_method_${methodName}` };
    }
  }

  if (context === 'property' && propertyName) {
    if (TIER2_PROPERTIES.has(propertyName)) {
      return { tier: 'tier2', reason: `shader_or_node_hook_${propertyName}` };
    }
  }

  if (TIER3_TYPES.has(typeName)) {
    return { tier: 'tier3', reason: `internal_model_${typeName}` };
  }

  if ((typeName === 'ShaderMaterial' || typeName === 'RawShaderMaterial') && samplerUniformCount > 8) {
    return { tier: 'tier3', reason: `coupled_heavy_shader_${samplerUniformCount}_samplers` };
  }

  if (TIER2_TYPES.has(typeName)) {
    return { tier: 'tier2', reason: `shader_or_pass_${typeName}` };
  }

  return { tier: 'tier1', reason: `standard_${typeName || 'three'}` };
}

/**
 * Counts likely sampler/texture uniforms inside a ShaderMaterial / RawShaderMaterial options literal.
 */
function countShaderSamplerUniforms(ts, newExpr) {
  const arg0 = newExpr.arguments?.[0];
  if (!arg0 || !ts.isObjectLiteralExpression(arg0)) return 0;
  let count = 0;
  for (const prop of arg0.properties) {
    if (!ts.isPropertyAssignment(prop)) continue;
    const pname = ts.isIdentifier(prop.name) || ts.isStringLiteral(prop.name) ? prop.name.text : '';
    if (pname === 'fragmentShader' && (ts.isStringLiteral(prop.initializer) || ts.isNoSubstitutionTemplateLiteral(prop.initializer))) {
      let declSamplers = 0;
      for (const m of prop.initializer.text.matchAll(/\buniform\s+(?:highp\s+|mediump\s+|lowp\s+)?(?:i|u)?sampler(?:2D|3D|Cube|2DArray|2DShadow)\s+([^;]+);/g)) {
        declSamplers += m[1].split(',').filter((s) => s.trim().length > 0).length;
      }
      if (declSamplers > 0) count = Math.max(count, declSamplers);
    }
    if (pname === 'uniforms' && ts.isObjectLiteralExpression(prop.initializer)) {
      let texLike = 0;
      for (const uProp of prop.initializer.properties) {
        if (!ts.isPropertyAssignment(uProp)) continue;
        const uName = ts.isIdentifier(uProp.name) || ts.isStringLiteral(uProp.name) ? uProp.name.text : '';
        const initText = uProp.initializer.getText();
        if (
          /^(?:t[A-Z]|u.*(?:Tex|Map|Depth|Shadow|Env|Disp|Slope|Height|Caustic|Refl|Foam|Noise|Normal|Mask))/i.test(uName) ||
          /\.texture\b|\.textures\b|\.depthTexture\b/.test(initText)
        ) {
          texLike++;
        }
      }
      count = Math.max(count, texLike);
    }
  }
  return count;
}

/**
 * Walks a ts.Type (and its union/intersection constituents and base-class chain) to determine
 * whether it originates from `@types/three` (directly or via user subclassing).
 */
export function resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, type, visited = new Set()) {
  if (!type || visited.has(type)) return null;
  visited.add(type);

  // Unpack union / intersection types (e.g., `RenderTarget | null` or `Vector3 | undefined`)
  if (type.isUnionOrIntersection?.()) {
    for (const part of type.types) {
      const hit = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, part, visited);
      if (hit) return hit;
    }
    return null;
  }

  // Unpack type parameters via base constraint
  if (type.flags & ts.TypeFlags.TypeParameter) {
    const constraint = checker.getBaseConstraintOfType(type);
    if (constraint) return resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, constraint, visited);
    return null;
  }

  let sym = type.getSymbol?.() ?? type.aliasSymbol ?? null;
  if (!sym) return null;
  const origSymName = sym.getName?.() ?? null;
  if (sym.flags & ts.SymbolFlags.Alias) {
    try {
      sym = checker.getAliasedSymbol(sym);
    } catch {
      // keep original symbol
    }
  }

  const decls = sym.getDeclarations?.() ?? [];
  for (const d of decls) {
    const sf = d.getSourceFile?.();
    if (sf && isFromThreeDeclaration(sf.fileName)) {
      let rawName = sym.getName();
      if (rawName === '__type' || rawName === '__object') continue;
      // Handle `export default class PhysicalLightingModel` re-exported as named symbol in @types/three
      if (rawName === 'default') {
        const declName = d.name && ts.isIdentifier(d.name) ? d.name.text : null;
        if (declName && declName !== 'default') {
          rawName = declName;
        } else if (origSymName && origSymName !== 'default') {
          rawName = origSymName;
        } else {
          const baseFile = sf.fileName.replace(/\\/g, '/').split('/').pop().replace(/\.d\.ts$/, '');
          if (baseFile) rawName = baseFile;
        }
      }
      return {
        threeType: rawName,
        userSubclass: null,
        baseChain: [rawName],
        declarationFile: sf.fileName,
      };
    }
  }

  // Check base classes / extended interfaces (e.g. `class StationMaterial extends MeshStandardNodeMaterial`)
  const baseTypes = typeof type.getBaseTypes === 'function' ? type.getBaseTypes() : null;
  if (baseTypes && baseTypes.length > 0) {
    for (const bt of baseTypes) {
      const hit = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, bt, visited);
      if (hit) {
        const subName = sym.getName();
        return {
          threeType: hit.threeType,
          userSubclass: subName && subName !== hit.threeType ? subName : hit.userSubclass,
          baseChain: [subName, ...hit.baseChain].filter(Boolean),
          declarationFile: hit.declarationFile,
        };
      }
    }
  }

  // Also check explicit heritage clauses on class/interface declarations if TS didn't populate getBaseTypes
  for (const d of decls) {
    if ((ts.isClassDeclaration(d) || ts.isClassExpression(d) || ts.isInterfaceDeclaration(d)) && d.heritageClauses) {
      for (const hc of d.heritageClauses) {
        for (const exprWithTypeArgs of hc.types) {
          const baseT = checker.getTypeAtLocation(exprWithTypeArgs.expression);
          const hit = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, baseT, visited);
          if (hit) {
            const subName = sym.getName();
            return {
              threeType: hit.threeType,
              userSubclass: subName && subName !== hit.threeType ? subName : hit.userSubclass,
              baseChain: [subName, ...hit.baseChain].filter(Boolean),
              declarationFile: hit.declarationFile,
            };
          }
        }
      }
    }
  }

  return null;
}

/**
 * Checks whether a ts.Type is `any` or `unknown` (untyped JS parameter / expression).
 */
function isAnyOrUnknownType(ts, type) {
  if (!type) return true;
  return Boolean(type.flags & (ts.TypeFlags.Any | ts.TypeFlags.Unknown));
}

/**
 * Resolves a symbol / expression against file-local Three.js imports when TypeChecker sees
 * a namespace member or construct signature.
 */
function resolveFromImportMap(ts, expr, fileBindings) {
  if (ts.isIdentifier(expr)) {
    const b = fileBindings.named.get(expr.text);
    if (b) return { threeType: b.importedName, family: b.family };
    return null;
  }
  if (ts.isPropertyAccessExpression(expr) && ts.isIdentifier(expr.expression)) {
    const ns = fileBindings.namespaces.get(expr.expression.text);
    if (ns) return { threeType: expr.name.text, family: ns.family };
  }
  return null;
}

const PROPAGATABLE_DUCK_TYPES = new Set([
  'Vector2',
  'Vector3',
  'Vector4',
  'Color',
  'Quaternion',
  'Matrix4',
  'Euler',
  'BufferGeometry',
  'BufferAttribute',
  'Float32BufferAttribute',
  'DataTexture',
  'Data3DTexture',
  'InstancedMesh',
]);

/**
 * Builds the complete cross-file Three.js symbol table for a migration program,
 * including fixed-point cross-module call-graph propagation for duck-typed vector/color/geometry parameters.
 */
export function buildSymbolTable(programCtx) {
  const { ts, checker, sourceFiles, getRelativePath, getLineAndCol, isFromThreeDeclaration } = programCtx;

  const imports = [];
  const constructors = [];
  const classes = [];
  const methodCalls = [];
  const propertyAccesses = [];
  const tslCalls = [];
  const tier3Sites = [];
  const duckTypedSites = [];
  const byFile = {};
  let readsGeometryParameters = false;

  for (const sf of sourceFiles) {
    const relFile = getRelativePath(sf.fileName);
    const fileRecord = {
      file: relFile,
      imports: [],
      constructors: [],
      classes: [],
      methodCalls: [],
      propertyAccesses: [],
      tslCalls: [],
      tier3Sites: [],
      duckTypedParams: [],
      duckTypedSites: [],
      highestTier: 'none',
    };
    const fileBindings = {
      namespaces: new Map(), // localName -> { specifier, family }
      named: new Map(),      // localName -> { importedName, specifier, family }
    };

    const bumpTier = (tier) => {
      fileRecord.highestTier = maxTier(fileRecord.highestTier, tier);
    };

    const recordTier3 = (entry) => {
      tier3Sites.push(entry);
      fileRecord.tier3Sites.push(entry);
    };

    // Pass 1: Collect all static/dynamic imports & require() of three / three/*
    function collectImports(node) {
      if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier)) {
        const spec = node.moduleSpecifier.text;
        const family = classifyThreeModuleSpecifier(spec);
        if (family) {
          const clause = node.importClause;
          const bindings = [];
          let kind = 'side-effect';
          if (clause) {
            if (clause.name) {
              kind = 'default';
              bindings.push({
                localName: clause.name.text,
                importedName: 'default',
                isTypeOnly: Boolean(clause.isTypeOnly),
              });
              fileBindings.namespaces.set(clause.name.text, { specifier: spec, family });
            }
            if (clause.namedBindings) {
              if (ts.isNamespaceImport(clause.namedBindings)) {
                kind = 'namespace';
                const localName = clause.namedBindings.name.text;
                bindings.push({
                  localName,
                  importedName: '*',
                  isTypeOnly: Boolean(clause.isTypeOnly),
                });
                fileBindings.namespaces.set(localName, { specifier: spec, family });
              } else if (ts.isNamedImports(clause.namedBindings)) {
                kind = 'named';
                for (const el of clause.namedBindings.elements) {
                  const localName = el.name.text;
                  const importedName = el.propertyName ? el.propertyName.text : el.name.text;
                  const isTypeOnly = Boolean(clause.isTypeOnly || el.isTypeOnly);
                  bindings.push({ localName, importedName, isTypeOnly });
                  fileBindings.named.set(localName, { importedName, specifier: spec, family, isTypeOnly });
                }
              }
            }
          }
          const start = node.getStart(sf);
          const end = node.getEnd();
          const { line, col } = getLineAndCol(sf, start);
          const rec = {
            file: relFile,
            specifier: spec,
            family,
            kind,
            bindings,
            start,
            end,
            line,
            col,
            tier: family === 'three-tsl' || family === 'three-webgpu' ? 'tier2' : 'tier1',
          };
          imports.push(rec);
          fileRecord.imports.push(rec);
          bumpTier(rec.tier);
        }
      } else if (ts.isCallExpression(node)) {
        // Dynamic import('three...') or require('three...')
        const isDynImport = node.expression.kind === ts.SyntaxKind.ImportKeyword;
        const isRequire = ts.isIdentifier(node.expression) && node.expression.text === 'require';
        if ((isDynImport || isRequire) && node.arguments.length >= 1 && ts.isStringLiteral(node.arguments[0])) {
          const spec = node.arguments[0].text;
          const family = classifyThreeModuleSpecifier(spec);
          if (family) {
            const start = node.getStart(sf);
            const end = node.getEnd();
            const { line, col } = getLineAndCol(sf, start);
            const rec = {
              file: relFile,
              specifier: spec,
              family,
              kind: isDynImport ? 'dynamic' : 'require',
              bindings: [],
              start,
              end,
              line,
              col,
              tier: family === 'three-tsl' || family === 'three-webgpu' ? 'tier2' : 'tier1',
            };
            imports.push(rec);
            fileRecord.imports.push(rec);
            bumpTier(rec.tier);
          }
        }
      }
      ts.forEachChild(node, collectImports);
    }

    collectImports(sf);

    const fileHasThree = fileRecord.imports.length > 0;

    // Pass 2: Full TypeChecker-driven AST walk
    function visit(node) {
      // 2a. Class declarations / expressions extending a Three.js class
      if ((ts.isClassDeclaration(node) || ts.isClassExpression(node)) && node.heritageClauses) {
        const className = node.name?.text ?? '<anonymous>';
        for (const hc of node.heritageClauses) {
          if (hc.token !== ts.SyntaxKind.ExtendsKeyword) continue;
          for (const base of hc.types) {
            const baseType = checker.getTypeAtLocation(base.expression);
            let resolved = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, baseType);
            if (!resolved) {
              // Check construct signature return type (for class constructor values)
              const cSigs = baseType?.getConstructSignatures?.() ?? [];
              for (const sig of cSigs) {
                resolved = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, sig.getReturnType());
                if (resolved) break;
              }
            }
            const importFallback = resolveFromImportMap(ts, base.expression, fileBindings);
            const baseThreeType = resolved?.threeType ?? importFallback?.threeType ?? null;
            if (baseThreeType) {
              const { tier, reason } = classifyThreeSymbol(baseThreeType, {
                context: 'subclass',
                family: importFallback?.family ?? null,
              });
              const start = node.getStart(sf);
              const end = node.getEnd();
              const { line, col } = getLineAndCol(sf, start);
              const rec = {
                file: relFile,
                className,
                baseThreeType,
                baseChain: resolved?.baseChain ?? [baseThreeType],
                tier,
                reason,
                start,
                end,
                line,
                col,
              };
              classes.push(rec);
              fileRecord.classes.push(rec);
              bumpTier(tier);
              if (tier === 'tier3') recordTier3({ kind: 'class', ...rec });
            }
          }
        }
      }

      // 2b. `new Expr(...)` constructors
      if (ts.isNewExpression(node)) {
        const instType = checker.getTypeAtLocation(node);
        const resolved = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, instType);
        const importHit = resolveFromImportMap(ts, node.expression, fileBindings);
        const threeType = resolved?.threeType ?? importHit?.threeType ?? null;

        if (threeType) {
          const samplerUniformCount =
            threeType === 'ShaderMaterial' || threeType === 'RawShaderMaterial'
              ? countShaderSamplerUniforms(ts, node)
              : 0;
          const { tier, reason } = classifyThreeSymbol(threeType, {
            context: 'constructor',
            family: importHit?.family ?? null,
            samplerUniformCount,
          });
          const start = node.getStart(sf);
          const end = node.getEnd();
          const { line, col } = getLineAndCol(sf, start);
          const rec = {
            file: relFile,
            threeType,
            userSubclass: resolved?.userSubclass ?? null,
            expression: node.expression.getText(sf),
            argsCount: node.arguments?.length ?? 0,
            samplerUniformCount,
            tier,
            reason,
            start,
            end,
            line,
            col,
          };
          constructors.push(rec);
          fileRecord.constructors.push(rec);
          bumpTier(tier);
          if (tier === 'tier3') recordTier3({ kind: 'constructor', ...rec });
        }
      }

      // 2c. Call expressions: method calls (`recv.method(...)`), static `THREE.MathUtils.x(...)`, and TSL calls (`Fn(...)`, `uniform(...)`)
      if (ts.isCallExpression(node)) {
        const expr = node.expression;

        // Direct TSL function call (`Fn(...)`, `uniform(...)`, `texture(...)`, `vec3(...)`, `If(...)`, `Loop(...)`)
        if (ts.isIdentifier(expr)) {
          const imp = fileBindings.named.get(expr.text);
          if (imp && imp.family === 'three-tsl') {
            const { tier, reason } = classifyThreeSymbol(imp.importedName, { family: 'three-tsl' });
            const start = node.getStart(sf);
            const end = node.getEnd();
            const { line, col } = getLineAndCol(sf, start);
            const rec = {
              file: relFile,
              tslName: imp.importedName,
              localName: expr.text,
              argsCount: node.arguments.length,
              tier,
              reason,
              start,
              end,
              line,
              col,
            };
            tslCalls.push(rec);
            fileRecord.tslCalls.push(rec);
            bumpTier(tier);
          }
        } else if (ts.isPropertyAccessExpression(expr)) {
          const methodName = expr.name.text;
          const receiver = expr.expression;

          // Case 1: Namespace static call e.g. `THREE.MathUtils.degToRad(x)` or `T.ColorManagement...`
          const recvImport = resolveFromImportMap(ts, receiver, fileBindings);
          const recvType = checker.getTypeAtLocation(receiver);
          const resolvedRecv = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, recvType);

          let receiverType = resolvedRecv?.threeType ?? recvImport?.threeType ?? null;
          let inferredFromAny = false;
          let userSubclass = resolvedRecv?.userSubclass ?? null;
          let family = recvImport?.family ?? null;

          // Check namespace-level function calls like `TSL.vec3(...)`
          if (!receiverType && ts.isIdentifier(receiver) && fileBindings.namespaces.has(receiver.text)) {
            const ns = fileBindings.namespaces.get(receiver.text);
            family = ns.family;
            if (ns.family === 'three-tsl') {
              const { tier, reason } = classifyThreeSymbol(methodName, { family: 'three-tsl' });
              const start = node.getStart(sf);
              const end = node.getEnd();
              const { line, col } = getLineAndCol(sf, start);
              const rec = {
                file: relFile,
                tslName: methodName,
                localName: `${receiver.text}.${methodName}`,
                argsCount: node.arguments.length,
                tier,
                reason,
                start,
                end,
                line,
                col,
              };
              tslCalls.push(rec);
              fileRecord.tslCalls.push(rec);
              bumpTier(tier);
              ts.forEachChild(node, visit);
              return;
            }
          }

          // Case 2: Untyped JS `any` receiver calling an unambiguous Three.js-only method
          if (!receiverType && fileHasThree && isAnyOrUnknownType(ts, recvType)) {
            const fallback = UNAMBIGUOUS_THREE_METHODS_FOR_ANY.get(methodName);
            if (fallback) {
              receiverType = fallback.receiverType;
              inferredFromAny = true;
            }
          }

          if (receiverType) {
            const { tier, reason } = classifyThreeSymbol(receiverType, {
              context: 'method',
              family,
              methodName,
            });
            const start = node.getStart(sf);
            const end = node.getEnd();
            const { line, col } = getLineAndCol(sf, start);
            const rec = {
              file: relFile,
              receiverType,
              userSubclass,
              receiverText: receiver.getText(sf),
              method: methodName,
              argsCount: node.arguments.length,
              inferredFromAny,
              tier,
              reason,
              start,
              end,
              line,
              col,
            };
            methodCalls.push(rec);
            fileRecord.methodCalls.push(rec);
            bumpTier(tier);
            if (tier === 'tier3') recordTier3({ kind: 'method', ...rec });
          }
        }
      }

      // 2d. Property accesses (`T.DoubleSide`, `mat.onBeforeCompile = ...`, `mat.colorNode = ...`, `rt.texture`)
      if (ts.isPropertyAccessExpression(node)) {
        const parent = node.parent;
        // Skip the callee of a CallExpression or NewExpression (already handled in 2b/2c)
        const isCallee =
          (ts.isCallExpression(parent) && parent.expression === node) ||
          (ts.isNewExpression(parent) && parent.expression === node);

        if (!isCallee) {
          const propName = node.name.text;
          const receiver = node.expression;
          if (propName === 'parameters') {
            const pRecvType = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, checker.getTypeAtLocation(receiver));
            if (pRecvType && /Geometry$/.test(pRecvType.threeType)) {
              readsGeometryParameters = true;
            } else if (ts.isPropertyAccessExpression(receiver) && receiver.name.text === 'geometry') {
              readsGeometryParameters = true;
            }
          }
          const isWrite =
            ts.isBinaryExpression(parent) &&
            parent.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
            parent.left === node;

          // Enum / constant access on namespace import (`T.DoubleSide`, `THREE.HalfFloatType`)
          if (ts.isIdentifier(receiver) && fileBindings.namespaces.has(receiver.text)) {
            const ns = fileBindings.namespaces.get(receiver.text);
            const { tier, reason } = classifyThreeSymbol(propName, {
              context: 'property',
              family: ns.family,
              propertyName: propName,
            });
            const start = node.getStart(sf);
            const end = node.getEnd();
            const { line, col } = getLineAndCol(sf, start);
            const rec = {
              file: relFile,
              receiverType: ns.specifier,
              property: propName,
              isNamespaceMember: true,
              isWrite,
              tier,
              reason,
              start,
              end,
              line,
              col,
            };
            propertyAccesses.push(rec);
            fileRecord.propertyAccesses.push(rec);
            bumpTier(tier);
          } else {
            const recvType = checker.getTypeAtLocation(receiver);
            const resolvedRecv = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, recvType);
            let receiverType = resolvedRecv?.threeType ?? null;
            let inferredFromAny = false;

            if (!receiverType && fileHasThree && isAnyOrUnknownType(ts, recvType) && TIER2_PROPERTIES.has(propName)) {
              receiverType = propName === 'depthTexture' ? 'WebGLRenderTarget' : 'Material';
              inferredFromAny = true;
            }

            if (receiverType) {
              const { tier, reason } = classifyThreeSymbol(receiverType, {
                context: 'property',
                propertyName: propName,
              });
              const start = node.getStart(sf);
              const end = node.getEnd();
              const { line, col } = getLineAndCol(sf, start);
              const rec = {
                file: relFile,
                receiverType,
                userSubclass: resolvedRecv?.userSubclass ?? null,
                property: propName,
                isNamespaceMember: false,
                isWrite,
                inferredFromAny,
                tier,
                reason,
                start,
                end,
                line,
                col,
              };
              propertyAccesses.push(rec);
              fileRecord.propertyAccesses.push(rec);
              bumpTier(tier);
              if (tier === 'tier3') recordTier3({ kind: 'property', ...rec });
            }
          }
        }
      }

      ts.forEachChild(node, visit);
    }

    visit(sf);
    byFile[relFile] = fileRecord;
  }

  // Pass 3: Cross-module call-graph propagation for duck-typed vector/color/geometry parameters
  // passed into helper modules that do not directly `import ... from 'three'`.
  const sfByFileName = new Map(sourceFiles.map((sf) => [sf.fileName, sf]));
  const relBySf = new Map(sourceFiles.map((sf) => [sf, getRelativePath(sf.fileName)]));
  const seenDuckKey = new Set();

  const resolveCalleeFn = (callExpr) => {
    try {
      let sym = checker.getSymbolAtLocation(callExpr.expression);
      if (!sym) return null;
      if (sym.flags & ts.SymbolFlags.Alias) {
        try {
          sym = checker.getAliasedSymbol(sym);
        } catch {
          // keep original symbol
        }
      }
      const decls = sym.getDeclarations?.() ?? [];
      for (const d of decls) {
        const declSf = d.getSourceFile?.();
        if (!declSf || !sfByFileName.has(declSf.fileName)) continue;
        if (ts.isFunctionDeclaration(d) && d.parameters) {
          return { fnNode: d, fnName: d.name?.text ?? '<fn>', calleeSf: declSf };
        }
        if (ts.isMethodDeclaration(d) && d.parameters) {
          return { fnNode: d, fnName: d.name?.getText?.(declSf) ?? '<method>', calleeSf: declSf };
        }
        if (
          ts.isVariableDeclaration(d) &&
          d.initializer &&
          (ts.isArrowFunction(d.initializer) || ts.isFunctionExpression(d.initializer))
        ) {
          return { fnNode: d.initializer, fnName: ts.isIdentifier(d.name) ? d.name.text : '<fn>', calleeSf: declSf };
        }
      }
    } catch {
      // ignore checker errors on partial ASTs
    }
    return null;
  };

  const resolvePropagatableArgType = (arg, sf, callerRel) => {
    try {
      const argType = checker.getTypeAtLocation(arg);
      const hit = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, argType);
      if (hit && PROPAGATABLE_DUCK_TYPES.has(hit.threeType)) return hit.threeType;
    } catch {
      // ignore
    }
    if (ts.isIdentifier(arg)) {
      const callerParams = byFile[callerRel]?.duckTypedParams;
      if (callerParams?.length) {
        const pos = arg.getStart(sf);
        for (const dp of callerParams) {
          if (dp.paramName === arg.text && pos >= dp.fnStart && pos <= dp.fnEnd) {
            return dp.threeType;
          }
        }
      }
    }
    return null;
  };

  for (let pass = 0; pass < 3; pass++) {
    let addedAny = false;
    for (const sf of sourceFiles) {
      const callerRel = relBySf.get(sf);
      const walkCalls = (node) => {
        if (ts.isCallExpression(node) && node.arguments.length > 0) {
          let argHits = null;
          for (let i = 0; i < node.arguments.length; i++) {
            const t = resolvePropagatableArgType(node.arguments[i], sf, callerRel);
            if (t) {
              if (!argHits) argHits = [];
              argHits.push({ idx: i, threeType: t });
            }
          }
          if (argHits) {
            const callee = resolveCalleeFn(node);
            if (callee && callee.fnNode.parameters) {
              const calleeRel = relBySf.get(callee.calleeSf);
              const calleeRec = byFile[calleeRel];
              if (calleeRec) {
                const fnStart = callee.fnNode.getStart(callee.calleeSf);
                const fnEnd = callee.fnNode.getEnd();
                const { line: callerLine, col: callerCol } = getLineAndCol(sf, node.getStart(sf));
                const { line: calleeLine, col: calleeCol } = getLineAndCol(callee.calleeSf, fnStart);
                for (const { idx, threeType } of argHits) {
                  const param = callee.fnNode.parameters[idx];
                  if (!param || !ts.isIdentifier(param.name) || param.type) continue;
                  const paramName = param.name.text;
                  const key = `${calleeRel}:${fnStart}:${paramName}`;
                  if (seenDuckKey.has(key)) continue;
                  seenDuckKey.add(key);
                  const entry = {
                    paramName,
                    threeType,
                    functionName: callee.fnName,
                    paramIndex: idx,
                    fnStart,
                    fnEnd,
                    callerFile: callerRel,
                    calleeFile: calleeRel,
                    callerLine,
                    callerCol,
                    calleeLine,
                    calleeCol,
                    calleeHasThreeImport: calleeRec.imports.length > 0,
                  };
                  calleeRec.duckTypedParams.push(entry);
                  calleeRec.duckTypedSites.push(entry);
                  duckTypedSites.push(entry);
                  calleeRec.highestTier = maxTier(calleeRec.highestTier, 'tier1');
                  addedAny = true;
                }
              }
            }
          }
        }
        ts.forEachChild(node, walkCalls);
      };
      walkCalls(sf);
    }
    if (!addedAny) break;
  }

  const countsByTier = { tier1: 0, tier2: 0, tier3: 0 };
  for (const list of [constructors, classes, methodCalls, propertyAccesses, tslCalls]) {
    for (const item of list) {
      if (countsByTier[item.tier] !== undefined) countsByTier[item.tier]++;
    }
  }

  const filesWithThree = Object.values(byFile).filter(
    (f) => f.imports.length > 0 || f.constructors.length > 0 || f.methodCalls.length > 0 || f.classes.length > 0 || f.duckTypedParams.length > 0,
  ).length;

  return {
    imports,
    constructors,
    classes,
    methodCalls,
    propertyAccesses,
    tslCalls,
    tier3Sites,
    duckTypedSites,
    readsGeometryParameters,
    byFile,
    summary: {
      totalFiles: sourceFiles.length,
      filesWithThree,
      countsByTier,
      importsCount: imports.length,
      constructorsCount: constructors.length,
      classesCount: classes.length,
      methodCallsCount: methodCalls.length,
      propertyAccessesCount: propertyAccesses.length,
      tslCallsCount: tslCalls.length,
      tier3Count: tier3Sites.length,
      duckTypedParamsCount: duckTypedSites.length,
    },
  };
}
