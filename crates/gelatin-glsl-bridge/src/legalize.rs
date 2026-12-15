use naga::{
    Arena, BinaryOperator, BuiltIn, DerivativeAxis, DerivativeControl, Expression, Function,
    Handle, Literal, LocalVariable, Range, SampleLevel, ShaderStage, Span, Statement,
    TypeInner, VectorSize,
};
use std::collections::{HashMap, HashSet};

pub struct LegalizeStageOutput {
    pub wgsl: String,
    pub entry_point: String,
    pub legalized_non_uniform_samples: u32,
    pub gradient_hoisted_samples: u32,
    pub zero_fallback_samples: u32,
    pub reversed_z_frag_depth_remapped: bool,
    pub reversed_z_vertex_depth_remapped: bool,
    pub wgsl_round_trip_validated: bool,
    pub used_sampler_names: HashSet<String>,
}

/// Parse GLSL 450 -> legalize Naga IR -> validate -> emit WGSL -> round-trip validate WGSL.
pub fn compile_and_legalize_stage(
    glsl450: &str,
    stage: ShaderStage,
    reversed_z_frag: bool,
    remap_vertex_depth: Option<&str>,
) -> Result<LegalizeStageOutput, String> {
    let mut frontend = naga::front::glsl::Frontend::default();
    let opts = naga::front::glsl::Options::from(stage);
    let mut module = frontend.parse(&opts, glsl450).map_err(|errs| {
        let msgs: Vec<String> = errs.errors.iter().map(|e| format!("{:?}", e)).collect();
        format!("Naga GLSL parse error ({:?}): {}", stage, msgs.join("; "))
    })?;

    let mut legalized_non_uniform_samples = 0u32;
    let mut gradient_hoisted_samples = 0u32;
    let mut zero_fallback_samples = 0u32;
    let mut reversed_z_frag_depth_remapped = false;
    let mut reversed_z_vertex_depth_remapped = false;

    // 0. Splat scalar operands in vector-scalar integer Modulo/Bitwise ops (e.g. GLSL `ivec2 % int`)
    legalize_module_vec_scalar_binary(&mut module);

    // 1. Legalize non-uniform ImageSample inside If/Loop/Switch in fragment stage
    if stage == ShaderStage::Fragment {
        // Functions called unconditionally at top-level of a fragment entry point (like `naga::front::glsl`'s
        // generated `main_1`) execute in uniform control flow and may hoist `dpdx`/`dpdy` before branches/loops!
        let mut uniform_entry_fns = HashSet::new();
        for ep in &module.entry_points {
            if ep.stage == ShaderStage::Fragment {
                for st in ep.function.body.iter() {
                    if let Statement::Call { function, .. } = st {
                        uniform_entry_fns.insert(*function);
                    }
                }
            }
        }

        for (fh, func) in module.functions.iter_mut() {
            let allow_hoist = uniform_entry_fns.contains(&fh);
            let (tot, grad, zero) = legalize_function_samples(func, allow_hoist);
            legalized_non_uniform_samples += tot;
            gradient_hoisted_samples += grad;
            zero_fallback_samples += zero;
        }
        for ep in module.entry_points.iter_mut() {
            if ep.stage == ShaderStage::Fragment {
                let (tot, grad, zero) = legalize_function_samples(&mut ep.function, true);
                legalized_non_uniform_samples += tot;
                gradient_hoisted_samples += grad;
                zero_fallback_samples += zero;
            }
        }
    }

    // 2. Remap OpenGL [0..1] gl_FragDepth -> Gelatin Reversed-Z [1..0] (`1.0 - depth`)
    if stage == ShaderStage::Fragment && reversed_z_frag {
        for ep in module.entry_points.iter_mut() {
            if ep.stage == ShaderStage::Fragment
                && remap_frag_depth_reversed_z(&mut ep.function, &module.types)
            {
                reversed_z_frag_depth_remapped = true;
            }
        }
    }

    // 3. Optional vertex gl_Position depth remap (+ optional OpenGL offscreen RT flipY)
    if stage == ShaderStage::Vertex {
        if let Some(mode) = remap_vertex_depth {
            if mode == "opengl-to-reversed-z"
                || mode == "opengl-to-webgpu"
                || mode == "opengl-to-webgpu-flipy"
            {
                let is_rev = mode == "opengl-to-reversed-z";
                let flip_y = mode == "opengl-to-webgpu-flipy";
                for ep in module.entry_points.iter_mut() {
                    if ep.stage == ShaderStage::Vertex
                        && remap_vertex_position_depth(&mut ep.function, &module.types, is_rev, flip_y)
                    {
                        reversed_z_vertex_depth_remapped = true;
                    }
                }
            }
        }
    }

    // 4. Compact unused globals (strips unused `g4_samp_*` bindings for `texelFetch`-only textures!)
    naga::compact::compact(&mut module, naga::compact::KeepUnused::No);

    // Record which `g4_samp_*` globals survived compaction (actually used by `ImageSample`)
    let mut used_sampler_names = HashSet::new();
    for (_, gv) in module.global_variables.iter() {
        if let Some(name) = &gv.name {
            if let Some(orig) = name.strip_prefix("g4_samp_") {
                used_sampler_names.insert(orig.to_string());
            }
        }
    }

    // 5. Validate Naga IR under WebGPU 1.0 default capabilities
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    );
    let info = validator.validate(&module).map_err(|e| {
        format!("Naga IR validation error ({:?}): {:?}", stage, e)
    })?;

    // 6. Emit WGSL
    let wgsl = naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .map_err(|e| format!("Naga WGSL emission error ({:?}): {:?}", stage, e))?;

    // 7. Round-trip validate emitted WGSL via `naga::front::wgsl` + WebGPU 1.0 validator!
    let rt_mod = naga::front::wgsl::parse_str(&wgsl).map_err(|e| {
        format!(
            "Round-trip WGSL parse error ({:?}): {}",
            stage,
            e.emit_to_string(&wgsl)
        )
    })?;
    let mut rt_validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    );
    rt_validator.validate(&rt_mod).map_err(|e| {
        format!("Round-trip WGSL validation error ({:?}): {:?}", stage, e)
    })?;

    let entry_point = module
        .entry_points
        .first()
        .map(|ep| ep.name.clone())
        .unwrap_or_else(|| "main".to_string());

    Ok(LegalizeStageOutput {
        wgsl,
        entry_point,
        legalized_non_uniform_samples,
        gradient_hoisted_samples,
        zero_fallback_samples,
        reversed_z_frag_depth_remapped,
        reversed_z_vertex_depth_remapped,
        wgsl_round_trip_validated: true,
        used_sampler_names,
    })
}

/// Checks if an expression is pre-emitted in Naga IR (does not need a `Statement::Emit`).
fn is_pre_emitted(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::GlobalVariable(_)
            | Expression::LocalVariable(_)
    )
}

/// Collect single-store block-local variables (`lv -> rhs`) stored inside a non-uniform block
/// (not initialized at top-level) so `vec2 entry = expr; fwidth(entry);` can hoist `expr` cleanly.
fn collect_single_store_block_locals(
    block: &[Statement],
    exprs: &Arena<Expression>,
    top_init_locals: &HashSet<Handle<LocalVariable>>,
) -> HashMap<Handle<LocalVariable>, Handle<Expression>> {
    fn walk(
        block: &[Statement],
        exprs: &Arena<Expression>,
        counts: &mut HashMap<Handle<LocalVariable>, (usize, Handle<Expression>)>,
    ) {
        for st in block {
            match st {
                Statement::Store { pointer, value } => {
                    if let Expression::LocalVariable(lv) = exprs[*pointer] {
                        let entry = counts.entry(lv).or_insert((0, *value));
                        entry.0 += 1;
                        entry.1 = *value;
                    } else {
                        // Partial write to a local -> mark count >= 2 so it's never treated as single-store
                        let mut cur = *pointer;
                        while let Expression::Access { base, .. } | Expression::AccessIndex { base, .. } = exprs[cur] {
                            cur = base;
                        }
                        if let Expression::LocalVariable(lv) = exprs[cur] {
                            let entry = counts.entry(lv).or_insert((0, *value));
                            entry.0 += 2;
                        }
                    }
                }
                Statement::Block(b) => walk(b, exprs, counts),
                Statement::If { accept, reject, .. } => {
                    walk(accept, exprs, counts);
                    walk(reject, exprs, counts);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        walk(&c.body, exprs, counts);
                    }
                }
                Statement::Loop { body, continuing, .. } => {
                    // Any store inside a loop executes multiple times -> double-count so never hoisted
                    let mut inner = HashMap::new();
                    walk(body, exprs, &mut inner);
                    walk(continuing, exprs, &mut inner);
                    for (lv, (_, val)) in inner {
                        let entry = counts.entry(lv).or_insert((0, val));
                        entry.0 += 2;
                    }
                }
                _ => {}
            }
        }
    }
    let mut counts = HashMap::new();
    walk(block, exprs, &mut counts);
    counts
        .into_iter()
        .filter(|(lv, (c, _))| *c == 1 && !top_init_locals.contains(lv))
        .map(|(lv, (_, val))| (lv, val))
        .collect()
}

/// Check if `h` can be cleanly re-evaluated at top-level BEFORE a non-uniform block
/// (every leaf is pre-emitted, top-level emitted, a single-store block local whose RHS is hoistable,
/// or a Load of a read-only GlobalVariable / top-level-initialized LocalVariable not written in the block).
fn can_clone_coord_to_top(
    h: Handle<Expression>,
    exprs: &Arena<Expression>,
    top_emitted: &HashSet<Handle<Expression>>,
    top_init_locals: &HashSet<Handle<LocalVariable>>,
    mutated_locals: &HashSet<Handle<LocalVariable>>,
    mutated_globals: &HashSet<Handle<naga::GlobalVariable>>,
    block_single_locals: &HashMap<Handle<LocalVariable>, Handle<Expression>>,
) -> bool {
    let mut stack = vec![h];
    let mut visited = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if top_emitted.contains(&cur) {
            continue;
        }
        match &exprs[cur] {
            Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::GlobalVariable(_)
            | Expression::LocalVariable(_) => {}
            Expression::Load { pointer } => match exprs[*pointer] {
                Expression::LocalVariable(lv) => {
                    if let Some(&rhs) = block_single_locals.get(&lv) {
                        stack.push(rhs);
                    } else if !top_init_locals.contains(&lv) || mutated_locals.contains(&lv) {
                        return false;
                    }
                }
                Expression::GlobalVariable(gv) => {
                    if mutated_globals.contains(&gv) {
                        return false;
                    }
                }
                _ => stack.push(*pointer),
            },
            Expression::Access { base, index } => {
                stack.push(*base);
                stack.push(*index);
            }
            Expression::AccessIndex { base, .. } => stack.push(*base),
            Expression::Splat { value, .. } => stack.push(*value),
            Expression::Swizzle { vector, .. } => stack.push(*vector),
            Expression::Compose { components, .. } => {
                for c in components {
                    stack.push(*c);
                }
            }
            Expression::Unary { expr, .. } => stack.push(*expr),
            Expression::Binary { left, right, .. } => {
                stack.push(*left);
                stack.push(*right);
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                stack.push(*condition);
                stack.push(*accept);
                stack.push(*reject);
            }
            Expression::Math {
                arg,
                arg1,
                arg2,
                arg3,
                ..
            } => {
                stack.push(*arg);
                if let Some(a) = arg1 {
                    stack.push(*a);
                }
                if let Some(a) = arg2 {
                    stack.push(*a);
                }
                if let Some(a) = arg3 {
                    stack.push(*a);
                }
            }
            Expression::As { expr, .. } => stack.push(*expr),
            _ => return false,
        }
    }
    true
}

/// Clone a pure coordinate expression DAG into fresh handles at top-level, recording Emit statements
/// (strictly excluding pre-emitted handles like Literal/Constant/GlobalVariable/LocalVariable!).
fn clone_expr_to_top(
    h: Handle<Expression>,
    exprs: &mut Arena<Expression>,
    top_emitted: &HashSet<Handle<Expression>>,
    block_single_locals: &HashMap<Handle<LocalVariable>, Handle<Expression>>,
    memo: &mut HashMap<Handle<Expression>, Handle<Expression>>,
    pre_stmts: &mut Vec<Statement>,
) -> Handle<Expression> {
    if let Some(&mapped) = memo.get(&h) {
        return mapped;
    }
    if top_emitted.contains(&h) || is_pre_emitted(&exprs[h]) {
        return h;
    }
    // Resolve single-store block local `Load(LocalVariable(lv))` -> its RHS DAG
    if let Expression::Load { pointer } = exprs[h] {
        if let Expression::LocalVariable(lv) = exprs[pointer] {
            if let Some(&rhs) = block_single_locals.get(&lv) {
                let nh = clone_expr_to_top(rhs, exprs, top_emitted, block_single_locals, memo, pre_stmts);
                memo.insert(h, nh);
                return nh;
            }
        }
    }
    let span = exprs.get_span(h);
    let cloned_expr = match exprs[h].clone() {
        Expression::Load { pointer } => {
            let p = clone_expr_to_top(pointer, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            Expression::Load { pointer: p }
        }
        Expression::Access { base, index } => {
            let b = clone_expr_to_top(base, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            let i = clone_expr_to_top(index, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            Expression::Access { base: b, index: i }
        }
        Expression::AccessIndex { base, index } => {
            let b = clone_expr_to_top(base, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            Expression::AccessIndex { base: b, index }
        }
        Expression::Splat { size, value } => {
            let v = clone_expr_to_top(value, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            Expression::Splat { size, value: v }
        }
        Expression::Swizzle {
            size,
            vector,
            pattern,
        } => {
            let v = clone_expr_to_top(vector, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            Expression::Swizzle {
                size,
                vector: v,
                pattern,
            }
        }
        Expression::Compose { ty, components } => {
            let cs = components
                .into_iter()
                .map(|c| clone_expr_to_top(c, exprs, top_emitted, block_single_locals, memo, pre_stmts))
                .collect();
            Expression::Compose { ty, components: cs }
        }
        Expression::Unary { op, expr } => {
            let e = clone_expr_to_top(expr, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            Expression::Unary { op, expr: e }
        }
        Expression::Binary { op, left, right } => {
            let l = clone_expr_to_top(left, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            let r = clone_expr_to_top(right, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            Expression::Binary {
                op,
                left: l,
                right: r,
            }
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            let c = clone_expr_to_top(condition, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            let a = clone_expr_to_top(accept, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            let r = clone_expr_to_top(reject, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            Expression::Select {
                condition: c,
                accept: a,
                reject: r,
            }
        }
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => {
            let a0 = clone_expr_to_top(arg, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            let a1 = arg1.map(|x| clone_expr_to_top(x, exprs, top_emitted, block_single_locals, memo, pre_stmts));
            let a2 = arg2.map(|x| clone_expr_to_top(x, exprs, top_emitted, block_single_locals, memo, pre_stmts));
            let a3 = arg3.map(|x| clone_expr_to_top(x, exprs, top_emitted, block_single_locals, memo, pre_stmts));
            Expression::Math {
                fun,
                arg: a0,
                arg1: a1,
                arg2: a2,
                arg3: a3,
            }
        }
        Expression::As { expr, target } => {
            let e = clone_expr_to_top(expr, exprs, top_emitted, block_single_locals, memo, pre_stmts);
            Expression::As { expr: e, target }
        }
        other => other,
    };
    let nh = exprs.append(cloned_expr, span);
    pre_stmts.push(Statement::Emit(Range::new_from_bounds(nh, nh)));
    memo.insert(h, nh);
    nh
}

/// Collect all `LocalVariable` and `GlobalVariable` handles written via `Statement::Store` inside a block.
fn collect_stored_vars(
    block: &[Statement],
    exprs: &Arena<Expression>,
    out_locals: &mut HashSet<Handle<LocalVariable>>,
    out_globals: &mut HashSet<Handle<naga::GlobalVariable>>,
) {
    for st in block {
        match st {
            Statement::Store { pointer, .. } => {
                let mut cur = *pointer;
                loop {
                    match exprs[cur] {
                        Expression::LocalVariable(lv) => {
                            out_locals.insert(lv);
                            break;
                        }
                        Expression::GlobalVariable(gv) => {
                            out_globals.insert(gv);
                            break;
                        }
                        Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                            cur = base;
                        }
                        _ => break,
                    }
                }
            }
            Statement::Block(b) => collect_stored_vars(b, exprs, out_locals, out_globals),
            Statement::If { accept, reject, .. } => {
                collect_stored_vars(accept, exprs, out_locals, out_globals);
                collect_stored_vars(reject, exprs, out_locals, out_globals);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_stored_vars(&c.body, exprs, out_locals, out_globals);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_stored_vars(body, exprs, out_locals, out_globals);
                collect_stored_vars(continuing, exprs, out_locals, out_globals);
            }
            _ => {}
        }
    }
}

/// Collect all `ImageSample` and `Derivative` (`dFdx`/`dFdy`/`fwidth`) handles emitted inside a non-uniform block.
fn collect_non_uniform_ops(
    block: &[Statement],
    exprs: &Arena<Expression>,
    out_samples: &mut Vec<Handle<Expression>>,
    out_derivs: &mut Vec<Handle<Expression>>,
) {
    for st in block {
        match st {
            Statement::Emit(range) => {
                for h in range.clone() {
                    match exprs[h] {
                        Expression::ImageSample {
                            gather: None,
                            level: SampleLevel::Auto | SampleLevel::Bias(_),
                            ..
                        } => out_samples.push(h),
                        Expression::Derivative { .. } => out_derivs.push(h),
                        _ => {}
                    }
                }
            }
            Statement::Block(b) => collect_non_uniform_ops(b, exprs, out_samples, out_derivs),
            Statement::If { accept, reject, .. } => {
                collect_non_uniform_ops(accept, exprs, out_samples, out_derivs);
                collect_non_uniform_ops(reject, exprs, out_samples, out_derivs);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_non_uniform_ops(&c.body, exprs, out_samples, out_derivs);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_non_uniform_ops(body, exprs, out_samples, out_derivs);
                collect_non_uniform_ops(continuing, exprs, out_samples, out_derivs);
            }
            _ => {}
        }
    }
}

fn block_contains_early_exit(block: &[Statement]) -> bool {
    for st in block {
        match st {
            Statement::Kill | Statement::Return { .. } => return true,
            Statement::Block(b) => {
                if block_contains_early_exit(b) {
                    return true;
                }
            }
            Statement::If { accept, reject, .. } => {
                if block_contains_early_exit(accept) || block_contains_early_exit(reject) {
                    return true;
                }
            }
            Statement::Switch { cases, .. } => {
                if cases.iter().any(|c| block_contains_early_exit(&c.body)) {
                    return true;
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                if block_contains_early_exit(body) || block_contains_early_exit(continuing) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Walk a function's top-level statements:
/// - Always lower `depth_ref: Some(_)` (`sampler2DShadow`) `Auto`/`Bias` samples to `SampleLevel::Zero`
///   (`textureSampleCompareLevel(..., 0.0)`), which is bit-exact for single-mip shadow maps and always
///   legal in non-uniform control flow (even inside helper functions like `floatShadow`).
/// - Whenever an `If`, `Loop`, or `Switch` contains an implicit-derivative `ImageSample` or `Derivative`
///   (`fwidth`/`dFdx`/`dFdy`), OR one appears after a conditional `discard`/`return`, hoist into uniform
///   control flow or fall back to `SampleLevel::Zero` / typed zero.
fn legalize_function_samples(func: &mut Function, allow_hoist_grad: bool) -> (u32, u32, u32) {
    let mut total = 0u32;
    let mut hoisted = 0u32;
    let mut zeroed = 0u32;

    // 0. Unconditionally convert ALL `depth_ref: Some(_)` Auto/Bias samples to SampleLevel::Zero
    //    (`textureSampleCompare` -> `textureSampleCompareLevel`). Depth maps have only mip 0, so
    //    this preserves exact hardware PCF while guaranteeing WGSL uniformity legality everywhere!
    for (_, expr) in func.expressions.iter_mut() {
        if let Expression::ImageSample {
            gather: None,
            depth_ref: Some(_),
            ref mut level,
            ..
        } = *expr
        {
            if matches!(*level, SampleLevel::Auto | SampleLevel::Bias(_)) {
                *level = SampleLevel::Zero;
                total += 1;
                zeroed += 1;
            }
        }
    }

    // Map LocalVariable handle -> its `Expression::LocalVariable(lv)` handle in `func.expressions`
    let mut local_var_expr: HashMap<Handle<LocalVariable>, Handle<Expression>> = HashMap::new();
    for (h, e) in func.expressions.iter() {
        if let Expression::LocalVariable(lv) = *e {
            local_var_expr.insert(lv, h);
        }
    }

    let mut top_emitted: HashSet<Handle<Expression>> = HashSet::new();
    let mut top_initialized_locals: HashSet<Handle<LocalVariable>> = HashSet::new();

    // Track first top-level non-uniform statement containing `discard` or `return` so any subsequent
    // top-level `ImageSample` / `Derivative` is legalized under WebGPU 1.0 uniformity rules.
    let mut first_exit_idx: Option<usize> = None;
    let mut pre_exit_emitted: HashSet<Handle<Expression>> = HashSet::new();
    let mut pre_exit_init_locals: HashSet<Handle<LocalVariable>> = HashSet::new();

    // Planned insertions before each top-level statement index: BTreeMap<stmt_idx, Vec<Statement>>
    let mut insertions: std::collections::BTreeMap<usize, Vec<Statement>> = std::collections::BTreeMap::new();
    let mut alias_map: HashMap<Handle<Expression>, Handle<Expression>> = HashMap::new();
    let mut seen_samples: HashSet<Handle<Expression>> = HashSet::new();
    let mut seen_derivs: HashSet<Handle<Expression>> = HashSet::new();
    let empty_block_locals: HashMap<Handle<LocalVariable>, Handle<Expression>> = HashMap::new();

    let body_len = func.body.len();
    for top_idx in 0..body_len {
        let is_non_uniform_root = matches!(
            func.body[top_idx],
            Statement::If { .. } | Statement::Loop { .. } | Statement::Switch { .. }
        );

        let stmt_has_exit = is_non_uniform_root && block_contains_early_exit(&func.body[top_idx..=top_idx]);
        if first_exit_idx.is_none() && stmt_has_exit {
            first_exit_idx = Some(top_idx);
            pre_exit_emitted = top_emitted.clone();
            pre_exit_init_locals = top_initialized_locals.clone();
        }

        if !is_non_uniform_root {
            // If we already passed a conditional `discard`/`return`, any top-level Auto/Bias ImageSample
            // or Derivative here is in non-uniform control flow under WebGPU 1.0 uniformity rules!
            if let Some(exit_idx) = first_exit_idx {
                if let Statement::Emit(range) = &func.body[top_idx] {
                    let mut post_exit_samples = Vec::new();
                    let mut post_exit_derivs = Vec::new();
                    for h in range.clone() {
                        match func.expressions[h] {
                            Expression::ImageSample {
                                gather: None,
                                level: SampleLevel::Auto | SampleLevel::Bias(_),
                                ..
                            } => post_exit_samples.push(h),
                            Expression::Derivative { .. } => post_exit_derivs.push(h),
                            _ => {}
                        }
                    }
                    if !post_exit_samples.is_empty() || !post_exit_derivs.is_empty() {
                        let mut mutated_since_exit_l = HashSet::new();
                        let mut mutated_since_exit_g = HashSet::new();
                        collect_stored_vars(
                            &func.body[exit_idx..=top_idx],
                            &func.expressions,
                            &mut mutated_since_exit_l,
                            &mut mutated_since_exit_g,
                        );
                        let mut clone_memo = HashMap::new();
                        let pre_stmts = insertions.entry(exit_idx).or_default();
                        for sh in post_exit_samples {
                            if !seen_samples.insert(sh) {
                                continue;
                            }
                            let (coord, has_depth_ref) = match func.expressions[sh] {
                                Expression::ImageSample {
                                    coordinate,
                                    depth_ref,
                                    ..
                                } => (coordinate, depth_ref.is_some()),
                                _ => continue,
                            };
                            let span = func.expressions.get_span(sh);
                            if allow_hoist_grad
                                && !has_depth_ref
                                && can_clone_coord_to_top(
                                    coord,
                                    &func.expressions,
                                    &pre_exit_emitted,
                                    &pre_exit_init_locals,
                                    &mutated_since_exit_l,
                                    &mutated_since_exit_g,
                                    &empty_block_locals,
                                )
                            {
                                let top_coord = clone_expr_to_top(
                                    coord,
                                    &mut func.expressions,
                                    &pre_exit_emitted,
                                    &empty_block_locals,
                                    &mut clone_memo,
                                    pre_stmts,
                                );
                                let dx = func.expressions.append(
                                    Expression::Derivative {
                                        axis: DerivativeAxis::X,
                                        ctrl: DerivativeControl::None,
                                        expr: top_coord,
                                    },
                                    span,
                                );
                                let dy = func.expressions.append(
                                    Expression::Derivative {
                                        axis: DerivativeAxis::Y,
                                        ctrl: DerivativeControl::None,
                                        expr: top_coord,
                                    },
                                    span,
                                );
                                pre_stmts.push(Statement::Emit(Range::new_from_bounds(dx, dy)));
                                if let Expression::ImageSample { ref mut level, .. } = func.expressions[sh] {
                                    *level = SampleLevel::Gradient { x: dx, y: dy };
                                }
                                total += 1;
                                hoisted += 1;
                            } else {
                                if let Expression::ImageSample { ref mut level, .. } = func.expressions[sh] {
                                    *level = SampleLevel::Zero;
                                }
                                total += 1;
                                zeroed += 1;
                            }
                        }
                        for dh in post_exit_derivs {
                            if !seen_derivs.insert(dh) {
                                continue;
                            }
                            let (axis, ctrl, arg) = match func.expressions[dh] {
                                Expression::Derivative { axis, ctrl, expr } => (axis, ctrl, expr),
                                _ => continue,
                            };
                            let span = func.expressions.get_span(dh);
                            if allow_hoist_grad
                                && can_clone_coord_to_top(
                                    arg,
                                    &func.expressions,
                                    &pre_exit_emitted,
                                    &pre_exit_init_locals,
                                    &mutated_since_exit_l,
                                    &mutated_since_exit_g,
                                    &empty_block_locals,
                                )
                            {
                                let top_arg = clone_expr_to_top(
                                    arg,
                                    &mut func.expressions,
                                    &pre_exit_emitted,
                                    &empty_block_locals,
                                    &mut clone_memo,
                                    pre_stmts,
                                );
                                let hd = func.expressions.append(
                                    Expression::Derivative {
                                        axis,
                                        ctrl,
                                        expr: top_arg,
                                    },
                                    span,
                                );
                                pre_stmts.push(Statement::Emit(Range::new_from_bounds(hd, hd)));
                                alias_map.insert(dh, hd);
                                total += 1;
                                hoisted += 1;
                            } else {
                                func.expressions[dh] = Expression::Binary {
                                    op: BinaryOperator::Subtract,
                                    left: arg,
                                    right: arg,
                                };
                                total += 1;
                                zeroed += 1;
                            }
                        }
                    }
                }
            }

            // Track expressions emitted and locals stored at top-level uniform control flow
            match &func.body[top_idx] {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        top_emitted.insert(h);
                    }
                }
                Statement::Store { pointer, .. } => {
                    if let Expression::LocalVariable(lv) = func.expressions[*pointer] {
                        top_initialized_locals.insert(lv);
                    }
                }
                Statement::Block(b) => {
                    let mut samples = Vec::new();
                    let mut derivs = Vec::new();
                    collect_non_uniform_in_plain_block(b, &func.expressions, &mut samples, &mut derivs);
                    for sh in samples {
                        if seen_samples.insert(sh) {
                            if let Expression::ImageSample { ref mut level, .. } = func.expressions[sh] {
                                *level = SampleLevel::Zero;
                                total += 1;
                                zeroed += 1;
                            }
                        }
                    }
                    for dh in derivs {
                        if seen_derivs.insert(dh) {
                            if let Expression::Derivative { expr, .. } = func.expressions[dh] {
                                func.expressions[dh] = Expression::Binary {
                                    op: BinaryOperator::Subtract,
                                    left: expr,
                                    right: expr,
                                };
                                total += 1;
                                zeroed += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
            continue;
        }

        // Collect all non-uniform ImageSample and Derivative handles inside this top-level If/Loop/Switch
        let hoist_target_idx = first_exit_idx.unwrap_or(top_idx);
        let eff_top_emitted = if first_exit_idx.is_some() {
            &pre_exit_emitted
        } else {
            &top_emitted
        };
        let eff_top_init_locals = if first_exit_idx.is_some() {
            &pre_exit_init_locals
        } else {
            &top_initialized_locals
        };

        let mut samples = Vec::new();
        let mut derivs = Vec::new();
        let mut mutated_locals = HashSet::new();
        let mut mutated_globals = HashSet::new();
        collect_stored_vars(
            &func.body[hoist_target_idx..=top_idx],
            &func.expressions,
            &mut mutated_locals,
            &mut mutated_globals,
        );
        let block_single_locals = if first_exit_idx.is_none() {
            collect_single_store_block_locals(
                &func.body[top_idx..=top_idx],
                &func.expressions,
                eff_top_init_locals,
            )
        } else {
            HashMap::new()
        };
        collect_non_uniform_ops(
            &func.body[top_idx..=top_idx],
            &func.expressions,
            &mut samples,
            &mut derivs,
        );

        if samples.is_empty() && derivs.is_empty() {
            continue;
        }

        let mut pre_stmts: Vec<Statement> = Vec::new();
        let mut clone_memo: HashMap<Handle<Expression>, Handle<Expression>> = HashMap::new();
        let mut hoisted_by_expr: HashMap<Handle<Expression>, (Handle<Expression>, Handle<Expression>)> =
            HashMap::new();
        let mut hoisted_by_local: HashMap<Handle<LocalVariable>, (Handle<Expression>, Handle<Expression>)> =
            HashMap::new();

        for sh in samples {
            if !seen_samples.insert(sh) {
                continue;
            }
            let (coord, has_depth_ref) = match func.expressions[sh] {
                Expression::ImageSample {
                    coordinate,
                    depth_ref,
                    ..
                } => (coordinate, depth_ref.is_some()),
                _ => continue,
            };

            let span = func.expressions.get_span(sh);

            // Case 1: Depth comparison sample or helper function -> SampleLevel::Zero
            if !allow_hoist_grad || has_depth_ref {
                if let Expression::ImageSample { ref mut level, .. } = func.expressions[sh] {
                    *level = SampleLevel::Zero;
                }
                total += 1;
                zeroed += 1;
                continue;
            }

            // Case 2A: Coordinate expression depends only on read-only varyings/uniforms/top-level values
            if can_clone_coord_to_top(
                coord,
                &func.expressions,
                eff_top_emitted,
                eff_top_init_locals,
                &mutated_locals,
                &mutated_globals,
                &block_single_locals,
            ) {
                let (ddx, ddy) = *hoisted_by_expr.entry(coord).or_insert_with(|| {
                    let top_coord = clone_expr_to_top(
                        coord,
                        &mut func.expressions,
                        eff_top_emitted,
                        &block_single_locals,
                        &mut clone_memo,
                        &mut pre_stmts,
                    );
                    let dx = func.expressions.append(
                        Expression::Derivative {
                            axis: DerivativeAxis::X,
                            ctrl: DerivativeControl::None,
                            expr: top_coord,
                        },
                        span,
                    );
                    let dy = func.expressions.append(
                        Expression::Derivative {
                            axis: DerivativeAxis::Y,
                            ctrl: DerivativeControl::None,
                            expr: top_coord,
                        },
                        span,
                    );
                    pre_stmts.push(Statement::Emit(Range::new_from_bounds(dx, dy)));
                    (dx, dy)
                });
                if let Expression::ImageSample { ref mut level, .. } = func.expressions[sh] {
                    *level = SampleLevel::Gradient { x: ddx, y: ddy };
                }
                total += 1;
                hoisted += 1;
                continue;
            }

            // Case 2B: Parallax raymarch pattern — coordinate is `Load(LocalVariable(lv))`
            // where `lv` was initialized before the loop/kill.
            let pre_loop_lv = match func.expressions[coord] {
                Expression::Load { pointer } => match func.expressions[pointer] {
                    Expression::LocalVariable(lv) if eff_top_init_locals.contains(&lv) => Some(lv),
                    _ => None,
                },
                _ => None,
            };

            if let Some(lv) = pre_loop_lv {
                if let Some(&lv_expr) = local_var_expr.get(&lv) {
                    let (ddx, ddy) = *hoisted_by_local.entry(lv).or_insert_with(|| {
                        let init_load = func
                            .expressions
                            .append(Expression::Load { pointer: lv_expr }, span);
                        let dx = func.expressions.append(
                            Expression::Derivative {
                                axis: DerivativeAxis::X,
                                ctrl: DerivativeControl::None,
                                expr: init_load,
                            },
                            span,
                        );
                        let dy = func.expressions.append(
                            Expression::Derivative {
                                axis: DerivativeAxis::Y,
                                ctrl: DerivativeControl::None,
                                expr: init_load,
                            },
                            span,
                        );
                        pre_stmts.push(Statement::Emit(Range::new_from_bounds(init_load, dy)));
                        (dx, dy)
                    });
                    if let Expression::ImageSample { ref mut level, .. } = func.expressions[sh] {
                        *level = SampleLevel::Gradient { x: ddx, y: ddy };
                    }
                    total += 1;
                    hoisted += 1;
                    continue;
                }
            }

            // Case 2C: Fallback to SampleLevel::Zero (guaranteed uniform-control-flow legal!)
            if let Expression::ImageSample { ref mut level, .. } = func.expressions[sh] {
                *level = SampleLevel::Zero;
            }
            total += 1;
            zeroed += 1;
        }

        // Legalize non-uniform `fwidth`/`dFdx`/`dFdy` (`Expression::Derivative`) inside this block
        for dh in derivs {
            if !seen_derivs.insert(dh) {
                continue;
            }
            let (axis, ctrl, arg) = match func.expressions[dh] {
                Expression::Derivative { axis, ctrl, expr } => (axis, ctrl, expr),
                _ => continue,
            };
            let span = func.expressions.get_span(dh);
            if allow_hoist_grad
                && can_clone_coord_to_top(
                    arg,
                    &func.expressions,
                    eff_top_emitted,
                    eff_top_init_locals,
                    &mutated_locals,
                    &mutated_globals,
                    &block_single_locals,
                )
            {
                let top_arg = clone_expr_to_top(
                    arg,
                    &mut func.expressions,
                    eff_top_emitted,
                    &block_single_locals,
                    &mut clone_memo,
                    &mut pre_stmts,
                );
                let hd = func.expressions.append(
                    Expression::Derivative {
                        axis,
                        ctrl,
                        expr: top_arg,
                    },
                    span,
                );
                pre_stmts.push(Statement::Emit(Range::new_from_bounds(hd, hd)));
                alias_map.insert(dh, hd);
                total += 1;
                hoisted += 1;
            } else {
                func.expressions[dh] = Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: arg,
                    right: arg,
                };
                total += 1;
                zeroed += 1;
            }
        }

        if !pre_stmts.is_empty() {
            insertions.entry(hoist_target_idx).or_default().extend(pre_stmts);
        }
    }

    // Apply pre-block Emit insertions in reverse order so indices stay valid
    let did_insert = !insertions.is_empty() || !alias_map.is_empty();
    for (idx, stmts) in insertions.into_iter().rev() {
        let mut new_block = naga::Block::new();
        let old = std::mem::take(&mut func.body);
        for (i, (st, span)) in old.span_into_iter().enumerate() {
            if i == idx {
                for ps in &stmts {
                    new_block.push(ps.clone(), span);
                }
            }
            new_block.push(st, span);
        }
        func.body = new_block;
    }

    // Re-pack `func.expressions` in exact statement execution order so every hoisted
    // `dpdx`/`dpdy`/`fwidth` handle strictly precedes the statements that reference it
    // (required by Naga's topological arena invariant and `naga::compact`).
    if did_insert {
        rebuild_expressions_in_exec_order(func, &alias_map);
    }

    (total, hoisted, zeroed)
}

fn remap_h(h: Handle<Expression>, map: &HashMap<Handle<Expression>, Handle<Expression>>) -> Handle<Expression> {
    *map.get(&h).unwrap_or(&h)
}

fn remap_opt_h(
    opt: Option<Handle<Expression>>,
    map: &HashMap<Handle<Expression>, Handle<Expression>>,
) -> Option<Handle<Expression>> {
    opt.map(|h| remap_h(h, map))
}

fn remap_expr(expr: Expression, map: &HashMap<Handle<Expression>, Handle<Expression>>) -> Expression {
    match expr {
        Expression::Access { base, index } => Expression::Access {
            base: remap_h(base, map),
            index: remap_h(index, map),
        },
        Expression::AccessIndex { base, index } => Expression::AccessIndex {
            base: remap_h(base, map),
            index,
        },
        Expression::Splat { size, value } => Expression::Splat {
            size,
            value: remap_h(value, map),
        },
        Expression::Swizzle {
            size,
            vector,
            pattern,
        } => Expression::Swizzle {
            size,
            vector: remap_h(vector, map),
            pattern,
        },
        Expression::Compose { ty, components } => Expression::Compose {
            ty,
            components: components.into_iter().map(|c| remap_h(c, map)).collect(),
        },
        Expression::Load { pointer } => Expression::Load {
            pointer: remap_h(pointer, map),
        },
        Expression::ImageSample {
            image,
            sampler,
            gather,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            clamp_to_edge,
        } => Expression::ImageSample {
            image: remap_h(image, map),
            sampler: remap_h(sampler, map),
            gather,
            coordinate: remap_h(coordinate, map),
            array_index: remap_opt_h(array_index, map),
            offset: remap_opt_h(offset, map),
            level: match level {
                SampleLevel::Auto => SampleLevel::Auto,
                SampleLevel::Zero => SampleLevel::Zero,
                SampleLevel::Exact(e) => SampleLevel::Exact(remap_h(e, map)),
                SampleLevel::Bias(e) => SampleLevel::Bias(remap_h(e, map)),
                SampleLevel::Gradient { x, y } => SampleLevel::Gradient {
                    x: remap_h(x, map),
                    y: remap_h(y, map),
                },
            },
            depth_ref: remap_opt_h(depth_ref, map),
            clamp_to_edge,
        },
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => Expression::ImageLoad {
            image: remap_h(image, map),
            coordinate: remap_h(coordinate, map),
            array_index: remap_opt_h(array_index, map),
            sample: remap_opt_h(sample, map),
            level: remap_opt_h(level, map),
        },
        Expression::ImageQuery { image, query } => Expression::ImageQuery {
            image: remap_h(image, map),
            query: match query {
                naga::ImageQuery::Size { level } => naga::ImageQuery::Size {
                    level: remap_opt_h(level, map),
                },
                other => other,
            },
        },
        Expression::Unary { op, expr } => Expression::Unary {
            op,
            expr: remap_h(expr, map),
        },
        Expression::Binary { op, left, right } => Expression::Binary {
            op,
            left: remap_h(left, map),
            right: remap_h(right, map),
        },
        Expression::Select {
            condition,
            accept,
            reject,
        } => Expression::Select {
            condition: remap_h(condition, map),
            accept: remap_h(accept, map),
            reject: remap_h(reject, map),
        },
        Expression::Derivative { axis, ctrl, expr } => Expression::Derivative {
            axis,
            ctrl,
            expr: remap_h(expr, map),
        },
        Expression::Relational { fun, argument } => Expression::Relational {
            fun,
            argument: remap_h(argument, map),
        },
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => Expression::Math {
            fun,
            arg: remap_h(arg, map),
            arg1: remap_opt_h(arg1, map),
            arg2: remap_opt_h(arg2, map),
            arg3: remap_opt_h(arg3, map),
        },
        Expression::As { expr, target } => Expression::As {
            expr: remap_h(expr, map),
            target,
        },
        Expression::ArrayLength(e) => Expression::ArrayLength(remap_h(e, map)),
        other => other,
    }
}

/// Rebuild `func.expressions` in exact execution order so every emitted expression
/// strictly follows all of its operand handles. Expressions in `alias_map` are skipped
/// during emission and remapped to their already-emitted hoisted targets.
fn rebuild_expressions_in_exec_order(
    func: &mut Function,
    alias_map: &HashMap<Handle<Expression>, Handle<Expression>>,
) {
    let old_exprs = std::mem::take(&mut func.expressions);
    let mut new_exprs = Arena::new();
    let mut map: HashMap<Handle<Expression>, Handle<Expression>> = HashMap::new();

    // 1. Copy all pre-emitted expressions first (Literal, Constant, GlobalVariable, LocalVariable, etc.)
    for (h, e) in old_exprs.iter() {
        if is_pre_emitted(e) {
            let nh = new_exprs.append(e.clone(), old_exprs.get_span(h));
            map.insert(h, nh);
        }
    }

    // 2. Walk statements in execution order, copying emitted expressions & remapping all handles
    fn walk_block(
        block: &mut naga::Block,
        old_exprs: &Arena<Expression>,
        new_exprs: &mut Arena<Expression>,
        map: &mut HashMap<Handle<Expression>, Handle<Expression>>,
        alias_map: &HashMap<Handle<Expression>, Handle<Expression>>,
    ) {
        let old = std::mem::take(block);
        let mut out = naga::Block::new();
        for (mut st, span) in old.span_into_iter() {
            match &mut st {
                Statement::Emit(range) => {
                    let mut first: Option<Handle<Expression>> = None;
                    let mut last: Option<Handle<Expression>> = None;
                    for h in range.clone() {
                        if let Some(&target) = alias_map.get(&h) {
                            if let (Some(f), Some(l)) = (first.take(), last.take()) {
                                out.push(Statement::Emit(Range::new_from_bounds(f, l)), span);
                            }
                            if let Some(&mapped_target) = map.get(&target) {
                                map.insert(h, mapped_target);
                            }
                            continue;
                        }
                        if map.contains_key(&h) {
                            if let (Some(f), Some(l)) = (first.take(), last.take()) {
                                out.push(Statement::Emit(Range::new_from_bounds(f, l)), span);
                            }
                            continue;
                        }
                        let remapped = remap_expr(old_exprs[h].clone(), map);
                        let nh = new_exprs.append(remapped, old_exprs.get_span(h));
                        map.insert(h, nh);
                        if first.is_none() {
                            first = Some(nh);
                        }
                        last = Some(nh);
                    }
                    if let (Some(f), Some(l)) = (first, last) {
                        out.push(Statement::Emit(Range::new_from_bounds(f, l)), span);
                    }
                }
                Statement::Block(b) => {
                    walk_block(b, old_exprs, new_exprs, map, alias_map);
                    out.push(st, span);
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    *condition = remap_h(*condition, map);
                    walk_block(accept, old_exprs, new_exprs, map, alias_map);
                    walk_block(reject, old_exprs, new_exprs, map, alias_map);
                    out.push(st, span);
                }
                Statement::Switch { selector, cases } => {
                    *selector = remap_h(*selector, map);
                    for c in cases.iter_mut() {
                        walk_block(&mut c.body, old_exprs, new_exprs, map, alias_map);
                    }
                    out.push(st, span);
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    walk_block(body, old_exprs, new_exprs, map, alias_map);
                    walk_block(continuing, old_exprs, new_exprs, map, alias_map);
                    *break_if = remap_opt_h(*break_if, map);
                    out.push(st, span);
                }
                Statement::Store { pointer, value } => {
                    *pointer = remap_h(*pointer, map);
                    *value = remap_h(*value, map);
                    out.push(st, span);
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    *image = remap_h(*image, map);
                    *coordinate = remap_h(*coordinate, map);
                    *array_index = remap_opt_h(*array_index, map);
                    *value = remap_h(*value, map);
                    out.push(st, span);
                }
                Statement::Call {
                    arguments, result, ..
                } => {
                    for a in arguments.iter_mut() {
                        *a = remap_h(*a, map);
                    }
                    if let Some(rh) = *result {
                        let remapped = remap_expr(old_exprs[rh].clone(), map);
                        let nh = new_exprs.append(remapped, old_exprs.get_span(rh));
                        map.insert(rh, nh);
                        *result = Some(nh);
                    }
                    out.push(st, span);
                }
                Statement::Return { value } => {
                    *value = remap_opt_h(*value, map);
                    out.push(st, span);
                }
                Statement::Atomic {
                    pointer,
                    value,
                    result,
                    ..
                } => {
                    *pointer = remap_h(*pointer, map);
                    *value = remap_h(*value, map);
                    if let Some(rh) = *result {
                        let remapped = remap_expr(old_exprs[rh].clone(), map);
                        let nh = new_exprs.append(remapped, old_exprs.get_span(rh));
                        map.insert(rh, nh);
                        *result = Some(nh);
                    }
                    out.push(st, span);
                }
                Statement::WorkGroupUniformLoad { pointer, result } => {
                    *pointer = remap_h(*pointer, map);
                    let remapped = remap_expr(old_exprs[*result].clone(), map);
                    let nh = new_exprs.append(remapped, old_exprs.get_span(*result));
                    map.insert(*result, nh);
                    *result = nh;
                    out.push(st, span);
                }
                _ => out.push(st, span),
            }
        }
        *block = out;
    }

    walk_block(&mut func.body, &old_exprs, &mut new_exprs, &mut map, alias_map);

    // 3. Remap `local_variables` initializers and `named_expressions` metadata
    for (_, lv) in func.local_variables.iter_mut() {
        lv.init = remap_opt_h(lv.init, &map);
    }
    let old_named = std::mem::take(&mut func.named_expressions);
    for (h, name) in old_named {
        if let Some(&nh) = map.get(&h) {
            func.named_expressions.insert(nh, name);
        }
    }

    func.expressions = new_exprs;
}

fn collect_non_uniform_in_plain_block(
    block: &[Statement],
    exprs: &Arena<Expression>,
    out_samples: &mut Vec<Handle<Expression>>,
    out_derivs: &mut Vec<Handle<Expression>>,
) {
    for st in block {
        match st {
            Statement::Block(b) => collect_non_uniform_in_plain_block(b, exprs, out_samples, out_derivs),
            Statement::If { .. } | Statement::Loop { .. } | Statement::Switch { .. } => {
                collect_non_uniform_ops(std::slice::from_ref(st), exprs, out_samples, out_derivs);
            }
            _ => {}
        }
    }
}

/// Remap `BuiltIn::FragDepth` return value from OpenGL `[0..1]` to Reversed-Z `[1..0]` (`1.0 - depth`).
fn remap_frag_depth_reversed_z(func: &mut Function, types: &naga::UniqueArena<naga::Type>) -> bool {
    let Some(res) = func.result.clone() else {
        return false;
    };

    let direct_depth = matches!(res.binding, Some(naga::Binding::BuiltIn(BuiltIn::FragDepth)));
    let struct_depth_member: Option<(Handle<naga::Type>, usize, usize)> = if !direct_depth {
        match &types[res.ty].inner {
            TypeInner::Struct { members, .. } => members
                .iter()
                .position(|m| matches!(m.binding, Some(naga::Binding::BuiltIn(BuiltIn::FragDepth))))
                .map(|idx| (res.ty, idx, members.len())),
            _ => None,
        }
    } else {
        None
    };

    if !direct_depth && struct_depth_member.is_none() {
        return false;
    }

    let mut remapped_any = false;
    rewrite_returns_in_block(
        &mut func.body,
        &mut func.expressions,
        &mut |ret_val, exprs| {
            remapped_any = true;
            let span = Span::UNDEFINED;
            // Append Literal(1.0) FIRST so the subsequent Emit range contains ONLY non-literal handles!
            let one = exprs.append(Expression::Literal(Literal::F32(1.0)), span);
            if direct_depth {
                let sub = exprs.append(
                    Expression::Binary {
                        op: BinaryOperator::Subtract,
                        left: one,
                        right: ret_val,
                    },
                    span,
                );
                (vec![Statement::Emit(Range::new_from_bounds(sub, sub))], sub)
            } else {
                let (sty, depth_idx, member_count) = struct_depth_member.unwrap();
                let mut comps = Vec::with_capacity(member_count);
                let mut first_emit = None;
                for k in 0..member_count {
                    let elem = exprs.append(
                        Expression::AccessIndex {
                            base: ret_val,
                            index: k as u32,
                        },
                        span,
                    );
                    if first_emit.is_none() {
                        first_emit = Some(elem);
                    }
                    comps.push(elem);
                }
                let sub = exprs.append(
                    Expression::Binary {
                        op: BinaryOperator::Subtract,
                        left: one,
                        right: comps[depth_idx],
                    },
                    span,
                );
                comps[depth_idx] = sub;
                let composed = exprs.append(
                    Expression::Compose {
                        ty: sty,
                        components: comps,
                    },
                    span,
                );
                (
                    vec![Statement::Emit(Range::new_from_bounds(
                        first_emit.unwrap(),
                        composed,
                    ))],
                    composed,
                )
            }
        },
    );
    remapped_any
}

fn rewrite_returns_in_block<F>(
    block: &mut naga::Block,
    exprs: &mut Arena<Expression>,
    make_replacement: &mut F,
) where
    F: FnMut(Handle<Expression>, &mut Arena<Expression>) -> (Vec<Statement>, Handle<Expression>),
{
    let old = std::mem::take(block);
    let mut new_block = naga::Block::new();
    for (mut st, span) in old.span_into_iter() {
        match &mut st {
            Statement::Return { value: Some(val) } => {
                let (pre, new_val) = make_replacement(*val, exprs);
                for p in pre {
                    new_block.push(p, span);
                }
                new_block.push(
                    Statement::Return {
                        value: Some(new_val),
                    },
                    span,
                );
            }
            Statement::Block(b) => {
                rewrite_returns_in_block(b, exprs, make_replacement);
                new_block.push(st, span);
            }
            Statement::If { accept, reject, .. } => {
                rewrite_returns_in_block(accept, exprs, make_replacement);
                rewrite_returns_in_block(reject, exprs, make_replacement);
                new_block.push(st, span);
            }
            Statement::Switch { cases, .. } => {
                for c in cases.iter_mut() {
                    rewrite_returns_in_block(&mut c.body, exprs, make_replacement);
                }
                new_block.push(st, span);
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                rewrite_returns_in_block(body, exprs, make_replacement);
                rewrite_returns_in_block(continuing, exprs, make_replacement);
                new_block.push(st, span);
            }
            _ => new_block.push(st, span),
        }
    }
    *block = new_block;
}

/// Splat scalar operands when Naga's GLSL frontend produces `Vector op Scalar` / `Scalar op Vector`
/// for `BinaryOperator::Modulo` or bitwise integer ops (valid in GLSL ES 300, rejected by Naga validator).
fn legalize_module_vec_scalar_binary(module: &mut naga::Module) {
    let gctx = naga::proc::GlobalCtx {
        types: &module.types,
        constants: &module.constants,
        overrides: &module.overrides,
        global_expressions: &module.global_expressions,
    };
    let func_handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    for fh in func_handles {
        let mut func = std::mem::take(&mut module.functions[fh]);
        legalize_fn_vec_scalar_binary(&mut func, &module.global_variables, &module.functions, &gctx);
        module.functions[fh] = func;
    }
    for ep in module.entry_points.iter_mut() {
        legalize_fn_vec_scalar_binary(&mut ep.function, &module.global_variables, &module.functions, &gctx);
    }
}

fn resolve_expr_vec_size(
    h: Handle<Expression>,
    func: &Function,
    gvars: &Arena<naga::GlobalVariable>,
    funcs: &Arena<Function>,
    gctx: &naga::proc::GlobalCtx<'_>,
) -> Option<Option<VectorSize>> {
    // Returns Some(Some(size)) for Vector, Some(None) for Scalar, None if unknown
    match &func.expressions[h] {
        Expression::Literal(_) => Some(None),
        Expression::Constant(c) => match gctx.types[gctx.constants[*c].ty].inner {
            TypeInner::Vector { size, .. } => Some(Some(size)),
            TypeInner::Scalar(_) => Some(None),
            _ => None,
        },
        Expression::ZeroValue(ty) | Expression::Compose { ty, .. } => match gctx.types[*ty].inner {
            TypeInner::Vector { size, .. } => Some(Some(size)),
            TypeInner::Scalar(_) => Some(None),
            _ => None,
        },
        Expression::Splat { size, .. } => Some(Some(*size)),
        Expression::Swizzle { size, .. } => Some(Some(*size)),
        Expression::AccessIndex { .. } | Expression::Access { .. } => Some(None),
        Expression::FunctionArgument(idx) => {
            let arg = func.arguments.get(*idx as usize)?;
            match gctx.types[arg.ty].inner {
                TypeInner::Vector { size, .. } => Some(Some(size)),
                TypeInner::Scalar(_) => Some(None),
                _ => None,
            }
        }
        Expression::Load { pointer } => match &func.expressions[*pointer] {
            Expression::LocalVariable(lv) => match gctx.types[func.local_variables[*lv].ty].inner {
                TypeInner::Vector { size, .. } => Some(Some(size)),
                TypeInner::Scalar(_) => Some(None),
                _ => None,
            },
            Expression::GlobalVariable(gv) => match gctx.types[gvars[*gv].ty].inner {
                TypeInner::Vector { size, .. } => Some(Some(size)),
                TypeInner::Scalar(_) => Some(None),
                _ => None,
            },
            _ => None,
        },
        Expression::CallResult(fh) => {
            let res = funcs.try_get(*fh).ok()?.result.as_ref()?;
            match gctx.types[res.ty].inner {
                TypeInner::Vector { size, .. } => Some(Some(size)),
                TypeInner::Scalar(_) => Some(None),
                _ => None,
            }
        }
        Expression::Unary { expr, .. } | Expression::As { expr, .. } => {
            resolve_expr_vec_size(*expr, func, gvars, funcs, gctx)
        }
        Expression::Binary { left, right, .. } => {
            let l = resolve_expr_vec_size(*left, func, gvars, funcs, gctx);
            let r = resolve_expr_vec_size(*right, func, gvars, funcs, gctx);
            match (l, r) {
                (Some(Some(s)), _) | (_, Some(Some(s))) => Some(Some(s)),
                (Some(None), Some(None)) => Some(None),
                _ => None,
            }
        }
        Expression::Select { accept, .. } | Expression::Math { arg: accept, .. } => {
            resolve_expr_vec_size(*accept, func, gvars, funcs, gctx)
        }
        _ => None,
    }
}

fn remap_expr_handles(expr: &mut Expression, remap: &[Handle<Expression>]) {
    let m = |h: &mut Handle<Expression>| {
        *h = remap[h.index()];
    };
    match expr {
        Expression::Access { base, index } => {
            m(base);
            m(index);
        }
        Expression::AccessIndex { base, .. } => m(base),
        Expression::Splat { value, .. } => m(value),
        Expression::Swizzle { vector, .. } => m(vector),
        Expression::Compose { components, .. } => {
            for c in components.iter_mut() {
                m(c);
            }
        }
        Expression::Load { pointer } => m(pointer),
        Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            m(image);
            m(sampler);
            m(coordinate);
            if let Some(a) = array_index {
                m(a);
            }
            if let Some(o) = offset {
                m(o);
            }
            match level {
                SampleLevel::Bias(b) | SampleLevel::Exact(b) => m(b),
                SampleLevel::Gradient { x, y } => {
                    m(x);
                    m(y);
                }
                _ => {}
            }
            if let Some(d) = depth_ref {
                m(d);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            m(image);
            m(coordinate);
            if let Some(a) = array_index {
                m(a);
            }
            if let Some(s) = sample {
                m(s);
            }
            if let Some(l) = level {
                m(l);
            }
        }
        Expression::ImageQuery { image, query } => {
            m(image);
            if let naga::ImageQuery::Size { level: Some(l) } = query {
                m(l);
            }
        }
        Expression::Unary { expr, .. } => m(expr),
        Expression::Binary { left, right, .. } => {
            m(left);
            m(right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            m(condition);
            m(accept);
            m(reject);
        }
        Expression::Derivative { expr, .. } => m(expr),
        Expression::Relational { argument, .. } => m(argument),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            m(arg);
            if let Some(a) = arg1 {
                m(a);
            }
            if let Some(a) = arg2 {
                m(a);
            }
            if let Some(a) = arg3 {
                m(a);
            }
        }
        Expression::As { expr, .. } => m(expr),
        Expression::ArrayLength(e) => m(e),
        _ => {}
    }
}

fn remap_block_handles(
    block: &mut naga::Block,
    remap: &[Handle<Expression>],
    splat_before: &HashMap<usize, Handle<Expression>>,
) {
    let m = |h: &mut Handle<Expression>| {
        *h = remap[h.index()];
    };
    for st in block.iter_mut() {
        match st {
            Statement::Emit(range) => {
                if let Some((first, last)) = range.first_and_last() {
                    let new_first = splat_before
                        .get(&first.index())
                        .copied()
                        .unwrap_or(remap[first.index()]);
                    let new_last = remap[last.index()];
                    *range = Range::new_from_bounds(new_first, new_last);
                }
            }
            Statement::Block(b) => remap_block_handles(b, remap, splat_before),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                m(condition);
                remap_block_handles(accept, remap, splat_before);
                remap_block_handles(reject, remap, splat_before);
            }
            Statement::Switch { selector, cases } => {
                m(selector);
                for c in cases.iter_mut() {
                    remap_block_handles(&mut c.body, remap, splat_before);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                remap_block_handles(body, remap, splat_before);
                remap_block_handles(continuing, remap, splat_before);
                if let Some(b) = break_if {
                    m(b);
                }
            }
            Statement::Return { value: Some(v) } => m(v),
            Statement::Store { pointer, value } => {
                m(pointer);
                m(value);
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                m(image);
                m(coordinate);
                if let Some(a) = array_index {
                    m(a);
                }
                m(value);
            }
            Statement::Atomic {
                pointer,
                value,
                result,
                ..
            } => {
                m(pointer);
                m(value);
                if let Some(r) = result {
                    m(r);
                }
            }
            Statement::Call {
                arguments, result, ..
            } => {
                for a in arguments.iter_mut() {
                    m(a);
                }
                if let Some(r) = result {
                    m(r);
                }
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                m(pointer);
                m(result);
            }
            _ => {}
        }
    }
}

fn legalize_fn_vec_scalar_binary(
    func: &mut Function,
    gvars: &Arena<naga::GlobalVariable>,
    funcs: &Arena<Function>,
    gctx: &naga::proc::GlobalCtx<'_>,
) {
    let mut patches: HashMap<usize, (bool, VectorSize, Handle<Expression>)> = HashMap::new();
    for (h, expr) in func.expressions.iter() {
        if let Expression::Binary { op, left, right } = *expr {
            if matches!(
                op,
                BinaryOperator::Modulo
                    | BinaryOperator::And
                    | BinaryOperator::InclusiveOr
                    | BinaryOperator::ExclusiveOr
                    | BinaryOperator::ShiftLeft
                    | BinaryOperator::ShiftRight
            ) {
                let l = resolve_expr_vec_size(left, func, gvars, funcs, gctx);
                let r = resolve_expr_vec_size(right, func, gvars, funcs, gctx);
                match (l, r) {
                    (Some(Some(sz)), Some(None)) => {
                        patches.insert(h.index(), (false, sz, right));
                    }
                    (Some(None), Some(Some(sz))) => {
                        patches.insert(h.index(), (true, sz, left));
                    }
                    _ => {}
                }
            }
        }
    }
    if patches.is_empty() {
        return;
    }

    // Rebuild func.expressions in topological order, inserting each Splat immediately before its Binary op!
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut remap: Vec<Handle<Expression>> = Vec::with_capacity(func.expressions.len());
    let mut splat_before: HashMap<usize, Handle<Expression>> = HashMap::new();

    for (old_h, old_expr) in func.expressions.iter() {
        let span = func.expressions.get_span(old_h);
        let mut expr = old_expr.clone();
        remap_expr_handles(&mut expr, &remap);
        if let Some(&(patch_left, size, scalar_old)) = patches.get(&old_h.index()) {
            let new_scalar = remap[scalar_old.index()];
            let splat_h = new_exprs.append(Expression::Splat { size, value: new_scalar }, span);
            splat_before.insert(old_h.index(), splat_h);
            if let Expression::Binary { left, right, .. } = &mut expr {
                if patch_left {
                    *left = splat_h;
                } else {
                    *right = splat_h;
                }
            }
        }
        let new_h = new_exprs.append(expr, span);
        remap.push(new_h);
    }

    func.expressions = new_exprs;
    remap_block_handles(&mut func.body, &remap, &splat_before);
    // Remap named_expressions too so WGSL names remain intact
    let old_names = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_names {
        func.named_expressions.insert(remap[old_h.index()], name);
    }
}

/// Remap vertex `BuiltIn::Position` z from OpenGL `[-w, +w]` to WebGPU `[0, w]` or Reversed-Z `[w, 0]`,
/// and optionally flip `y` (`-y`) for OpenGL-convention offscreen RenderTargets!
fn remap_vertex_position_depth(
    func: &mut Function,
    types: &naga::UniqueArena<naga::Type>,
    reversed_z: bool,
    flip_y: bool,
) -> bool {
    let Some(res) = func.result.clone() else {
        return false;
    };
    let direct_pos = matches!(
        res.binding,
        Some(naga::Binding::BuiltIn(BuiltIn::Position { .. }))
    );
    let struct_pos_member = if !direct_pos {
        match &types[res.ty].inner {
            TypeInner::Struct { members, .. } => members
                .iter()
                .position(|m| {
                    matches!(
                        m.binding,
                        Some(naga::Binding::BuiltIn(BuiltIn::Position { .. }))
                    )
                })
                .map(|idx| (res.ty, idx, members.len(), members[idx].ty)),
            _ => None,
        }
    } else {
        None
    };

    if !direct_pos && struct_pos_member.is_none() {
        return false;
    }

    let pos_vec_ty = if direct_pos {
        res.ty
    } else {
        struct_pos_member.unwrap().3
    };
    // Ensure it's a Vec4
    let is_vec4 = matches!(
        types[pos_vec_ty].inner,
        TypeInner::Vector {
            size: VectorSize::Quad,
            ..
        }
    );
    if !is_vec4 {
        return false;
    }

    let mut remapped_any = false;
    rewrite_returns_in_block(
        &mut func.body,
        &mut func.expressions,
        &mut |ret_val, exprs| {
            remapped_any = true;
            let span = Span::UNDEFINED;
            let half = exprs.append(Expression::Literal(Literal::F32(0.5)), span);
            if direct_pos {
                let px = exprs.append(Expression::AccessIndex { base: ret_val, index: 0 }, span);
                let py_raw = exprs.append(Expression::AccessIndex { base: ret_val, index: 1 }, span);
                let py = if flip_y {
                    exprs.append(Expression::Unary { op: naga::UnaryOperator::Negate, expr: py_raw }, span)
                } else {
                    py_raw
                };
                let pz = exprs.append(Expression::AccessIndex { base: ret_val, index: 2 }, span);
                let pw = exprs.append(Expression::AccessIndex { base: ret_val, index: 3 }, span);
                let sum = exprs.append(
                    Expression::Binary {
                        op: if reversed_z {
                            BinaryOperator::Subtract
                        } else {
                            BinaryOperator::Add
                        },
                        left: pw,
                        right: pz,
                    },
                    span,
                );
                let nz = exprs.append(
                    Expression::Binary {
                        op: BinaryOperator::Multiply,
                        left: sum,
                        right: half,
                    },
                    span,
                );
                let composed = exprs.append(
                    Expression::Compose {
                        ty: pos_vec_ty,
                        components: vec![px, py, nz, pw],
                    },
                    span,
                );
                (
                    vec![Statement::Emit(Range::new_from_bounds(px, composed))],
                    composed,
                )
            } else {
                let (sty, pos_idx, member_count, _) = struct_pos_member.unwrap();
                let mut comps = Vec::with_capacity(member_count);
                let mut first_emit = None;
                for k in 0..member_count {
                    let elem = exprs.append(
                        Expression::AccessIndex {
                            base: ret_val,
                            index: k as u32,
                        },
                        span,
                    );
                    if first_emit.is_none() {
                        first_emit = Some(elem);
                    }
                    comps.push(elem);
                }
                let orig_pos = comps[pos_idx];
                let px = exprs.append(Expression::AccessIndex { base: orig_pos, index: 0 }, span);
                let py_raw = exprs.append(Expression::AccessIndex { base: orig_pos, index: 1 }, span);
                let py = if flip_y {
                    exprs.append(Expression::Unary { op: naga::UnaryOperator::Negate, expr: py_raw }, span)
                } else {
                    py_raw
                };
                let pz = exprs.append(Expression::AccessIndex { base: orig_pos, index: 2 }, span);
                let pw = exprs.append(Expression::AccessIndex { base: orig_pos, index: 3 }, span);
                let sum = exprs.append(
                    Expression::Binary {
                        op: if reversed_z {
                            BinaryOperator::Subtract
                        } else {
                            BinaryOperator::Add
                        },
                        left: pw,
                        right: pz,
                    },
                    span,
                );
                let nz = exprs.append(
                    Expression::Binary {
                        op: BinaryOperator::Multiply,
                        left: sum,
                        right: half,
                    },
                    span,
                );
                let new_pos = exprs.append(
                    Expression::Compose {
                        ty: pos_vec_ty,
                        components: vec![px, py, nz, pw],
                    },
                    span,
                );
                comps[pos_idx] = new_pos;
                let composed = exprs.append(
                    Expression::Compose {
                        ty: sty,
                        components: comps,
                    },
                    span,
                );
                (
                    vec![Statement::Emit(Range::new_from_bounds(
                        first_emit.unwrap(),
                        composed,
                    ))],
                    composed,
                )
            }
        },
    );
    remapped_any
}
