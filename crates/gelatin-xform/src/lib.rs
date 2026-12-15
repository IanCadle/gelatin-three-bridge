//! `#![no_std]` SIMD128 Dirty-Hierarchy Transform & World-Matrix Slab Kernel.
//!
//! Shared by Track 2 (`@gelatin/three-bridge` `WorldMatrixSlab`) and Track 1 (`@gelatin/native`).
//! - Zero `std` / zero `alloc` in WASM (`wasm32-unknown-unknown` with `+simd128`).
//! - Column-major 4×4 matrices matching Three.js `Matrix4.compose(pos, quat, scale)` bit-for-bit.
//! - Explicit `core::arch::wasm32::f32x4` SIMD128 TRS composition and 4×4 matrix multiplication.
//! - Dirty-subtree bitset propagation: untouched static subtrees execute 0 matrix ops.

#![cfg_attr(target_arch = "wasm32", no_std)]

#[cfg(target_arch = "wasm32")]
use core::panic::PanicInfo;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

/// Compose TRS `(pos[3], quat[4], scale[3])` into column-major `mat[16]`,
/// bit-identical to Three.js `Matrix4.compose(position, quaternion, scale)`.
#[inline(always)]
pub fn compose_trs_into(pos: &[f32], quat: &[f32], scale: &[f32], out: &mut [f32]) {
    let x = quat[0];
    let y = quat[1];
    let z = quat[2];
    let w = quat[3];

    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;

    let sx = scale[0];
    let sy = scale[1];
    let sz = scale[2];

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let c0 = f32x4_mul(
            f32x4(1.0 - (yy + zz), xy + wz, xz - wy, 0.0),
            f32x4_splat(sx),
        );
        let c1 = f32x4_mul(
            f32x4(xy - wz, 1.0 - (xx + zz), yz + wx, 0.0),
            f32x4_splat(sy),
        );
        let c2 = f32x4_mul(
            f32x4(xz + wy, yz - wx, 1.0 - (xx + yy), 0.0),
            f32x4_splat(sz),
        );
        let c3 = f32x4(pos[0], pos[1], pos[2], 1.0);
        let ptr = out.as_mut_ptr();
        v128_store(ptr.add(0) as *mut v128, c0);
        v128_store(ptr.add(4) as *mut v128, c1);
        v128_store(ptr.add(8) as *mut v128, c2);
        v128_store(ptr.add(12) as *mut v128, c3);
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        out[0] = (1.0 - (yy + zz)) * sx;
        out[1] = (xy + wz) * sx;
        out[2] = (xz - wy) * sx;
        out[3] = 0.0;

        out[4] = (xy - wz) * sy;
        out[5] = (1.0 - (xx + zz)) * sy;
        out[6] = (yz + wx) * sy;
        out[7] = 0.0;

        out[8] = (xz + wy) * sz;
        out[9] = (yz - wx) * sz;
        out[10] = (1.0 - (xx + yy)) * sz;
        out[11] = 0.0;

        out[12] = pos[0];
        out[13] = pos[1];
        out[14] = pos[2];
        out[15] = 1.0;
    }
}

/// Column-major 4×4 matrix multiplication: `out = a * b`.
/// Uses explicit `wasm32::f32x4` SIMD128 lane broadcasts + vector FMA on wasm32.
#[inline(always)]
pub fn mul_mat4_into(a: &[f32], b: &[f32], out: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let op = out.as_mut_ptr();

        let a0 = v128_load(ap.add(0) as *const v128);
        let a1 = v128_load(ap.add(4) as *const v128);
        let a2 = v128_load(ap.add(8) as *const v128);
        let a3 = v128_load(ap.add(12) as *const v128);

        let mut col = 0usize;
        while col < 16 {
            let bc = v128_load(bp.add(col) as *const v128);
            let b0 = i32x4_shuffle::<0, 0, 0, 0>(bc, bc);
            let b1 = i32x4_shuffle::<1, 1, 1, 1>(bc, bc);
            let b2 = i32x4_shuffle::<2, 2, 2, 2>(bc, bc);
            let b3 = i32x4_shuffle::<3, 3, 3, 3>(bc, bc);

            let r01 = f32x4_add(f32x4_mul(a0, b0), f32x4_mul(a1, b1));
            let r23 = f32x4_add(f32x4_mul(a2, b2), f32x4_mul(a3, b3));
            v128_store(op.add(col) as *mut v128, f32x4_add(r01, r23));
            col += 4;
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut c = 0usize;
        while c < 16 {
            let b0 = b[c];
            let b1 = b[c + 1];
            let b2 = b[c + 2];
            let b3 = b[c + 3];
            out[c] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
            out[c + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
            out[c + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
            out[c + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
            c += 4;
        }
    }
}

#[inline(always)]
fn copy_mat4(src: &[f32], dst: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        v128_store(dp.add(0) as *mut v128, v128_load(sp.add(0) as *const v128));
        v128_store(dp.add(4) as *mut v128, v128_load(sp.add(4) as *const v128));
        v128_store(dp.add(8) as *mut v128, v128_load(sp.add(8) as *const v128));
        v128_store(dp.add(12) as *mut v128, v128_load(sp.add(12) as *const v128));
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        dst[..16].copy_from_slice(&src[..16]);
    }
}

#[inline(always)]
fn bit_is_set(bits: &[u32], idx: usize) -> bool {
    (bits[idx >> 5] & (1u32 << (idx & 31))) != 0
}

#[inline(always)]
fn set_bit(bits: &mut [u32], idx: usize) {
    bits[idx >> 5] |= 1u32 << (idx & 31);
}

#[inline(always)]
fn clear_bit(bits: &mut [u32], idx: usize) {
    bits[idx >> 5] &= !(1u32 << (idx & 31));
}

/// Compute topological traversal order `topo_order[0..count]` so every parent precedes its children.
/// Uses `indegree` scratch buffer (length >= `count`) and `head`/`next` adjacency arrays?
/// Even better: pure zero-alloc `O(N)` Kahn/depth pass using two `u32` scratch arrays (`state` + `stack`)!
/// Returns the number of valid nodes written (handles cycles safely without infinite loops).
pub fn build_topo_order(
    count: usize,
    parent_idx: &[i32],
    topo_order: &mut [u32],
    state: &mut [u8],
    stack: &mut [u32],
) -> usize {
    for s in state.iter_mut().take(count) {
        *s = 0; // 0 = unvisited, 1 = visiting (cycle guard), 2 = emitted
    }
    let mut out_len = 0usize;
    for root in 0..count {
        if state[root] != 0 {
            continue;
        }
        // Walk ancestor chain upward onto `stack`, then emit top-down!
        let mut sp = 0usize;
        let mut cur = root as i32;
        while cur >= 0 && (cur as usize) < count {
            let cu = cur as usize;
            if state[cu] != 0 {
                break;
            }
            state[cu] = 1;
            stack[sp] = cu as u32;
            sp += 1;
            cur = parent_idx[cu];
        }
        while sp > 0 {
            sp -= 1;
            let node = stack[sp] as usize;
            state[node] = 2;
            topo_order[out_len] = node as u32;
            out_len += 1;
        }
    }
    out_len
}

/// Update dirty subtrees in topological order:
/// - If `compose_trs == true`, dirty nodes first compose `(pos, quat, scale)` into `local_mat`.
/// - Propagates dirty flags from parent to child through `world_dirty_bits`.
/// - Static untouched subtrees execute 0 matrix ops.
/// - Clears `dirty_bits` for updated nodes and writes updated node bits into `world_dirty_bits`.
/// - Returns count of nodes whose `world_mat` was recomputed.
#[allow(clippy::too_many_arguments)]
pub fn update_hierarchy_slice(
    count: usize,
    use_topo_order: bool,
    compose_trs: bool,
    parent_idx: &[i32],
    topo_order: &[u32],
    dirty_bits: &mut [u32],
    world_dirty_bits: &mut [u32],
    pos: &[f32],
    quat: &[f32],
    scale: &[f32],
    local_mat: &mut [f32],
    world_mat: &mut [f32],
) -> u32 {
    let words = (count + 31) >> 5;
    for w in world_dirty_bits.iter_mut().take(words) {
        *w = 0;
    }

    let mut updated = 0u32;

    for step in 0..count {
        let i = if use_topo_order {
            topo_order[step] as usize
        } else {
            step
        };
        if i >= count {
            continue;
        }

        let p = parent_idx[i];
        let local_dirty = bit_is_set(dirty_bits, i);
        let parent_dirty = p >= 0 && (p as usize) < count && bit_is_set(world_dirty_bits, p as usize);

        if !local_dirty && !parent_dirty {
            continue;
        }

        let m_off = i * 16;
        if local_dirty {
            clear_bit(dirty_bits, i);
            if compose_trs {
                compose_trs_into(
                    &pos[i * 3..i * 3 + 3],
                    &quat[i * 4..i * 4 + 4],
                    &scale[i * 3..i * 3 + 3],
                    &mut local_mat[m_off..m_off + 16],
                );
            }
        }

        if p < 0 || (p as usize) >= count || (p as usize) == i {
            copy_mat4(&local_mat[m_off..m_off + 16], &mut world_mat[m_off..m_off + 16]);
        } else {
            let p_off = (p as usize) * 16;
            // Safety: `p as usize != i`, so `world_mat[p_off..p_off+16]` and `world_mat[m_off..m_off+16]` are disjoint.
            unsafe {
                let wp = world_mat.as_mut_ptr();
                let parent_slice = core::slice::from_raw_parts(wp.add(p_off), 16);
                let out_slice = core::slice::from_raw_parts_mut(wp.add(m_off), 16);
                mul_mat4_into(parent_slice, &local_mat[m_off..m_off + 16], out_slice);
            }
        }

        set_bit(world_dirty_bits, i);
        updated += 1;
    }

    updated
}

/// Fast-path direct-sorted batch update (when caller knows `parent_idx[i] < i` for all nodes)
/// that skips entire 32-node words when `dirty_bits[w] == 0` AND no ancestor in `world_dirty_bits` is set!
#[allow(clippy::too_many_arguments)]
pub fn update_hierarchy_sorted_fast(
    count: usize,
    compose_trs: bool,
    parent_idx: &[i32],
    dirty_bits: &mut [u32],
    world_dirty_bits: &mut [u32],
    pos: &[f32],
    quat: &[f32],
    scale: &[f32],
    local_mat: &mut [f32],
    world_mat: &mut [f32],
) -> u32 {
    let words = (count + 31) >> 5;
    for w in world_dirty_bits.iter_mut().take(words) {
        *w = 0;
    }

    let mut updated = 0u32;
    let mut any_world_dirty = false;

    for w in 0..words {
        let d_word = dirty_bits[w];
        // Fast skip: if NO node so far is dirty AND this entire 32-node chunk has zero dirty bits -> skip all 32 nodes!
        if !any_world_dirty && d_word == 0 {
            continue;
        }
        let base = w << 5;
        let end = (base + 32).min(count);
        for i in base..end {
            let mask = 1u32 << (i & 31);
            let local_dirty = (d_word & mask) != 0;
            let p = parent_idx[i];
            let parent_dirty =
                any_world_dirty && p >= 0 && (p as usize) < count && bit_is_set(world_dirty_bits, p as usize);
            if !local_dirty && !parent_dirty {
                continue;
            }
            let m_off = i * 16;
            if local_dirty {
                dirty_bits[w] &= !mask;
                if compose_trs {
                    compose_trs_into(
                        &pos[i * 3..i * 3 + 3],
                        &quat[i * 4..i * 4 + 4],
                        &scale[i * 3..i * 3 + 3],
                        &mut local_mat[m_off..m_off + 16],
                    );
                }
            }
            if p < 0 || (p as usize) >= count || (p as usize) == i {
                copy_mat4(&local_mat[m_off..m_off + 16], &mut world_mat[m_off..m_off + 16]);
            } else {
                let p_off = (p as usize) * 16;
                unsafe {
                    let wp = world_mat.as_mut_ptr();
                    let parent_slice = core::slice::from_raw_parts(wp.add(p_off), 16);
                    let out_slice = core::slice::from_raw_parts_mut(wp.add(m_off), 16);
                    mul_mat4_into(parent_slice, &local_mat[m_off..m_off + 16], out_slice);
                }
            }
            world_dirty_bits[w] |= mask;
            any_world_dirty = true;
            updated += 1;
        }
    }

    updated
}

// ============================================================================
// Zero-Alloc `#![no_std]` WASM Linear-Memory Slab Exports (`wasm32-unknown-unknown`)
// ============================================================================

#[cfg(target_arch = "wasm32")]
mod wasm_exports {
    use super::*;
    use core::cell::UnsafeCell;

    struct SlabPtrs {
        cap: usize,
        base_byte: usize,
        parent_off: usize,
        dirty_off: usize,
        world_dirty_off: usize,
        pos_off: usize,
        quat_off: usize,
        scale_off: usize,
        local_off: usize,
        world_off: usize,
        topo_off: usize,
        state_off: usize,
        stack_off: usize,
    }

    struct SyncCell(UnsafeCell<SlabPtrs>);
    unsafe impl Sync for SyncCell {}

    static SLAB: SyncCell = SyncCell(UnsafeCell::new(SlabPtrs {
        cap: 0,
        base_byte: 0,
        parent_off: 0,
        dirty_off: 0,
        world_dirty_off: 0,
        pos_off: 0,
        quat_off: 0,
        scale_off: 0,
        local_off: 0,
        world_off: 0,
        topo_off: 0,
        state_off: 0,
        stack_off: 0,
    }));

    #[inline(always)]
    const fn align16(v: usize) -> usize {
        (v + 15) & !15
    }

    /// Allocate (or grow) linear-memory SoA slab for `cap` nodes.
    /// Returns `cap` on success, `0` on OOM.
    #[no_mangle]
    pub extern "C" fn xform_init(cap: u32) -> u32 {
        let cap = (cap as usize).max(64);
        let words = (cap + 31) >> 5;

        let mut off = 0usize;
        let parent_rel = off;
        off = align16(off + cap * 4);
        let dirty_rel = off;
        off = align16(off + words * 4);
        let world_dirty_rel = off;
        off = align16(off + words * 4);
        let pos_rel = off;
        off = align16(off + cap * 3 * 4);
        let quat_rel = off;
        off = align16(off + cap * 4 * 4);
        let scale_rel = off;
        off = align16(off + cap * 3 * 4);
        let local_rel = off;
        off = align16(off + cap * 16 * 4);
        let world_rel = off;
        off = align16(off + cap * 16 * 4);
        let topo_rel = off;
        off = align16(off + cap * 4);
        let state_rel = off;
        off = align16(off + cap);
        let stack_rel = off;
        off = align16(off + cap * 4);

        let total_bytes = off;
        let needed_pages = (total_bytes + 65535) >> 16;

        let s = unsafe { &mut *SLAB.0.get() };
        let base_byte = if s.base_byte == 0 {
            let prev_pages = core::arch::wasm32::memory_grow::<0>(needed_pages);
            if prev_pages == usize::MAX {
                return 0;
            }
            prev_pages << 16
        } else {
            let cur_bytes = core::arch::wasm32::memory_size::<0>() << 16;
            let req_end = s.base_byte + total_bytes;
            if req_end > cur_bytes {
                let extra_pages = (req_end - cur_bytes + 65535) >> 16;
                let prev = core::arch::wasm32::memory_grow::<0>(extra_pages);
                if prev == usize::MAX {
                    return 0;
                }
            }
            s.base_byte
        };

        s.cap = cap;
        s.base_byte = base_byte;
        s.parent_off = base_byte + parent_rel;
        s.dirty_off = base_byte + dirty_rel;
        s.world_dirty_off = base_byte + world_dirty_rel;
        s.pos_off = base_byte + pos_rel;
        s.quat_off = base_byte + quat_rel;
        s.scale_off = base_byte + scale_rel;
        s.local_off = base_byte + local_rel;
        s.world_off = base_byte + world_rel;
        s.topo_off = base_byte + topo_rel;
        s.state_off = base_byte + state_rel;
        s.stack_off = base_byte + stack_rel;

        cap as u32
    }

    #[no_mangle]
    pub extern "C" fn xform_capacity() -> u32 {
        unsafe { (*SLAB.0.get()).cap as u32 }
    }
    #[no_mangle]
    pub extern "C" fn xform_parent_ptr() -> u32 {
        unsafe { (*SLAB.0.get()).parent_off as u32 }
    }
    #[no_mangle]
    pub extern "C" fn xform_dirty_ptr() -> u32 {
        unsafe { (*SLAB.0.get()).dirty_off as u32 }
    }
    #[no_mangle]
    pub extern "C" fn xform_world_dirty_ptr() -> u32 {
        unsafe { (*SLAB.0.get()).world_dirty_off as u32 }
    }
    #[no_mangle]
    pub extern "C" fn xform_pos_ptr() -> u32 {
        unsafe { (*SLAB.0.get()).pos_off as u32 }
    }
    #[no_mangle]
    pub extern "C" fn xform_quat_ptr() -> u32 {
        unsafe { (*SLAB.0.get()).quat_off as u32 }
    }
    #[no_mangle]
    pub extern "C" fn xform_scale_ptr() -> u32 {
        unsafe { (*SLAB.0.get()).scale_off as u32 }
    }
    #[no_mangle]
    pub extern "C" fn xform_local_ptr() -> u32 {
        unsafe { (*SLAB.0.get()).local_off as u32 }
    }
    #[no_mangle]
    pub extern "C" fn xform_world_ptr() -> u32 {
        unsafe { (*SLAB.0.get()).world_off as u32 }
    }
    #[no_mangle]
    pub extern "C" fn xform_topo_ptr() -> u32 {
        unsafe { (*SLAB.0.get()).topo_off as u32 }
    }

    #[no_mangle]
    pub extern "C" fn xform_build_topo(count: u32) -> u32 {
        let s = unsafe { &*SLAB.0.get() };
        let n = (count as usize).min(s.cap);
        unsafe {
            let parent = core::slice::from_raw_parts(s.parent_off as *const i32, n);
            let topo = core::slice::from_raw_parts_mut(s.topo_off as *mut u32, n);
            let state = core::slice::from_raw_parts_mut(s.state_off as *mut u8, n);
            let stack = core::slice::from_raw_parts_mut(s.stack_off as *mut u32, n);
            build_topo_order(n, parent, topo, state, stack) as u32
        }
    }

    /// Update hierarchy in-place.
    /// `flags`: bit 0 = `compose_trs` (1 = compose from pos/quat/scale, 0 = read existing local_mat),
    ///          bit 1 = `use_topo_order` (1 = traverse via `topo_order[]`, 0 = fast word-skipping sorted order).
    #[no_mangle]
    pub extern "C" fn xform_update(count: u32, flags: u32) -> u32 {
        let s = unsafe { &*SLAB.0.get() };
        let n = (count as usize).min(s.cap);
        if n == 0 {
            return 0;
        }
        let words = (n + 31) >> 5;
        let compose_trs = (flags & 1) != 0;
        let use_topo = (flags & 2) != 0;
        unsafe {
            let parent = core::slice::from_raw_parts(s.parent_off as *const i32, n);
            let topo = core::slice::from_raw_parts(s.topo_off as *const u32, n);
            let dirty = core::slice::from_raw_parts_mut(s.dirty_off as *mut u32, words);
            let wdirty = core::slice::from_raw_parts_mut(s.world_dirty_off as *mut u32, words);
            let pos = core::slice::from_raw_parts(s.pos_off as *const f32, n * 3);
            let quat = core::slice::from_raw_parts(s.quat_off as *const f32, n * 4);
            let scale = core::slice::from_raw_parts(s.scale_off as *const f32, n * 3);
            let local_m = core::slice::from_raw_parts_mut(s.local_off as *mut f32, n * 16);
            let world_m = core::slice::from_raw_parts_mut(s.world_off as *mut f32, n * 16);
            if use_topo {
                update_hierarchy_slice(
                    n, true, compose_trs, parent, topo, dirty, wdirty, pos, quat, scale, local_m, world_m,
                )
            } else {
                update_hierarchy_sorted_fast(
                    n, compose_trs, parent, dirty, wdirty, pos, quat, scale, local_m, world_m,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trs_compose_and_parent_child_world_matrix() {
        let count = 4usize;
        let parent_idx = [-1i32, 0, 1, -1];
        let mut dirty = [0b1111u32];
        let mut wdirty = [0u32];
        // Node 0: translate (10, 0, 0), rot 90deg around Y -> quat (0, sin45, 0, cos45), scale (2, 2, 2)
        let s45 = core::f32::consts::FRAC_1_SQRT_2;
        let pos = [
            10.0f32, 0.0, 0.0,
            1.0, 2.0, 3.0,
            0.0, 5.0, 0.0,
            -4.0, 1.0, 2.0,
        ];
        let quat = [
            0.0, s45, 0.0, s45,
            0.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let scale = [
            2.0, 2.0, 2.0,
            1.0, 1.0, 1.0,
            0.5, 0.5, 0.5,
            1.0, 1.0, 1.0,
        ];
        let mut local_m = [0.0f32; 4 * 16];
        let mut world_m = [0.0f32; 4 * 16];

        let updated = update_hierarchy_sorted_fast(
            count, true, &parent_idx, &mut dirty, &mut wdirty,
            &pos, &quat, &scale, &mut local_m, &mut world_m,
        );
        assert_eq!(updated, 4);
        assert_eq!(dirty[0], 0);
        assert_eq!(wdirty[0], 0b1111);

        // Node 1 local (1,2,3) rotated +90deg around Y -> (3, 2, -1), scaled by 2 -> (6, 4, -2), + (10, 0, 0) = (16, 4, -2)
        assert!((world_m[16 + 12] - 16.0).abs() < 1e-4);
        assert!((world_m[16 + 13] - 4.0).abs() < 1e-4);
        assert!((world_m[16 + 14] - (-2.0)).abs() < 1e-4);

        // Node 2 child of Node 1 with local (0,5,0) -> +10 in world Y -> (16, 14, -2)
        assert!((world_m[32 + 12] - 16.0).abs() < 1e-4);
        assert!((world_m[32 + 13] - 14.0).abs() < 1e-4);
        assert!((world_m[32 + 14] - (-2.0)).abs() < 1e-4);

        // Second pass with ZERO dirty bits -> 0 nodes updated!
        let updated2 = update_hierarchy_sorted_fast(
            count, true, &parent_idx, &mut dirty, &mut wdirty,
            &pos, &quat, &scale, &mut local_m, &mut world_m,
        );
        assert_eq!(updated2, 0);
        assert_eq!(wdirty[0], 0);

        // Mark ONLY node 1 dirty -> updates node 1 & descendant node 2 (2 nodes), skips node 0 & node 3!
        dirty[0] = 1 << 1;
        let updated3 = update_hierarchy_sorted_fast(
            count, true, &parent_idx, &mut dirty, &mut wdirty,
            &pos, &quat, &scale, &mut local_m, &mut world_m,
        );
        assert_eq!(updated3, 2);
        assert_eq!(wdirty[0], 0b0110);
    }

    #[test]
    fn test_unsorted_topo_order_and_cycle_guard() {
        // Child 0 has parent 2, node 2 has parent 1, node 1 is root (-1); node 3 <-> 4 cycle
        let parent_idx = [2i32, -1, 1, 4, 3];
        let mut topo = [0u32; 5];
        let mut state = [0u8; 5];
        let mut stack = [0u32; 5];
        let n = build_topo_order(5, &parent_idx, &mut topo, &mut state, &mut stack);
        assert_eq!(n, 5);
        // Verify 1 appears before 2, and 2 appears before 0
        let pos1 = topo.iter().position(|&x| x == 1).unwrap();
        let pos2 = topo.iter().position(|&x| x == 2).unwrap();
        let pos0 = topo.iter().position(|&x| x == 0).unwrap();
        assert!(pos1 < pos2 && pos2 < pos0);
    }
}
