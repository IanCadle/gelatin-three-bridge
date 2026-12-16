// Three.js r187 NURBSCurve addon re-exporting core Cox-de Boor NURBSCurve + Piegl & Tiller NURBSUtils helpers.
export { NURBSCurve } from '../../math.mjs';
import { Vector3 } from '../../math.mjs';

export const NURBSUtils = {
  findSpan(p, u, U) {
    const n = U.length - p - 2;
    if (u >= U[n + 1]) return n;
    if (u <= U[p]) return p;
    let low = p, high = n + 1;
    let mid = (low + high) >> 1;
    while (u < U[mid] || u >= U[mid + 1]) {
      if (u < U[mid]) high = mid;
      else low = mid;
      mid = (low + high) >> 1;
    }
    return mid;
  },
  calcBasisFunctions(span, u, p, U) {
    const N = new Array(p + 1).fill(0);
    const left = new Array(p + 1).fill(0);
    const right = new Array(p + 1).fill(0);
    N[0] = 1.0;
    for (let j = 1; j <= p; j++) {
      left[j] = u - U[span + 1 - j];
      right[j] = U[span + j] - u;
      let saved = 0.0;
      for (let r = 0; r < j; r++) {
        const denom = right[r + 1] + left[j - r];
        const temp = denom !== 0 ? N[r] / denom : 0;
        N[r] = saved + right[r + 1] * temp;
        saved = left[j - r] * temp;
      }
      N[j] = saved;
    }
    return N;
  },
  calcBSplinePoint(p, U, P, u) {
    const span = this.findSpan(p, u, U);
    const N = this.calcBasisFunctions(span, u, p, U);
    let hx = 0, hy = 0, hz = 0, hw = 0;
    for (let j = 0; j <= p; j++) {
      const cp = P[span - p + j];
      const w = cp.w ?? 1;
      const bw = N[j] * w;
      hx += bw * cp.x;
      hy += bw * cp.y;
      hz += bw * (cp.z ?? 0);
      hw += bw;
    }
    const invW = Math.abs(hw) > 1e-12 ? 1 / hw : 1;
    return new Vector3(hx * invW, hy * invW, hz * invW);
  },
};
