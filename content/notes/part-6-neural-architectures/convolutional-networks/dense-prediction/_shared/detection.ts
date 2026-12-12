/**
 * Small detection and segmentation helpers for the dense-prediction figures, composed in the site (OMAI_ENGINE_GAPS
 * LT-3: the engine has anchors, matching and box coding in `omai-engine/vision`, not FCOS targets or FPN's level rule).
 */
import type { BoxCoords as Box } from 'omai-engine/vision'

/**
 * FPN's pyramid level for a box of width w and height h, ⌊k₀ + log₂(√(wh) / 224)⌋ (Lin et al., 2017, eq. 1), clamped
 * to the pyramid's levels (torchvision's `LevelMapper`).
 */
export function pyramidLevel(
  w: number,
  h: number,
  { k0 = 4, canonical = 224, min = 2, max = 5 }: { k0?: number; canonical?: number; min?: number; max?: number } = {},
): number {
  const k = Math.floor(k0 + Math.log2(Math.sqrt(w * h) / canonical))
  return Math.min(max, Math.max(min, k))
}

/** The FCOS target of one point: the box it regresses (-1 for none), its edge distances, the level test and quality. */
export type PointTarget = {
  matched: number
  ltrb: readonly [number, number, number, number]
  positive: boolean
  centreness: number
}

/**
 * FCOS targets for points (Tian et al., 2019, §3.1 to §3.3): each point strictly inside one or more boxes takes the
 * smallest such box, and is positive on this level when m_lo ≤ max(l, t, r, b) ≤ m_hi; its centre-ness is
 * √(min(l, r) / max(l, r) · min(t, b) / max(t, b)).
 */
export function anchorFreeTargets(
  points: readonly (readonly [number, number])[],
  truths: readonly Box[],
  range: readonly [number, number],
): PointTarget[] {
  return points.map(([x, y]) => {
    let matched = -1
    let area = Infinity
    truths.forEach(([x0, y0, x1, y1], g) => {
      const a = (x1 - x0) * (y1 - y0)
      if (x > x0 && x < x1 && y > y0 && y < y1 && a < area) {
        area = a
        matched = g
      }
    })
    if (matched < 0) return { matched, ltrb: [0, 0, 0, 0] as const, positive: false, centreness: 0 }
    const [x0, y0, x1, y1] = truths[matched]
    const ltrb = [x - x0, y - y0, x1 - x, y1 - y] as const
    const [l, t, r, b] = ltrb
    const reach = Math.max(l, t, r, b)
    const centreness = Math.sqrt((Math.min(l, r) / Math.max(l, r)) * (Math.min(t, b) / Math.max(t, b)))
    return { matched, ltrb, positive: reach >= range[0] && reach <= range[1], centreness }
  })
}

/**
 * The share of positions of an n × n zero-padded map at which exactly c of the k² taps of a k × k kernel with dilation
 * d, centred on the position, land inside the map, for c = 0, …, k². Along one axis tap u reads i + d(u − (k − 1)/2);
 * the count at (i, j) is the product of the two axis counts.
 */
export function dilatedTapCoverage(n: number, kernel: number, dilation: number): number[] {
  const half = (kernel - 1) / 2
  const inside = Array.from({ length: n }, (_, i) => {
    let c = 0
    for (let u = 0; u < kernel; u++) {
      const q = i + dilation * (u - half)
      if (q >= 0 && q < n) c++
    }
    return c
  })
  const counts = Array.from({ length: kernel * kernel + 1 }, () => 0)
  for (const a of inside) for (const b of inside) counts[a * b]++
  return counts.map((c) => c / (n * n))
}
