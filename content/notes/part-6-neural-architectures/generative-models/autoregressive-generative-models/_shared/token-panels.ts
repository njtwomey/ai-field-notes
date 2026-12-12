/**
 * Grids for the token figures: a token grid as values for a heatmap (codes are sorted dark to bright, so the token
 * index reads as a coarse image), and the codebook tiled as patches.
 */
import type { TokenSet } from './image-tokens'

/**
 * A token grid as heatmap values, rows top first: token / (K − 1) in [0, 1], NaN where the token is unknown.
 *
 * @param grid - g·g tokens, −1 where unknown.
 * @param g - Grid side.
 * @param K - Codebook size.
 */
export function tokenGridValues(grid: readonly number[], g: number, K: number): number[][] {
  return Array.from({ length: g }, (_, r) =>
    Array.from({ length: g }, (_, c) => {
      const t = grid[r * g + c] ?? -1
      return t < 0 ? Number.NaN : t / Math.max(1, K - 1)
    }),
  )
}

/**
 * The codebook as patches laid out `perRow` to a row with a one-pixel gap (NaN), rows top first.
 *
 * @param set - The token set.
 * @param perRow - Patches per row.
 */
export function codebookTiles(set: TokenSet, perRow: number): number[][] {
  const p = set.patch
  const K = set.codes.length
  const rows = Math.ceil(K / perRow)
  return Array.from({ length: rows * (p + 1) - 1 }, (_, y) =>
    Array.from({ length: perRow * (p + 1) - 1 }, (_, x) => {
      const tr = Math.floor(y / (p + 1))
      const tc = Math.floor(x / (p + 1))
      const py = y % (p + 1)
      const px = x % (p + 1)
      const k = tr * perRow + tc
      if (py === p || px === p || k >= K) return Number.NaN
      return set.codes[k]?.[py * p + px] ?? Number.NaN
    }),
  )
}
