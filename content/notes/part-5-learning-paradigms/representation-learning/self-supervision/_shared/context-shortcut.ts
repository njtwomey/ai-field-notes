/**
 * The edge-continuation shortcut of context prediction (Doersch et al., 2015) on a texture with no objects in it. The
 * texture is white noise smoothed by a Gaussian filter (the engine's image.gaussianFilter) of standard deviation
 * sigma pixels and standardised, so neighbouring pixels are correlated over a few sigma and nothing else is there to
 * learn. A trial cuts a centre patch and one of its four side neighbours (above, left, right, below), a gap apart, with
 * both patches jittered; the trials are spread over four independent textures. The shortcut rule never looks inside the patches: for each candidate position it compares the
 * facing borders of the two patches (a row or a column of p pixels each) and picks the candidate with the smallest
 * mean squared difference. Its accuracy against the gap shows how far the gap must reach before boundary continuity
 * stops solving the task.
 */
import { Generator, keyFromPath } from 'omai-engine/random'
import { image } from 'omai-engine/signal'
import { toArray } from 'omai-engine/tensor'

/** The side of the texture in pixels. */
export const TEXTURE = 128
/** The four neighbour offsets (dx, dy), with y growing downwards: above, left, right, below. */
export const DIRECTIONS: readonly (readonly [number, number])[] = [
  [0, -1],
  [-1, 0],
  [1, 0],
  [0, 1],
]

export interface ShortcutInput {
  /** Correlation scale of the texture in pixels. */
  readonly sigma: number
  /** Patch side in pixels. */
  readonly patch: number
  /** Largest jitter of each patch's position along each axis, in pixels. */
  readonly jitter: number
  /** Largest gap studied, in pixels. */
  readonly maxGap: number
  /** Trials per gap. */
  readonly trials: number
  readonly seed: number
}

export interface ShortcutResult {
  readonly gaps: number[]
  /** Accuracy of the border rule at each gap with the given jitter, and with no jitter. */
  readonly accuracy: number[]
  readonly unjittered: number[]
  /** The first of the textures, rows top to bottom. */
  readonly texture: number[][]
}

/** The number of independent textures the trials are spread over. */
const TEXTURES = 4

/** A standardised Gaussian-smoothed noise texture; part picks one of several independent textures for a seed. */
export function texture(sigma: number, seed: number, part = 0): number[][] {
  const g = new Generator(keyFromPath(seed, 1, part))
  const noise = g.normal([TEXTURE, TEXTURE], 0, 1)
  const smooth = toArray(image.gaussianFilter(noise, sigma)) as number[][]
  const flat = smooth.flat()
  const m = flat.reduce((a, b) => a + b, 0) / flat.length
  const sd = Math.sqrt(flat.reduce((a, b) => a + (b - m) ** 2, 0) / flat.length) || 1
  return smooth.map((row) => row.map((v) => (v - m) / sd))
}

/** The p border pixels of a patch with top-left corner (x, y) on the side facing (dx, dy). */
function border(t: number[][], x: number, y: number, p: number, dx: number, dy: number): number[] {
  if (dx !== 0) {
    const col = dx > 0 ? x + p - 1 : x
    return Array.from({ length: p }, (_, i) => t[y + i]?.[col] ?? 0)
  }
  const row = dy > 0 ? y + p - 1 : y
  return Array.from({ length: p }, (_, i) => t[row]?.[x + i] ?? 0)
}

/** The candidate that the border rule picks for a centre patch at (cx, cy) and a neighbour at (nx, ny). */
export function borderGuess(t: number[][], p: number, cx: number, cy: number, nx: number, ny: number): number {
  let best = 0
  let bestScore = Infinity
  DIRECTIONS.forEach(([dx, dy], c) => {
    const a = border(t, cx, cy, p, dx, dy)
    const b = border(t, nx, ny, p, -dx, -dy)
    const score = a.reduce((s, v, i) => s + (v - (b[i] ?? 0)) ** 2, 0) / p
    if (score < bestScore) {
      bestScore = score
      best = c
    }
  })
  return best
}

/** A centre patch and its four side neighbours for a gap and jitter (top-left corners, centre first), one draw. */
export function layout(p: number, gap: number, jitter: number, seed: number): { x: number; y: number }[] {
  const g = new Generator(keyFromPath(seed, 3))
  const u = Array.from(g.uniform([10], 0, 1).data)
  const jit = (i: number) => Math.round((2 * (u[i] ?? 0.5) - 1) * jitter)
  const o = Math.floor((TEXTURE - p) / 2)
  return [
    { x: o + jit(8), y: o + jit(9) },
    ...DIRECTIONS.map(([dx, dy], i) => ({
      x: o + dx * (p + gap) + jit(2 * i),
      y: o + dy * (p + gap) + jit(2 * i + 1),
    })),
  ]
}

function accuracyAt(ts: number[][][], p: number, gap: number, jitter: number, trials: number, seed: number): number {
  const g = new Generator(keyFromPath(seed, 2, gap))
  const u = g.uniform([trials, 7], 0, 1).data
  const shift = (v: number) => Math.round((2 * v - 1) * jitter)
  const reach = p + gap + 2 * jitter
  const lo = reach
  const hi = TEXTURE - p - reach
  let hits = 0
  for (let i = 0; i < trials; i++) {
    const d = Math.min(3, Math.floor((u[7 * i] ?? 0) * 4))
    const [dx, dy] = DIRECTIONS[d] ?? [1, 0]
    const cx = lo + Math.floor((u[7 * i + 1] ?? 0) * (hi - lo)) + shift(u[7 * i + 3] ?? 0.5)
    const cy = lo + Math.floor((u[7 * i + 2] ?? 0) * (hi - lo)) + shift(u[7 * i + 4] ?? 0.5)
    const nx = cx + dx * (p + gap) + shift(u[7 * i + 5] ?? 0.5)
    const ny = cy + dy * (p + gap) + shift(u[7 * i + 6] ?? 0.5)
    if (borderGuess(ts[i % ts.length] ?? [], p, cx, cy, nx, ny) === d) hits++
  }
  return hits / trials
}

export function shortcutStudy(input: ShortcutInput): ShortcutResult {
  const ts = Array.from({ length: TEXTURES }, (_, i) => texture(input.sigma, input.seed, i))
  const result: ShortcutResult = { gaps: [], accuracy: [], unjittered: [], texture: ts[0] ?? [] }
  for (let gap = 0; gap <= input.maxGap; gap++) {
    result.gaps.push(gap)
    result.accuracy.push(accuracyAt(ts, input.patch, gap, input.jitter, input.trials, input.seed))
    result.unjittered.push(
      input.jitter === 0 ? (result.accuracy[gap] ?? 0) : accuracyAt(ts, input.patch, gap, 0, input.trials, input.seed),
    )
  }
  return result
}
