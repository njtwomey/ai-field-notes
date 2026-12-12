/** Synthetic data for the factorisation specimens (a copy of the site's dimensionality-reduction _shared/synthetic.ts: the lab cannot import the site). */
/**
 * Data for the matrix factorisations and linear latent-variable models of this chapter, composed from engine draws:
 *
 * - `cocktailParty`: three independent non-Gaussian sources (a sine, a square wave and a sawtooth) mixed linearly into
 *   three microphones, the classic ICA demonstration.
 * - `strokeGlyphs`: glyphs on a small grid, each the union of a few strokes (bars across, down and the two diagonals);
 *   the strokes are the parts NMF can recover.
 * - `latentFactorModel`, `latentFactors`: x = W z + ε with z ~ N(0, I_q) and noise variances that differ by feature,
 *   the setting where factor analysis and probabilistic PCA differ.
 */
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** The sources, the microphones and the mixing matrix of a cocktail party; matrices are arrays of rows. */
export type CocktailParty = {
  /** Sample times, n values from 0 in steps of 8/n. */
  t: number[]
  /** The sources as rows [sin 2t, sgn sin 3t, (1.7t mod 2) − 1], n × 3. */
  sources: number[][]
  /** The microphones, n × 3: S Aᵀ plus Gaussian sensor noise. */
  mixed: number[][]
  /** The mixing matrix A, 3 × 3, entries uniform on [0.2, 1.2] (row i: microphone i's weights on the sources). */
  mixing: number[][]
}

/**
 * Three deterministic sources over t ∈ [0, 8) mixed into three microphones by a random A; `noise` is the standard
 * deviation of Gaussian sensor noise. Only A and the noise depend on the seed.
 */
export function cocktailParty(
  seed: number,
  { n = 400, noise = 0 }: { n?: number; noise?: number } = {},
): CocktailParty {
  const t = Array.from({ length: n }, (_, i) => (8 * i) / n)
  const sources = t.map((ti) => [Math.sin(2 * ti), Math.sign(Math.sin(3 * ti)) || 1, ((1.7 * ti) % 2) - 1])
  const a = toFlat(uniform(keyFromPath(0, 'cocktail-party', seed, 'mixing'), [9], { low: 0.2, high: 1.2 }))
  const mixing = [0, 1, 2].map((m) => [a[3 * m], a[3 * m + 1], a[3 * m + 2]])
  const e = toFlat(normal(keyFromPath(0, 'cocktail-party', seed, 'noise'), [n * 3]))
  const mixed = sources.map((s, i) =>
    mixing.map((w, m) => w[0] * s[0] + w[1] * s[1] + w[2] * s[2] + noise * e[3 * i + m]),
  )
  return { t, sources, mixed, mixing }
}

/**
 * The eight strokes on a grid of side m, one row-major grid of 0s and 1s each: the middle row, the middle column, the
 * top and bottom rows, the left and right columns, and the two diagonals.
 */
export function glyphStrokes(size = 7): number[][] {
  const mid = Math.floor(size / 2)
  const on = (f: (r: number, c: number) => boolean) =>
    Array.from({ length: size * size }, (_, k) => (f(Math.floor(k / size), k % size) ? 1 : 0))
  return [
    on((r) => r === mid),
    on((_r, c) => c === mid),
    on((r) => r === 0),
    on((r) => r === size - 1),
    on((_r, c) => c === 0),
    on((_r, c) => c === size - 1),
    on((r, c) => r === c),
    on((r, c) => r + c === size - 1),
  ]
}

/**
 * n glyphs: each switches each stroke on with probability p (when none is, one is chosen uniformly), takes the union
 * and adds Gaussian noise of standard deviation `noise`, clipped at 0 so the data stay non-negative. Rows of m² pixels.
 */
export function strokeGlyphs(
  seed: number,
  { n = 200, size = 7, p = 0.3, noise = 0.05 }: { n?: number; size?: number; p?: number; noise?: number } = {},
): number[][] {
  const parts = glyphStrokes(size)
  const k = parts.length
  const d = size * size
  const u = toFlat(uniform(keyFromPath(0, 'stroke-glyphs', seed, 'strokes'), [n, k + 1]))
  const e = toFlat(normal(keyFromPath(0, 'stroke-glyphs', seed, 'noise'), [n, d]))
  return Array.from({ length: n }, (_, i) => {
    const chosen = parts.flatMap((_, j) => (u[i * (k + 1) + j] < p ? [j] : []))
    if (chosen.length === 0) chosen.push(Math.min(k - 1, Math.floor(u[i * (k + 1) + k] * k)))
    return Array.from({ length: d }, (_, q) => {
      const v = Math.max(...chosen.map((j) => parts[j][q]))
      return Math.max(0, v + noise * e[i * d + q])
    })
  })
}

/** The true parameters of `latentFactors`: loadings W (d × q, rows), noise variances ψ (d) and a zero mean. */
export type LatentFactorModel = { loadings: number[][]; noise: number[] }

/**
 * Block loadings and rising noise for d features and q factors: the features split into q consecutive blocks of
 * b = ⌈d/q⌉; the i-th feature of block j loads 1 + 0.25 i on factor j and 0.3 on factor j + 1 (cyclically). The noise
 * variances rise geometrically from 0.05 (feature 1) to `spread` (feature d).
 */
export function latentFactorModel({
  d = 8,
  latent = 2,
  spread = 2,
}: { d?: number; latent?: number; spread?: number } = {}): LatentFactorModel {
  const block = Math.ceil(d / latent)
  const loadings = Array.from({ length: d }, (_, i) => {
    const row = new Array<number>(latent).fill(0)
    const j = Math.min(Math.floor(i / block), latent - 1)
    row[j] = 1 + 0.25 * (i % block)
    if (latent > 1) row[(j + 1) % latent] = 0.3
    return row
  })
  const noise = Array.from({ length: d }, (_, i) => 0.05 * (spread / 0.05) ** (d > 1 ? i / (d - 1) : 0))
  return { loadings, noise }
}

/** n draws of x = W z + ε, z ~ N(0, I_q), ε ~ N(0, diag ψ), from `latentFactorModel`: rows of d features. */
export function latentFactors(
  seed: number,
  { n = 300, d = 8, latent = 2, spread = 2 }: { n?: number; d?: number; latent?: number; spread?: number } = {},
): number[][] {
  const { loadings, noise } = latentFactorModel({ d, latent, spread })
  const z = toFlat(normal(keyFromPath(0, 'latent-factors', seed, 'z'), [n, latent]))
  const e = toFlat(normal(keyFromPath(0, 'latent-factors', seed, 'noise'), [n, d]))
  return Array.from({ length: n }, (_, i) =>
    loadings.map((w, f) => w.reduce((s, wj, j) => s + wj * z[i * latent + j], 0) + Math.sqrt(noise[f]) * e[i * d + f]),
  )
}
