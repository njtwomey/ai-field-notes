/**
 * A toy image tokeniser and two toy token models, for the figures on autoregressive image models over tokens and on
 * MaskGIT. The images are the engine's `shapes` dataset (circles, squares and triangles); the tokeniser cuts each
 * image into p × p patches and replaces each patch by the nearest of K codes found by the engine's k-means (a VQ-VAE
 * whose encoder and decoder are the identity on patches, quantised with the engine's `vectorQuantise`). The token
 * models are built from counts of neighbouring token pairs in the training grids: a causal one that predicts a token
 * from its left and upper neighbours (sampled in raster order), and a bidirectional one that uses whichever of the
 * four neighbours are known (sampled MaskGIT-style). Both are product-of-neighbours approximations, far weaker than a
 * transformer: they reproduce local edges, not whole shapes.
 */
import { kMeans } from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { shapes } from 'omai-engine/datasets'
import { vectorQuantise } from 'omai-engine/losses'
import { categorical, foldIn, gumbel, keyFromPath, permutation } from 'omai-engine/random'
import { fromStorage, toFlat } from 'omai-engine/tensor'

/** A tokenised image set: codes sorted from dark to bright, token grids and the images. */
export interface TokenSet {
  /** Image side in pixels and patch side; the token grid is g × g with g = size / patch. */
  readonly size: number
  readonly patch: number
  readonly g: number
  /** The K codes, each p·p pixel values, sorted by mean brightness (code 0 darkest). */
  readonly codes: number[][]
  /** One token grid per image, row-major (g·g indices). */
  readonly grids: number[][]
  /** One image per grid, row-major (size·size values in [0, 1]). */
  readonly images: Float64Array[]
}

/**
 * Generate shape images and tokenise them.
 *
 * @param options - Number of images, image side, patch side, codebook size K and seed.
 * @returns The token set.
 */
export function tokenSet(options: {
  readonly n: number
  readonly size: number
  readonly patch: number
  readonly codes: number
  readonly seed: number
}): TokenSet {
  const { n, size, patch: p, codes: K, seed } = options
  const g = size / p
  const data = generate(shapes, {
    knobs: { n, size, perImage: 2, noise: 0 },
    key: keyFromPath(seed, 1),
  }).data.images
  const pixels = Float64Array.from(toFlat(data))
  const images = Array.from({ length: n }, (_, i) => pixels.slice(i * size * size, (i + 1) * size * size))
  // Patches as rows [n·g·g, p·p], image by image, token rows top to bottom.
  const rows = new Float64Array(n * g * g * p * p)
  let at = 0
  for (const img of images)
    for (let tr = 0; tr < g; tr++)
      for (let tc = 0; tc < g; tc++)
        for (let r = 0; r < p; r++) for (let c = 0; c < p; c++) rows[at++] = img[(tr * p + r) * size + tc * p + c] ?? 0
  const all = fromStorage(rows, [n * g * g, p * p], 'float64')
  // The codebook: k-means on a seeded subsample of the patches.
  const take = Math.min(n * g * g, 3000)
  const pick = Array.from(toFlat(permutation(keyFromPath(seed, 2), n * g * g))).slice(0, take)
  const sample = fromStorage(
    Float64Array.from(pick.flatMap((i) => Array.from(rows.subarray(i * p * p, (i + 1) * p * p)))),
    [take, p * p],
    'float64',
  )
  const fitted = kMeans.with({ nClusters: K, nInit: 1, maxIter: 40 }).fit({ x: sample }, { key: keyFromPath(seed, 3) })
  const raw = fitted.params.centres.map((c) => [...c])
  const byBrightness = raw.map((c, k) => ({ k, m: c.reduce((a, b) => a + b, 0) })).sort((a, b) => a.m - b.m)
  const codes = byBrightness.map(({ k }) => raw[k] ?? [])
  const book = fromStorage(Float64Array.from(codes.flat()), [K, p * p], 'float64')
  const indices = Array.from(toFlat(vectorQuantise(all, book).indices), Number)
  const grids = Array.from({ length: n }, (_, i) => indices.slice(i * g * g, (i + 1) * g * g))
  return { size, patch: p, g, codes, grids, images }
}

/**
 * Decode a token grid to pixels: each token's code is pasted into its patch; a negative token (masked or not yet
 * generated) leaves NaN, which a heatmap draws as transparent.
 *
 * @param set - The token set (its codes and geometry).
 * @param grid - g·g token indices, −1 where unknown.
 * @returns Rows top first, size × size.
 */
export function decodeTokens(set: TokenSet, grid: readonly number[]): number[][] {
  const { size, patch: p, g, codes } = set
  return Array.from({ length: size }, (_, y) =>
    Array.from({ length: size }, (_, x) => {
      const t = grid[Math.floor(y / p) * g + Math.floor(x / p)] ?? -1
      return t < 0 ? Number.NaN : (codes[t]?.[(y % p) * p + (x % p)] ?? Number.NaN)
    }),
  )
}

/** Pair counts of neighbouring tokens, the statistics both toy models are built from. */
export interface PairModel {
  readonly K: number
  readonly g: number
  /** Marginal token frequencies. */
  readonly prior: number[]
  /**
   * `like[dir][k][b]`: the probability that the neighbour in direction dir (0 left, 1 up, 2 right, 3 down) of a
   * token k is b, with add-α smoothing.
   */
  readonly like: number[][][]
}

const DIRS: readonly (readonly [number, number])[] = [
  [0, -1],
  [-1, 0],
  [0, 1],
  [1, 0],
]

/**
 * Count neighbouring token pairs over the training grids.
 *
 * @param grids - Token grids, g × g, row-major.
 * @param K - Codebook size.
 * @param g - Grid side.
 * @param alpha - Add-α smoothing of every count (default 0.5).
 * @returns The pair model.
 */
export function pairModel(grids: readonly (readonly number[])[], K: number, g: number, alpha = 0.5): PairModel {
  const marg = new Array<number>(K).fill(alpha)
  const counts = DIRS.map(() => Array.from({ length: K }, () => new Array<number>(K).fill(alpha)))
  for (const grid of grids)
    for (let r = 0; r < g; r++)
      for (let c = 0; c < g; c++) {
        const k = grid[r * g + c] ?? 0
        marg[k] = (marg[k] ?? 0) + 1
        DIRS.forEach(([dr, dc], d) => {
          const rr = r + dr
          const cc = c + dc
          if (rr < 0 || rr >= g || cc < 0 || cc >= g) return
          const row = counts[d]?.[k]
          const b = grid[rr * g + cc] ?? 0
          if (row) row[b] = (row[b] ?? 0) + 1
        })
      }
  const total = marg.reduce((a, b) => a + b, 0)
  const like = counts.map((byK) =>
    byK.map((row) => {
      const s = row.reduce((a, b) => a + b, 0)
      return row.map((v) => v / s)
    }),
  )
  return { K, g, prior: marg.map((v) => v / total), like }
}

/**
 * The model's distribution of the token at (r, c) given the known tokens among its neighbours in the allowed
 * directions: p(k | neighbours) ∝ p(k) ∏ p(neighbour | k), a product over the neighbours (naive Bayes).
 *
 * @param model - The pair model.
 * @param grid - The current grid, −1 where unknown.
 * @param r - Row.
 * @param c - Column.
 * @param dirs - The directions the model may look at (0 left, 1 up, 2 right, 3 down).
 * @returns K probabilities.
 */
export function predictToken(
  model: PairModel,
  grid: readonly number[],
  r: number,
  c: number,
  dirs: readonly number[],
): number[] {
  const { K, g } = model
  const logp = model.prior.map((v) => Math.log(v))
  for (const d of dirs) {
    const [dr, dc] = DIRS[d] ?? [0, 0]
    const rr = r + dr
    const cc = c + dc
    if (rr < 0 || rr >= g || cc < 0 || cc >= g) continue
    const b = grid[rr * g + cc] ?? -1
    if (b < 0) continue
    for (let k = 0; k < K; k++) logp[k] = (logp[k] ?? 0) + Math.log(model.like[d]?.[k]?.[b] ?? 1e-12)
  }
  const m = Math.max(...logp)
  const w = logp.map((v) => Math.exp(v - m))
  const s = w.reduce((a, b) => a + b, 0)
  return w.map((v) => v / s)
}

/**
 * Sample a token grid in raster order from the causal model (left and upper neighbours only): g² sequential steps.
 *
 * @param model - The pair model.
 * @param seed - Seed of the draws.
 * @returns The grid and the probability the model gave each drawn token.
 */
export function sampleRaster(model: PairModel, seed: number): { grid: number[]; prob: number[] } {
  const { g } = model
  const grid = new Array<number>(g * g).fill(-1)
  const prob = new Array<number>(g * g).fill(0)
  const root = keyFromPath(seed, 4)
  for (let i = 0; i < g * g; i++) {
    const p = predictToken(model, grid, Math.floor(i / g), i % g, [0, 1])
    const t = toFlat(categorical(foldIn(root, i), p, [1]))[0] ?? 0
    grid[i] = t
    prob[i] = p[t] ?? 0
  }
  return { grid, prob }
}

/** The mask schedules of MaskGIT: the share of tokens still masked after a fraction r of the rounds. */
export type MaskSchedule = 'cosine' | 'linear' | 'square' | 'cube'

/**
 * MaskGIT's mask ratio γ(r) for r in [0, 1]: γ(0) = 1, γ(1) = 0. Cosine is cos(πr/2); linear 1 − r; square and cube
 * are 1 − r² and 1 − r³, which, like cosine, keep most tokens masked early.
 */
export function maskRatio(schedule: MaskSchedule, r: number): number {
  const u = Math.min(1, Math.max(0, r))
  return schedule === 'cosine'
    ? Math.cos((Math.PI * u) / 2)
    : schedule === 'linear'
      ? 1 - u
      : schedule === 'square'
        ? 1 - u * u
        : 1 - u * u * u
}

/**
 * The number of tokens still masked after each of T rounds over N tokens, n_t = ⌈γ(t/T) N⌉ (MaskGIT), forced to
 * fall by at least one per round so every round fixes a token, and to reach 0 at t = T.
 */
export function maskedAfterRounds(schedule: MaskSchedule, N: number, T: number): number[] {
  const out = [N]
  for (let t = 1; t <= T; t++) {
    const target = t === T ? 0 : Math.ceil(maskRatio(schedule, t / T) * N - 1e-9)
    const previous = out[t - 1] ?? N
    out.push(Math.max(0, Math.min(previous - 1, target, N)))
  }
  return out
}

/** One MaskGIT round: the grid after the round and which positions it fixed. */
export interface MaskGitRound {
  readonly grid: number[]
  /** Positions fixed in this round. */
  readonly fixed: number[]
  /** The confidence of each fixed token (its predicted probability). */
  readonly confidence: number[]
}

/**
 * MaskGIT's iterative decoding with the bidirectional pair model. Each round predicts every masked position from its
 * known neighbours in all four directions, draws a token at each, scores it by its probability (plus Gumbel noise of
 * scale temperature · (1 − t/T), annealed to zero as in MaskGIT), keeps the most confident so that n_t positions stay
 * masked, and masks the rest again. With selection 'random', the kept positions are chosen at random instead.
 *
 * @param model - The pair model.
 * @param options - Rounds T, schedule, selection rule, temperature of the confidence noise and seed.
 * @returns One entry per round (round 0, all masked, first).
 */
export function maskGitDecode(
  model: PairModel,
  options: {
    readonly rounds: number
    readonly schedule: MaskSchedule
    readonly selection: 'confidence' | 'random'
    readonly temperature: number
    readonly seed: number
  },
): MaskGitRound[] {
  const { g } = model
  const N = g * g
  const T = options.rounds
  const left = maskedAfterRounds(options.schedule, N, T)
  let grid = new Array<number>(N).fill(-1)
  const rounds: MaskGitRound[] = [{ grid: [...grid], fixed: [], confidence: [] }]
  const root = keyFromPath(options.seed, 5)
  for (let t = 1; t <= T; t++) {
    const masked = grid.map((v, i) => (v < 0 ? i : -1)).filter((i) => i >= 0)
    const keep = masked.length - (left[t] ?? 0)
    const kt = foldIn(root, t)
    const noise = toFlat(gumbel(foldIn(kt, 1), [masked.length]))
    const order = toFlat(permutation(foldIn(kt, 2), masked.length))
    const scale = options.temperature * (1 - t / T)
    const draws = masked.map((i, j) => {
      const p = predictToken(model, grid, Math.floor(i / g), i % g, [0, 1, 2, 3])
      const token = toFlat(categorical(foldIn(foldIn(kt, 3), i), p, [1]))[0] ?? 0
      const conf = p[token] ?? 0
      const score =
        options.selection === 'random' ? -(order[j] ?? 0) : Math.log(Math.max(conf, 1e-12)) + scale * (noise[j] ?? 0)
      return { i, token, conf, score }
    })
    draws.sort((a, b) => b.score - a.score)
    const chosen = draws.slice(0, keep)
    const next = [...grid]
    for (const d of chosen) next[d.i] = d.token
    grid = next
    rounds.push({ grid: [...grid], fixed: chosen.map((d) => d.i), confidence: chosen.map((d) => d.conf) })
  }
  return rounds
}
