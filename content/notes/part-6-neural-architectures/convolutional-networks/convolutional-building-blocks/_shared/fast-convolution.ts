/**
 * Winograd's minimal filtering and a multiplication count of four ways to compute one convolution layer, for the
 * fast-convolution figures (Winograd, 1980; Lavin and Gray, 2016, "Fast Algorithms for Convolutional Neural Networks",
 * §3 and §4).
 *
 * The transforms of F(m, r) come from the Toom-Cook construction over n − 1 finite points and the point at infinity
 * (n = m + r − 1): Aᵀ evaluates the output polynomial at the points, G evaluates the filter (row i scaled by 1/fᵢ,
 * fᵢ = Π_{j≠i}(aᵢ − aⱼ)) and row i of Bᵀ holds the coefficients of Π_{j≠i}(x − aⱼ), from omai-engine's
 * `polyFromRoots`. The float32 error check rounds every product and sum with `Math.fround`, which is the point of the
 * illustration. The cost model counts real multiplications, a model stated here rather than a measurement: direct
 * k²CC′HW; FFT transforms of P = N_h N_w points (N the next power of two at least H + k − 1) at P log₂ P each and
 * 4 per pointwise product over the Hermitian half; Winograd's n² products per tile per channel pair plus one per
 * transform-matrix entry outside {0, ±1} per use.
 */
import { polyFromRoots } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** A dense matrix as an array of rows. */
export type Rows = number[][]

export type WinogradTransforms = { m: number; r: number; n: number; points: number[]; AT: Rows; G: Rows; BT: Rows }

/** The interpolation points 0, ±1, ±2, ±1/2, ±3, ±1/3, …, the first `count` of them (Lavin's choice). */
export function winogradPoints(count: number): number[] {
  const points = [0]
  for (let j = 1; points.length < count; j++) {
    points.push(j, -j)
    if (j > 1) points.push(1 / j, -1 / j)
  }
  return points.slice(0, count)
}

/** The coefficients of Π(x − root), lowest degree first. */
const fromRoots = (roots: readonly number[]): number[] => (roots.length === 0 ? [1] : toFlat(polyFromRoots([...roots])))

/** The Toom-Cook transforms of F(m, r): y = Aᵀ[(G g) ⊙ (Bᵀ d)] for a tile d of n inputs and a filter g of r taps. */
export function winogradTransforms(m: number, r: number): WinogradTransforms {
  const n = m + r - 1
  const a = winogradPoints(n - 1)
  const f = a.map((ai, i) => a.reduce((acc, aj, j) => (j === i ? acc : acc * (ai - aj)), 1))
  const AT: Rows = Array.from({ length: m }, (_, row) => [...a.map((ai) => ai ** row), row === m - 1 ? 1 : 0])
  const G: Rows = [
    ...a.map((ai, i) => Array.from({ length: r }, (_, col) => ai ** col / (f[i] ?? 1))),
    Array.from({ length: r }, (_, col) => (col === r - 1 ? 1 : 0)),
  ]
  const BT: Rows = [
    ...a.map((_, i) => {
      const c = fromRoots(a.filter((__, j) => j !== i))
      return [...c, ...new Array<number>(n - c.length).fill(0)]
    }),
    fromRoots(a),
  ]
  return { m, r, n, points: a, AT, G, BT }
}

type Round = (v: number) => number
const exact: Round = (v) => v

const multiply = (A: Rows, B: Rows, round: Round): Rows =>
  A.map((row) => (B[0] ?? []).map((_, j) => row.reduce((acc, aik, k) => round(acc + round(aik * (B[k]?.[j] ?? 0))), 0)))
const transpose = (A: Rows): Rows => (A[0] ?? []).map((_, j) => A.map((row) => row[j] ?? 0))

/** One 2-D Winograd tile, Y = Aᵀ[(G g Gᵀ) ⊙ (Bᵀ d B)]A, every product and sum rounded by `round`. */
function winogradTile(d: Rows, g: Rows, t: WinogradTransforms, round: Round): Rows {
  const r = (M: Rows) => M.map((row) => row.map(round))
  const AT = r(t.AT)
  const G = r(t.G)
  const BT = r(t.BT)
  const U = multiply(multiply(G, r(g), round), transpose(G), round)
  const V = multiply(multiply(BT, r(d), round), transpose(BT), round)
  const M = U.map((row, i) => row.map((u, j) => round(u * (V[i]?.[j] ?? 0))))
  return multiply(multiply(AT, M, round), transpose(AT), round)
}

/** The m × m outputs of the direct cross-correlation of a tile with an r × r filter. */
function directTile(d: Rows, g: Rows, m: number, round: Round): Rows {
  const r = g.length
  return Array.from({ length: m }, (_, i) =>
    Array.from({ length: m }, (_, j) => {
      let acc = 0
      for (let u = 0; u < r; u++)
        for (let v = 0; v < r; v++) acc = round(acc + round(round(g[u]?.[v] ?? 0) * round(d[i + u]?.[j + v] ?? 0)))
      return acc
    }),
  )
}

/**
 * The mean relative error of float32 Winograd F(m × m, r × r) and of the float32 direct sum against the float64 direct
 * sum, over seeded random tiles and filters uniform on [−1, 1]: per trial max |Y − Y_exact| / max |Y_exact|.
 */
export function winogradRelativeError(m: number, r: number, trials = 8): { winograd: number; direct: number } {
  const t = winogradTransforms(m, r)
  const s = new Generator(keyFromPath(0, 'winograd-error', m, r))
  const matrix = (rows: number): Rows => {
    const v = toFlat(s.uniform([rows, rows], -1, 1))
    return Array.from({ length: rows }, (_, i) => v.slice(i * rows, (i + 1) * rows))
  }
  let winograd = 0
  let direct = 0
  for (let trial = 0; trial < trials; trial++) {
    const d = matrix(t.n)
    const g = matrix(r)
    const truth = directTile(d, g, m, exact)
    const scale = Math.max(...truth.flat().map(Math.abs))
    const error = (Y: Rows) =>
      Math.max(...Y.flatMap((row, i) => row.map((y, j) => Math.abs(y - (truth[i]?.[j] ?? 0))))) / scale
    winograd += error(winogradTile(d, g, t, Math.fround))
    direct += error(directTile(d, g, m, Math.fround))
  }
  return { winograd: winograd / trials, direct: direct / trials }
}

/** One stride-1, same-padded layer of the cost model, with its batch and Winograd tile. */
export type AlgorithmCostSpec = {
  height: number
  width: number
  inChannels: number
  outChannels: number
  kernel: number
  batch?: number
  tile?: number
  /** The kernels' transforms are kept (inference), so they cost nothing per batch. */
  precomputedKernels?: boolean
}

export type AlgorithmCosts = {
  direct: { multiplies: number }
  im2col: { multiplies: number; workspace: number }
  fft: { multiplies: number; transforms: number; pointwise: number; size: [number, number]; workspace: number }
  winograd: {
    multiplies: number
    elementwise: number
    transforms: number
    tiles: number
    tileSize: number
    workspace: number
  }
}

const constants = (A: Rows): number => A.flat().filter((v) => v !== 0 && Math.abs(v) !== 1).length
const nextPowerOfTwo = (v: number): number => 2 ** Math.ceil(Math.log2(Math.max(v, 1)))

/** Real multiplications per batch, and workspace in stored numbers, of the direct sum, im2col, FFT and Winograd. */
export function convolutionAlgorithmCosts(spec: AlgorithmCostSpec): AlgorithmCosts {
  const { height: H, width: W, inChannels: C, outChannels: Cout, kernel: k } = spec
  const batch = spec.batch ?? 1
  const m = spec.tile ?? 2
  const kernels = spec.precomputedKernels === true ? 0 : 1
  const pairs = C * Cout
  const direct = batch * H * W * k * k * pairs
  const im2colWorkspace = batch * k * k * C * H * W
  const Nh = nextPowerOfTwo(H + k - 1)
  const Nw = nextPowerOfTwo(W + k - 1)
  const P = Nh * Nw
  const half = Nh * (Math.floor(Nw / 2) + 1)
  const fftTransforms = (batch * C + kernels * pairs + batch * Cout) * P * Math.log2(P)
  const fftPointwise = batch * pairs * 4 * half
  const fftWorkspace = 2 * half * (batch * C + pairs + batch * Cout)
  const t = winogradTransforms(m, k)
  const n = t.n
  const tiles = Math.ceil(H / m) * Math.ceil(W / m)
  const elementwise = batch * tiles * pairs * n * n
  const transforms =
    batch * tiles * C * 2 * n * constants(t.BT) +
    kernels * pairs * (k + n) * constants(t.G) +
    batch * tiles * Cout * (n + m) * constants(t.AT)
  return {
    direct: { multiplies: direct },
    im2col: { multiplies: direct, workspace: im2colWorkspace },
    fft: {
      multiplies: fftTransforms + fftPointwise,
      transforms: fftTransforms,
      pointwise: fftPointwise,
      size: [Nh, Nw],
      workspace: fftWorkspace,
    },
    winograd: {
      multiplies: elementwise + transforms,
      elementwise,
      transforms,
      tiles,
      tileSize: n,
      workspace: n * n * (batch * tiles * C + pairs + batch * tiles * Cout),
    },
  }
}
