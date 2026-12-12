/**
 * The multi-view figure: two two-dimensional views of the same items that share one standard normal factor s, each view
 * with its own nuisance factor of larger spread and isotropic noise. The views are generated here (a stand-in for an
 * engine two-view dataset; see OMAI_ENGINE_GAPS.md, `twoViews`); the directions come from the engine's `pca` and
 * `cca`, and the best partner for a chosen direction of view 1 from the engine's least squares, `lstsq`.
 */
import { cca, pca } from 'omai-engine/decomposition'
import { lstsq } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { pearson } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

export type Vec2 = [number, number]

const unit = (degrees: number): Vec2 => [Math.cos((degrees * Math.PI) / 180), Math.sin((degrees * Math.PI) / 180)]

/** Where the shared factor and the nuisance move each view, as unit vectors. */
export const SIGNAL_1 = unit(70)
export const NUISANCE_1 = unit(20)
export const SIGNAL_2 = unit(-30)
export const NUISANCE_2 = unit(30)

export interface TwoViewInput {
  readonly n: number
  /** The standard deviation of each view's own nuisance factor (the shared factor has 1). */
  readonly nuisance: number
  /** The standard deviation of the isotropic noise in each view. */
  readonly noise: number
  readonly seed: number
}

export interface TwoViews {
  /** Rows of each view, `[n][2]`. */
  readonly x1: Vec2[]
  readonly x2: Vec2[]
  /** The shared factor of each item. */
  readonly s: number[]
}

/** x1 = s a1 + nuisance n1 b1 + noise, x2 = s a2 + nuisance n2 b2 + noise, with s, n1 and n2 independent. */
export function twoViews(input: TwoViewInput): TwoViews {
  const g = new Generator(keyFromPath(input.seed, input.n))
  const z = toFlat(g.normal([7, input.n]))
  const at = (row: number, i: number) => z[row * input.n + i] ?? 0
  const s = Array.from({ length: input.n }, (_, i) => at(0, i))
  const view = (a: Vec2, b: Vec2, nuisanceRow: number, noiseRow: number): Vec2[] =>
    s.map((si, i) => {
      const m = input.nuisance * at(nuisanceRow, i)
      return [
        si * a[0] + m * b[0] + input.noise * at(noiseRow, i),
        si * a[1] + m * b[1] + input.noise * at(noiseRow + 1, i),
      ]
    })
  return { x1: view(SIGNAL_1, NUISANCE_1, 1, 3), x2: view(SIGNAL_2, NUISANCE_2, 2, 5), s }
}

const normalise = (v: readonly number[]): Vec2 => {
  const r = Math.hypot(v[0] ?? 0, v[1] ?? 0) || 1
  // Point the direction into the upper half plane, so that it does not flip between refits.
  const sign = (v[1] ?? 0) < 0 || ((v[1] ?? 0) === 0 && (v[0] ?? 0) < 0) ? -1 : 1
  return [(sign * (v[0] ?? 0)) / r, (sign * (v[1] ?? 0)) / r]
}

const centre = (x: readonly Vec2[]): Vec2[] => {
  const m: Vec2 = [0, 1].map((j) => x.reduce((a, r) => a + r[j], 0) / Math.max(x.length, 1)) as Vec2
  return x.map((r) => [r[0] - m[0], r[1] - m[1]])
}

const correlation = (a: readonly number[], b: readonly number[]): number => pearson(a, b).statistic

export interface ViewDirections {
  /** The first principal direction of each view. */
  readonly pca1: Vec2
  readonly pca2: Vec2
  /** The first canonical direction of each view, and the canonical correlation. */
  readonly cca1: Vec2
  readonly cca2: Vec2
  readonly rho: number
  /** |correlation| with the shared factor of each view-1 projection: principal, canonical, and the signal direction. */
  readonly pcaShared: number
  readonly ccaShared: number
  readonly signalShared: number
}

/** The principal and canonical directions of the two views (unit vectors) and how well each recovers s. */
export function viewDirections(views: TwoViews): ViewDirections {
  const p1 = pca.with({ nComponents: 1 }).fit({ x: views.x1 }).params.components[0] ?? [1, 0]
  const p2 = pca.with({ nComponents: 1 }).fit({ x: views.x2 }).params.components[0] ?? [1, 0]
  const fit = cca.with({ nComponents: 1, scale: false }).fit({ x: views.x1, y: views.x2 })
  const c1 = normalise(fit.params.xRotations.map((r) => r[0] ?? 0))
  const c2 = normalise(fit.params.yRotations.map((r) => r[0] ?? 0))
  const x1 = centre(views.x1)
  const along = (w: Vec2) => x1.map((r) => r[0] * w[0] + r[1] * w[1])
  return {
    pca1: normalise(p1),
    pca2: normalise(p2),
    cca1: c1,
    cca2: c2,
    rho: Math.abs(fit.params.correlations[0] ?? 0),
    pcaShared: Math.abs(correlation(along(normalise(p1)), views.s)),
    ccaShared: Math.abs(correlation(along(c1), views.s)),
    signalShared: Math.abs(correlation(along(SIGNAL_1), views.s)),
  }
}

export interface Pairing {
  /** The projection of view 1 on the chosen direction, and of view 2 on its best partner. */
  readonly u: number[]
  readonly v: number[]
  /** The best partner direction of view 2 (unit vector). */
  readonly partner: Vec2
  /** The correlation of u and v, the largest any view-2 direction reaches with u. */
  readonly agreement: number
  /** |correlation| of u with the shared factor. */
  readonly shared: number
}

/** Project view 1 on w and find the view-2 direction most correlated with it, by least squares of u on view 2. */
export function pairing(views: TwoViews, w: Vec2): Pairing {
  const x1 = centre(views.x1)
  const x2 = centre(views.x2)
  const u = x1.map((r) => r[0] * w[0] + r[1] * w[1])
  const beta = toFlat(lstsq(x2, u))
  const partner = normalise(beta)
  const v = x2.map((r) => r[0] * partner[0] + r[1] * partner[1])
  const agreement = correlation(u, v)
  return { u, v, partner, agreement: Math.abs(agreement), shared: Math.abs(correlation(u, views.s)) }
}
