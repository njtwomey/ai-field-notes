/**
 * The plane-map figure's heavy part, run in the site's stage worker: the visit density of 30,000 iterates of the Hénon
 * or Chirikov standard map, the first orbit for the animation, and the Lyapunov spectrum, all from omai-engine's
 * tensor-valued maps (`henonMap`, `standardMap`, `orbit`, `lyapunovExponents` by Benettin's QR method). They take
 * about half a second, too slow for the main thread on every change of the parameter.
 */
import { henonMap, lyapunovExponents, orbit, standardMap, type IteratedMap } from 'omai-engine/dynamics'
import { histogram2d } from 'omai-engine/stats'
import { toArray, toFlat } from 'omai-engine/tensor'

export type PlaneMapKind = 'henon' | 'standard'

/** What to compute: the map and its parameter, the drawing box and raster, the starts and the orbit lengths. */
export interface PlaneMapsInput {
  readonly kind: PlaneMapKind
  readonly p: number
  readonly xr: readonly [number, number]
  readonly yr: readonly [number, number]
  readonly nx: number
  readonly ny: number
  /** Starts of the orbits that fill the raster; the first also gives the animated orbit and the spectrum. */
  readonly starts: readonly (readonly number[])[]
  /** Iterates in the raster, shared among the starts. */
  readonly total: number
  /** Iterates dropped from each raster orbit before it is counted. */
  readonly discard: number
  /** Points of the animated first orbit, from its start. */
  readonly reveal: number
}

export interface PlaneMapsResult {
  /** The input it was computed for. */
  readonly kind: PlaneMapKind
  readonly p: number
  /** log(1 + visits) on the raster: cell centres x [nx], y [ny], rows z [ny][nx]. */
  readonly picture: { x: number[]; y: number[]; z: number[][] }
  /** The first orbit, `reveal` points from its start. */
  readonly first: { x: number[]; y: number[] }
  /** The Lyapunov exponents, largest first. */
  readonly spectrum: number[]
}

const TAU = 2 * Math.PI
const wrap = (v: number) => ((v % TAU) + TAU) % TAU

/**
 * omai's standard map is unwrapped (θ and p on the line); the figure draws it on the torus [0, 2π)², so its points are
 * taken modulo 2π, which is the same map since sin θ has period 2π.
 */
function points(map: IteratedMap, kind: PlaneMapKind, x0: readonly number[], n: number, transient: number) {
  const flat = toFlat(orbit(map, [...x0], { n, transient }))
  const xs: number[] = []
  const ys: number[] = []
  for (let i = 0; i + 1 < flat.length; i += 2) {
    const a = flat[i] ?? Number.NaN
    const b = flat[i + 1] ?? Number.NaN
    xs.push(kind === 'standard' ? wrap(a) : a)
    ys.push(kind === 'standard' ? wrap(b) : b)
  }
  return { xs, ys }
}

export function planeMaps(input: PlaneMapsInput, progress: (fraction: number) => void): PlaneMapsResult {
  const { kind, p, xr, yr, nx, ny, starts, total, discard, reveal } = input
  const map = kind === 'henon' ? henonMap(p, 0.3) : standardMap(p)
  const per = Math.floor(total / starts.length)
  const xs: number[] = []
  const ys: number[] = []
  starts.forEach((s, i) => {
    const o = points(map, kind, s, per, discard)
    xs.push(...o.xs)
    ys.push(...o.ys)
    progress((0.6 * (i + 1)) / starts.length)
  })
  // Rows index y bins and columns x bins, as the raster wants.
  const counts = toArray(histogram2d(ys, xs, { bins: [ny, nx], range: [[...yr], [...xr]] }).counts) as number[][]
  const z = counts.map((row) => row.map((c) => Math.log1p(c)))
  const x = Array.from({ length: nx }, (_, j) => xr[0] + ((j + 0.5) * (xr[1] - xr[0])) / nx)
  const y = Array.from({ length: ny }, (_, i) => yr[0] + ((i + 0.5) * (yr[1] - yr[0])) / ny)
  const start = starts[0] ?? [0, 0]
  const first = points(map, kind, start, reveal, 0)
  progress(0.7)
  const spectrum = lyapunovExponents(map, [...start], { n: 3000, transient: 500 }).sort((a, b) => b - a)
  progress(1)
  return { kind, p, picture: { x, y, z }, first: { x: first.xs, y: first.ys }, spectrum }
}
