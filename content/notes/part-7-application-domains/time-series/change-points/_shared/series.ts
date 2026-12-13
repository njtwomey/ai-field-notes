/**
 * The test series of the run-length figure: piecewise series with segment boundaries at a constant hazard and a
 * parameter per segment (mean shifts, variance shifts, Poisson rate shifts and switches between two AR(1) regimes),
 * composed from omai-engine draws, and the British coal-mining disaster counts.
 *
 * The generators stand in for missing engine datasets (OMAI_ENGINE_GAPS.md DS-9: `changepointSeries` with a least
 * jump or ratio between neighbouring segments, `arRegimes`, `coalMining`); the counts are copied from the record
 * aifn-methods shipped.
 */
import { gamma, Generator, geometric, keyFromPath, poisson } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

/** What a generated series depends on. */
export interface SeriesSpec {
  readonly dataset: DataKey
  readonly n: number
  readonly meanGap: number
  readonly seed: number
  readonly jump: number
  readonly noiseSd: number
  readonly sdRatio: number
  readonly rateRatio: number
  readonly arSd: number
}

export type DataKey = 'mean' | 'variance' | 'poisson' | 'ar' | 'coal'
export const DATA_OPTIONS: { value: DataKey; label: string }[] = [
  { value: 'mean', label: 'mean shifts' },
  { value: 'variance', label: 'variance shifts' },
  { value: 'poisson', label: 'Poisson shifts (counts)' },
  { value: 'ar', label: 'AR regimes ($a$ = 0.9, −0.7)' },
  { value: 'coal', label: 'coal-mining disasters (1851–1962)' },
]
export const COUNTS: readonly DataKey[] = ['poisson', 'coal']

/** A series with its time index and the indices where its true segments begin (none for real data). */
export interface Series {
  values: number[]
  times: number[]
  truth: number[]
}

/**
 * British coal-mining disasters (explosions that killed ten or more men) per year, 1851–1962: Jarrett (1979), counted
 * by year as in Carlin, Gelfand and Smith (1992).
 */
const COAL_MINING = [
  4, 5, 4, 0, 1, 4, 3, 4, 0, 6, 3, 3, 4, 0, 2, 6, 3, 3, 5, 4, 5, 3, 1, 4, 4, 1, 5, 5, 3, 4, 2, 5, 2, 2, 3, 4, 2, 1, 3,
  2, 2, 1, 1, 1, 1, 3, 0, 0, 1, 0, 1, 1, 0, 0, 3, 1, 0, 3, 2, 2, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0, 1, 1,
  0, 2, 3, 3, 1, 1, 2, 1, 1, 1, 1, 2, 4, 2, 0, 0, 0, 1, 4, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1,
]

const key = (seed: number, ...path: (string | number)[]) => keyFromPath(0, 'content/bocpd', seed, ...path)
const indices = (n: number) => Array.from({ length: n }, (_, i) => i)

/** Segment starts: 0, then geometric gaps of mean `meanGap` (a constant hazard), each at least 5, until one reaches n. */
function segmentStarts(seed: number, n: number, meanGap: number, minGap = 5): number[] {
  const gaps = toFlat(geometric(key(seed, 'gaps'), 1 / meanGap, [Math.ceil(n / minGap) + 1]))
  const starts = [0]
  let at = 0
  for (const g of gaps) {
    at += Math.max(minGap, Number(g))
    if (at >= n) break
    starts.push(at)
  }
  return starts
}

/** Draw until the value differs enough from the previous segment's (at most 100 tries), so every change is visible. */
function apart(draw: () => number, previous: number | undefined, farEnough: (a: number, b: number) => boolean): number {
  let v = draw()
  for (let i = 0; i < 100 && previous !== undefined && !farEnough(v, previous); i++) v = draw()
  return v
}

/**
 * The piecewise test series of Adams and MacKay's model: segment boundaries at a constant hazard and a parameter per
 * segment, drawn independently (each far enough from its neighbour's). Mean shifts: N(μⱼ, sd²) with μⱼ ~ N(0, jump²).
 * Variance shifts: N(0, σⱼ²) with σⱼ log-uniform on [0.3, 3]. Poisson shifts: Poisson(λⱼ) with λⱼ ~ Gamma(2, 0.5). AR
 * regimes: xₜ = a xₜ₋₁ + eₜ with a alternating 0.9 and −0.7, the lag carried across boundaries, after 200 burn-in steps.
 */
export function makeSeries(p: SeriesSpec): Series {
  if (p.dataset === 'coal') return { values: COAL_MINING, times: COAL_MINING.map((_, i) => 1851 + i), truth: [] }
  const { n, meanGap, seed } = p
  const starts = segmentStarts(seed, n, meanGap)
  const ends = starts.map((_, j) => starts[j + 1] ?? n)
  const params = new Generator(key(seed, 'params'))
  const noise = toFlat(new Generator(key(seed, 'values')).normal([n + 200]))
  const values = new Array<number>(n).fill(0)
  let previous: number | undefined
  if (p.dataset === 'mean') {
    starts.forEach((start, j) => {
      const mean = apart(
        () => p.jump * item(params.normal([])),
        previous,
        (a, b) => Math.abs(a - b) >= p.noiseSd,
      )
      previous = mean
      for (let i = start; i < ends[j]; i++) values[i] = mean + p.noiseSd * noise[i]
    })
  } else if (p.dataset === 'variance') {
    const [lo, hi] = [Math.log(0.3), Math.log(3)]
    starts.forEach((start, j) => {
      const sd = apart(
        () => Math.exp(item(params.uniform([], lo, hi))),
        previous,
        (a, b) => Math.max(a / b, b / a) >= p.sdRatio,
      )
      previous = sd
      for (let i = start; i < ends[j]; i++) values[i] = sd * noise[i]
    })
  } else if (p.dataset === 'poisson') {
    starts.forEach((start, j) => {
      let tries = 0
      const rate = apart(
        () => toFlat(gamma(key(seed, 'params', j, tries++), [1], 2))[0] / 0.5,
        previous,
        (a, b) => Math.max(a / b, b / a) >= p.rateRatio,
      )
      previous = rate
      const counts = toFlat(poisson(key(seed, 'values', j), rate, [ends[j] - start]))
      for (let i = start; i < ends[j]; i++) values[i] = Number(counts[i - start])
    })
  } else {
    const burn = 200
    const regimeOf = (t: number) => {
      if (t < burn) return 0
      let j = 0
      while (j + 1 < starts.length && starts[j + 1] <= t - burn) j++
      return j % 2
    }
    const coefficient = [0.9, -0.7]
    let last = 0
    for (let t = 0; t < n + burn; t++) {
      last = coefficient[regimeOf(t)] * last + p.arSd * noise[t]
      if (t >= burn) values[t - burn] = last
    }
  }
  return { values, times: indices(n), truth: starts.slice(1) }
}
