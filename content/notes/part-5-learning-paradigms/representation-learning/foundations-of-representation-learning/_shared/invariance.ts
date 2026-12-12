/**
 * The invariance figure: signals on a ring of twelve sensors in three classes of shape, each recorded at a canonical
 * position with a random scale and Gaussian noise; a shift round the ring is the transformation. Five encoders with known
 * symmetry are measured the way a learnt representation is measured:
 *
 * - `raw`: the signal itself;
 * - `dense`: a fixed random fully connected layer with ReLU (engine `Linear`, `ReLU`), which shares no weights across
 *   positions;
 * - `conv`: a fixed random circular convolution with ReLU (engine `Conv1d` with circular padding), equivariant to shifts;
 * - `pooled`: the same followed by an average over positions (engine `AdaptiveAvgPool1d`), invariant to shifts;
 * - `split`: the pooled features beside the phase of the first Fourier coefficient of the signal (engine `rfft`), as a
 *   point on the unit circle that a shift of g sensors turns by 30g degrees: an invariant part and an equivariant part.
 *
 * The measures: how far a shift moves the code (invariance error), how well the best linear map predicts the shifted
 * code from the unshifted one, fitted and scored on random smooth signals (Lenc and Vedaldi's equivariance error, by
 * `lstsq`), and how well a one-nearest-neighbour probe (`kNearest`) recovers the class from five labelled signals per
 * class and the shift from many. For the split code the class probe reads the invariant part and the shift probe the
 * equivariant part.
 */
import { AdaptiveAvgPool1d, Conv1d, Flatten, functional, Linear, ReLU, Sequential } from 'omai-engine/nn'
import { rfft } from 'omai-engine/numerics/fourier'
import { lstsq } from 'omai-engine/numerics/linalg'
import { kNearest } from 'omai-engine/numerics/spatial'
import { foldIn, Generator, keyFromPath } from 'omai-engine/random'
import { tensor, toArray, toFlat } from 'omai-engine/tensor'

/** Sensors on the ring. */
export const SENSORS = 12
export const CLASSES = 3
export const CLASS_NAMES = ['one bump', 'two bumps', 'bump and shoulder']
/** Labelled signals per class for the class probe. */
export const LABELLED = 5
const CHANNELS = 4
const TEST = 300
/** The default standard deviation of the sensor noise. */
export const NOISE = 0.15

export type EncoderId = 'raw' | 'dense' | 'conv' | 'pooled' | 'split'
/** The features each probe reads: all of them, except for the split code. */
export const PARTS: Record<EncoderId, { class?: [number, number]; shift?: [number, number] }> = {
  raw: {},
  dense: {},
  conv: {},
  pooled: {},
  split: { class: [0, 4], shift: [4, 6] },
}

export const ENCODERS: { value: EncoderId; label: string }[] = [
  { value: 'raw', label: 'raw signal' },
  { value: 'dense', label: 'dense layer' },
  { value: 'conv', label: 'convolution' },
  { value: 'pooled', label: 'convolution + pooling' },
  { value: 'split', label: 'pooled + Fourier phase' },
]

/** The three class shapes at the canonical position, each with zero mean and unit standard deviation. */
export const TEMPLATES: number[][] = [
  (a: number) => Math.exp(2 * Math.cos(a)),
  (a: number) => Math.exp(2 * Math.cos(a)) + Math.exp(2 * Math.cos(a - (5 * Math.PI) / 6)),
  (a: number) => Math.exp(2 * Math.cos(a)) + 0.6 * Math.exp(2 * Math.cos(a - (2 * Math.PI) / 3)),
].map((f) => {
  const v = Array.from({ length: SENSORS }, (_, i) => f((2 * Math.PI * i) / SENSORS))
  const m = v.reduce((s, x) => s + x, 0) / SENSORS
  const sd = Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / SENSORS)
  return v.map((x) => (x - m) / sd)
})

/** The signal shifted round the ring by g sensors. */
export function roll(x: readonly number[], g: number): number[] {
  const n = x.length
  return Array.from({ length: n }, (_, i) => x[(((i - g) % n) + n) % n] ?? 0)
}

/** The five encoders, built once from fixed random weights. Each maps rows of signals to rows of features. */
export function makeEncoders(seed = 1): Record<EncoderId, (x: number[][]) => number[][]> {
  const k = keyFromPath(seed, 41)
  const convolution = new Sequential(new Conv1d(1, CHANNELS, 3, { padding: 1, paddingMode: 'circular' }), new ReLU())
  const conv = functional(convolution)
  const convParams = conv.init(foldIn(k, 0))
  const poolNet = functional(new Sequential(new AdaptiveAvgPool1d(1), new Flatten()))
  const dense = functional(new Sequential(new Linear(SENSORS, CHANNELS * SENSORS), new ReLU()))
  const denseParams = dense.init(foldIn(k, 1))
  const channels = (x: number[][]) => conv.apply(convParams, tensor(x.map((r) => [r])))
  const pooled = (x: number[][]) => toArray(poolNet.apply({}, channels(x))) as number[][]
  const phase = (x: number[][]) =>
    x.map((r) => {
      const f = rfft(r)
      const re = toFlat(f.re)[1] ?? 0
      const im = toFlat(f.im)[1] ?? 0
      const m = Math.hypot(re, im) || 1
      return [re / m, im / m]
    })
  return {
    raw: (x) => x.map((r) => [...r]),
    dense: (x) => toArray(dense.apply(denseParams, tensor(x))) as number[][],
    conv: (x) => (toArray(channels(x)) as number[][][]).map((c) => c.flat()),
    pooled,
    split: (x) => {
      const p = pooled(x)
      const q = phase(x)
      return p.map((r, i) => [...r, ...(q[i] ?? [])])
    },
  }
}

export interface Measures {
  /** Mean squared change of the code under a shift, over twice its total variance (0: invariant). */
  readonly invarianceError: number
  /** Held-out residual of the best linear map from r(x) to r(gx), over the variance of r(gx), averaged over g. */
  readonly equivarianceError: number
  /** One-nearest-neighbour accuracy for the class from five labelled signals per class, at random shifts. */
  readonly classAccuracy: number
  /** One-nearest-neighbour accuracy for the shift, from half of the test signals. */
  readonly shiftAccuracy: number
}

const sq = (a: readonly number[], b: readonly number[]) => a.reduce((s, v, i) => s + (v - (b[i] ?? 0)) ** 2, 0)

function totalVariance(rows: readonly (readonly number[])[]): number {
  const n = rows.length
  const mean = (rows[0] ?? []).map((_, j) => rows.reduce((s, r) => s + (r[j] ?? 0), 0) / n)
  return rows.reduce((s, r) => s + sq(r, mean), 0) / n
}

/** Measure one encoder on fresh noisy signals under all twelve shifts. */
export function measure(
  encode: (x: number[][]) => number[][],
  parts: { class?: [number, number]; shift?: [number, number] } = {},
  noiseScale = NOISE,
  seed = 1,
): Measures {
  const g = new Generator(keyFromPath(seed, 42))
  const scale = toFlat(g.uniform([TEST], 0.8, 1.2))
  const noise = toArray(g.normal([TEST, SENSORS])) as number[][]
  const signals = Array.from({ length: TEST }, (_, i) =>
    (TEMPLATES[i % CLASSES] ?? []).map((v, j) => (scale[i] ?? 1) * v + noiseScale * (noise[i]?.[j] ?? 0)),
  )
  const classes = signals.map((_, i) => i % CLASSES)
  const byShift = Array.from({ length: SENSORS }, (_, s) => encode(signals.map((x) => roll(x, s))))
  const base = byShift[0] ?? []
  const variance = totalVariance(byShift.flat())
  let moved = 0
  for (let s = 1; s < SENSORS; s++)
    moved += (byShift[s] ?? []).reduce((acc, r, i) => acc + sq(r, base[i] ?? []), 0) / TEST
  const invarianceError = variance > 0 ? moved / (SENSORS - 1) / (2 * variance) : 0

  // Lenc-Vedaldi on random smooth signals (harmonics up to the third): fit r(gx) ~ [r(x), 1] M_g on the first half,
  // score on the second.
  const half = TEST / 2
  const coefficients = toArray(g.normal([TEST, 7])) as number[][]
  const smooth = coefficients.map((c) =>
    Array.from({ length: SENSORS }, (_, i) => {
      const a = (2 * Math.PI * i) / SENSORS
      return (
        (c[0] ?? 0) +
        [1, 2, 3].reduce((s, f) => s + (c[2 * f - 1] ?? 0) * Math.cos(f * a) + (c[2 * f] ?? 0) * Math.sin(f * a), 0)
      )
    }),
  )
  const smoothCodes = Array.from({ length: SENSORS }, (_, s) => encode(smooth.map((x) => roll(x, s))))
  const design = (smoothCodes[0] ?? []).map((r) => [...r, 1])
  let residual = 0
  for (let s = 1; s < SENSORS; s++) {
    const target = smoothCodes[s] ?? []
    const m = toArray(lstsq(design.slice(0, half), target.slice(0, half))) as number[][]
    const err =
      design.slice(half).reduce((acc, r, i) => {
        const predicted = (m[0] ?? []).map((_, j) => r.reduce((a, v, k) => a + v * (m[k]?.[j] ?? 0), 0))
        return acc + sq(predicted, target[half + i] ?? [])
      }, 0) / half
    const v = totalVariance(target.slice(half))
    residual += v > 0 ? err / v : 0
  }
  const equivarianceError = residual / (SENSORS - 1)

  // One-nearest-neighbour probes on randomly shifted signals, scored on the second half.
  const shiftOf = toFlat(g.integers(0, SENSORS, [TEST]))
  const features = signals.map((_, i) => byShift[shiftOf[i] ?? 0]?.[i] ?? [])
  const probe = (train: number[], labels: readonly number[], part?: [number, number]) => {
    const read = part === undefined ? features : features.map((r) => r.slice(part[0], part[1]))
    const nearest = toFlat(
      kNearest(
        train.map((i) => read[i] ?? []),
        read.slice(half),
        1,
      ).indices,
    )
    return nearest.reduce((acc: number, j, i) => acc + (labels[train[j] ?? 0] === labels[half + i] ? 1 : 0), 0) / half
  }
  const fewLabels = Array.from({ length: LABELLED * CLASSES }, (_, i) => i)
  const firstHalf = Array.from({ length: half }, (_, i) => i)
  return {
    invarianceError,
    equivarianceError,
    classAccuracy: probe(fewLabels, classes, parts.class),
    shiftAccuracy: probe(firstHalf, shiftOf, parts.shift),
  }
}
