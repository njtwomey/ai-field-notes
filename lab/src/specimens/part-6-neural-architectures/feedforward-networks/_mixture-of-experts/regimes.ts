/**
 * Regime datasets for the mixture-of-experts showcase: rows drawn from a few regimes, each a line, a plane or a
 * linear boundary, chosen by a gate over the input, with the regime of every row kept so the fitted gate can be
 * scored against it. Inputs are uniform on a box (sorted when 1-D); regression targets add Gaussian noise, class
 * labels are Bernoulli draws of σ(f). Drawn from omai-engine's seeded uniform and normal draws; the generators are
 * figure-specific (omai-engine's piecewiseLinear has no regime labels), so the figure composes them.
 */
import { keyFromPath, normal, uniformStream } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export type SetName = 'piecewise' | 'interleaved' | 'mixture' | 'quadrants' | 'checkerboard'
export type Task = 'regression' | 'classification'

export const SETS: Record<SetName, { readonly label: string; readonly dims: 1 | 2; readonly task: Task }> = {
  piecewise: { label: 'piecewise linear (1-D)', dims: 1, task: 'regression' },
  interleaved: { label: 'interleaved functions (1-D)', dims: 1, task: 'regression' },
  mixture: { label: 'overlapping regimes (1-D)', dims: 1, task: 'regression' },
  quadrants: { label: 'a plane per quadrant (2-D)', dims: 2, task: 'regression' },
  checkerboard: { label: 'a boundary per quadrant (2-D classes)', dims: 2, task: 'classification' },
}

/** A regime model: its box, its gate over the regimes, each regime's function, and the noise. */
export interface RegimeModel {
  readonly task: Task
  readonly regimes: number
  readonly lower: readonly number[]
  readonly upper: readonly number[]
  readonly gate: (x: readonly number[]) => number[]
  /** The regime's mean (regression) or log-odds (classification). */
  readonly fn: (x: readonly number[], k: number) => number
  readonly noiseSd: number
}

/** A drawn dataset: inputs [n][d], targets or labels, the regime of each row, and the truth. */
export interface RegimeData {
  readonly name: SetName
  readonly x: number[][]
  readonly y: number[]
  readonly regime: number[]
  readonly model: RegimeModel
  readonly description: string
  /** The squared error (regression) or error rate (classification) of the true conditional mean. */
  readonly bayesRisk: number
}

const oneHot = (K: number, k: number) => Array.from({ length: K }, (_, j) => (j === k ? 1 : 0))
const fmt = (v: number) => (Math.abs(v) < 0.005 ? '0' : v.toFixed(2))
const sigmoid = (f: number) => 1 / (1 + Math.exp(-f))

/** The quadrant of a point, counter-clockwise from the positive one: 0 (+, +), 1 (−, +), 2 (−, −), 3 (+, −). */
const quadrantOf = (a: number, b: number) => (b >= 0 ? (a >= 0 ? 0 : 1) : a < 0 ? 2 : 3)

function modelOf(name: SetName): { model: RegimeModel; n: number; description: string } {
  const u = uniformStream(keyFromPath(0, 'lab/moe-data', name, 'lines'))
  const z = Array.from(toFlat(normal(keyFromPath(0, 'lab/moe-data', name, 'lines-normal'), [16])))
  switch (name) {
    case 'piecewise': {
      // Three lines on equal thirds of [−3, 3], slopes of alternating sign, a jump of ±1 at each breakpoint.
      const K = 3
      const noise = 0.15
      const breaks = Array.from({ length: K + 1 }, (_, j) => -3 + (6 * j) / K)
      const slopes: number[] = []
      const intercepts: number[] = []
      let start = 0.5 * (z[0] ?? 0)
      for (let k = 0; k < K; k++) {
        const b = (k % 2 === 0 ? 1 : -1) * (0.5 + u())
        if (k > 0) start = (slopes[k - 1] ?? 0) * (breaks[k] ?? 0) + (intercepts[k - 1] ?? 0) + (k % 2 === 1 ? 1 : -1)
        slopes.push(b)
        intercepts.push(start - b * (breaks[k] ?? 0))
      }
      const piece = (x: number) => Math.min(K - 1, Math.max(0, Math.floor(((x + 3) / 6) * K)))
      return {
        n: 200,
        model: {
          task: 'regression',
          regimes: K,
          lower: [-3],
          upper: [3],
          gate: (r) => oneHot(K, piece(r[0] ?? 0)),
          fn: (r, k) => (intercepts[k] ?? 0) + (slopes[k] ?? 0) * (r[0] ?? 0),
          noiseSd: noise,
        },
        description: `200 noisy points (sd ${noise}) from ${K} lines on [−3, 3] with breakpoints at ${breaks
          .slice(1, -1)
          .map(fmt)
          .join(', ')}.`,
      }
    }
    case 'interleaved': {
      // Two lines taking turns over four equal bands of [−3, 3].
      const bands = 4
      const lines = [
        { a: 0.6, b: 0.8 },
        { a: -0.6, b: -0.5 },
      ]
      const band = (x: number) => Math.min(bands - 1, Math.max(0, Math.floor(((x + 3) / 6) * bands)))
      return {
        n: 240,
        model: {
          task: 'regression',
          regimes: 2,
          lower: [-3],
          upper: [3],
          gate: (r) => oneHot(2, band(r[0] ?? 0) % 2),
          fn: (r, k) => (lines[k]?.a ?? 0) + (lines[k]?.b ?? 0) * (r[0] ?? 0),
          noiseSd: 0.1,
        },
        description: `240 points from two lines that take turns over ${bands} bands of [−3, 3], noise sd 0.1.`,
      }
    }
    case 'mixture': {
      // Two lines chosen by a soft gate softmax(c_k x / 1.5), c = (−3, 3): mixed in the middle, decided at the ends.
      const K = 2
      const overlap = 1.5
      const lines = Array.from({ length: K }, (_, k) => ({ a: z[k] ?? 0, b: (k % 2 === 0 ? 1 : -1) * (0.5 + u()) }))
      const c = Array.from({ length: K }, (_, k) => -3 + (6 * k) / (K - 1))
      return {
        n: 300,
        model: {
          task: 'regression',
          regimes: K,
          lower: [-3],
          upper: [3],
          gate: (r) => {
            const s = c.map((ck) => (ck * (r[0] ?? 0)) / overlap)
            const m = Math.max(...s)
            const e = s.map((v) => Math.exp(v - m))
            const total = e.reduce((a, b) => a + b, 0)
            return e.map((v) => v / total)
          },
          fn: (r, k) => (lines[k]?.a ?? 0) + (lines[k]?.b ?? 0) * (r[0] ?? 0),
          noiseSd: 0.2,
        },
        description: `300 points from ${K} lines chosen by a soft gate over x (overlap ${overlap}), noise sd 0.2.`,
      }
    }
    case 'quadrants':
    case 'checkerboard': {
      const classification = name === 'checkerboard'
      const sharpness = 6
      const centres = [
        [1, 1],
        [-1, 1],
        [-1, -1],
        [1, -1],
      ]
      const planes = centres.map((c, q) => {
        if (!classification) return { w: [z[3 * q] ?? 0, z[3 * q + 1] ?? 0], b: z[3 * q + 2] ?? 0 }
        const angle = 2 * Math.PI * u()
        const w = [Math.cos(angle), Math.sin(angle)]
        return { w, b: -((w[0] ?? 0) * (c[0] ?? 0) + (w[1] ?? 0) * (c[1] ?? 0)) }
      })
      const scale = classification ? sharpness : 1
      return {
        n: classification ? 400 : 300,
        model: {
          task: classification ? 'classification' : 'regression',
          regimes: 4,
          lower: [-2, -2],
          upper: [2, 2],
          gate: (r) => oneHot(4, quadrantOf(r[0] ?? 0, r[1] ?? 0)),
          fn: (r, k) => {
            const p = planes[k] ?? { w: [0, 0], b: 0 }
            return scale * ((p.w[0] ?? 0) * (r[0] ?? 0) + (p.w[1] ?? 0) * (r[1] ?? 0) + p.b)
          },
          noiseSd: classification ? 0 : 0.15,
        },
        description: classification
          ? `400 points on [−2, 2]² labelled by a differently oriented linear boundary in each quadrant (logistic slope ${sharpness}).`
          : '300 points on [−2, 2]² with a different plane in each quadrant and noise sd 0.15.',
      }
    }
  }
}

/** The Bayes risk of a model, averaged over a fine grid of its box (the inputs are uniform). */
function bayesRiskOf(model: RegimeModel): number {
  const G = model.lower.length === 1 ? 2000 : 200
  const axis = (c: number) =>
    Array.from(
      { length: G },
      (_, i) => (model.lower[c] ?? 0) + (((model.upper[c] ?? 0) - (model.lower[c] ?? 0)) * (i + 0.5)) / G,
    )
  const points = model.lower.length === 1 ? axis(0).map((x) => [x]) : axis(1).flatMap((b) => axis(0).map((a) => [a, b]))
  let total = 0
  for (const r of points) {
    const g = model.gate(r)
    if (model.task === 'regression') {
      const f = g.map((_, k) => model.fn(r, k))
      const mean = g.reduce((a, w, k) => a + w * (f[k] ?? 0), 0)
      total += model.noiseSd ** 2 + g.reduce((a, w, k) => a + w * ((f[k] ?? 0) - mean) ** 2, 0)
    } else {
      const p = g.reduce((a, w, k) => a + w * sigmoid(model.fn(r, k)), 0)
      total += Math.min(p, 1 - p)
    }
  }
  return total / points.length
}

/** Draw a dataset: inputs uniform on the box, the regime from the gate, the target from the regime. */
export function regimeData(name: SetName): RegimeData {
  const { model, n, description } = modelOf(name)
  const d = model.lower.length
  const ux = uniformStream(keyFromPath(0, 'lab/moe-data', name, 'x'))
  const x = Array.from({ length: n }, () =>
    Array.from({ length: d }, (_, c) => (model.lower[c] ?? 0) + ((model.upper[c] ?? 0) - (model.lower[c] ?? 0)) * ux()),
  )
  if (d === 1) x.sort((a, b) => (a[0] ?? 0) - (b[0] ?? 0))
  const pick = uniformStream(keyFromPath(0, 'lab/moe-data', name, 'regime'))
  const coin = uniformStream(keyFromPath(0, 'lab/moe-data', name, 'labels'))
  const eps = toFlat(normal(keyFromPath(0, 'lab/moe-data', name, 'noise'), [n]))
  const regime: number[] = []
  const y: number[] = []
  x.forEach((r, i) => {
    const g = model.gate(r)
    let k = g.indexOf(1)
    if (g.filter((w) => w > 0).length !== 1) {
      // A soft gate: draw the regime from its probabilities.
      const v = pick()
      let acc = 0
      k = g.length - 1
      for (let j = 0; j < g.length; j++) {
        acc += g[j] ?? 0
        if (v < acc) {
          k = j
          break
        }
      }
    }
    regime.push(k)
    const f = model.fn(r, k)
    y.push(model.task === 'regression' ? f + model.noiseSd * (eps[i] ?? 0) : coin() < sigmoid(f) ? 1 : 0)
  })
  return { name, x, y, regime, model, description, bayesRisk: bayesRiskOf(model) }
}
