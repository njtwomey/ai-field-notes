/**
 * The MILLET pooling illustration, composed from omai-engine calls: a series with a motif and a noise burst, a fixed
 * two-feature "backbone" (windowed correlations) and the four pooling heads. Nothing is trained.
 */
import { ndcgScore } from 'omai-engine/metrics'
import { correlate, padArray } from 'omai-engine/numerics/convolution'
import { expit } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

export const T = 240
export const MOTIF = 24
const PERIOD = 12
const WINDOW = 12

export type Pooling = 'instance' | 'attention' | 'additive' | 'conjunctive'

export interface MilletSettings {
  readonly pos: number
  readonly amplitude: number
  readonly noise: number
  readonly seed: number
  readonly motif: boolean
  readonly distractor: boolean
}

export interface MilletRun {
  /** The series. */
  readonly x: number[]
  /** Start of the noise burst. */
  readonly d: number
  /** Each pooling's interpretation at every time point. */
  readonly series: Record<Pooling, number[]>
  /** NDCG@24 of each interpretation against the motif positions (NaN without a motif). */
  readonly scores: Record<Pooling, number>
}

const SIN = Array.from({ length: WINDOW }, (_, u) => Math.sin((2 * Math.PI * u) / PERIOD))
const COS = Array.from({ length: WINDOW }, (_, u) => Math.cos((2 * Math.PI * u) / PERIOD))
const ONES = new Array<number>(WINDOW).fill(1)

/** NDCG@n of a ranking of time points against the known motif positions, with n the number of motif points. */
function ndcg(score: number[], truth: boolean[]): number {
  const n = truth.filter(Boolean).length
  if (n === 0) return Number.NaN
  return ndcgScore([truth.map((v) => (v ? 1 : 0))], [score], { k: n }).estimate.value
}

/** The series, the backbone's features and the four pooling heads for one setting. */
export function milletRun(o: MilletSettings): MilletRun {
  const { pos: p, amplitude: a, noise: sigma } = o
  const g = new Generator(keyFromPath(0, o.seed))
  const x = Array.from({ length: T }, (_, t) => 0.8 * Math.sin((2 * Math.PI * t) / 60) + sigma * item(g.normal([])))
  const burst = Array.from({ length: MOTIF }, () => item(g.normal([])))
  if (o.motif) for (let u = 0; u < MOTIF; u++) x[p + u] += a * Math.sin((2 * Math.PI * u) / PERIOD)
  // The distractor is a burst of noise of similar energy, half a series away from the motif.
  const d = (p + T / 2) % (T - MOTIF)
  if (o.distractor) for (let u = 0; u < MOTIF; u++) x[d + u] += 0.9 * a * burst[u]

  // Features of the window centred on each time point (samples t − 6 to t + 5), with replicate padding at the ends.
  const padded = padArray(x, [[WINDOW / 2, WINDOW / 2 - 1]], 'edge')
  const sn = toFlat(correlate(padded, SIN, 'valid'))
  const cs = toFlat(correlate(padded, COS, 'valid'))
  const m = toFlat(correlate(padded, ONES, 'valid'))
  const m2 = toFlat(
    correlate(
      toFlat(padded).map((v) => v * v),
      ONES,
      'valid',
    ),
  )
  // z1: amplitude of the motif's frequency in the window (a phase-invariant motif detector).
  const amp = sn.map((v, t) => (2 / WINDOW) * Math.hypot(v, cs[t]))
  // z2: local standard deviation, a class-agnostic "something is happening here" feature, over its upper median.
  const spread = m.map((v, t) => Math.sqrt(Math.max(0, m2[t] / WINDOW - (v / WINDOW) ** 2)))
  const median = [...spread].sort((u, v) => u - v)[Math.floor(T / 2)]
  const z2 = spread.map((v) => v / median)

  // Heads. Classifier: logit for the motif class from z1. Attention: sigmoid of z2.
  const attn = toFlat(expit(z2.map((v) => 5 * (v - 1.3))))
  const instance = amp.map((v) => 4 * (v - 0.7))
  // Additive classifies attention-scaled embeddings; MILLET then weights those predictions by attention again.
  const additive = amp.map((v, t) => attn[t] * 4 * (attn[t] * v - 0.7))
  const conjunctive = instance.map((v, t) => attn[t] * v)
  const truth = Array.from({ length: T }, (_, t) => o.motif && t >= p && t < p + MOTIF)
  return {
    x,
    d,
    series: { instance, attention: attn, additive, conjunctive },
    scores: {
      instance: ndcg(instance, truth),
      attention: ndcg(attn, truth),
      additive: ndcg(additive, truth),
      conjunctive: ndcg(conjunctive, truth),
    },
  }
}
