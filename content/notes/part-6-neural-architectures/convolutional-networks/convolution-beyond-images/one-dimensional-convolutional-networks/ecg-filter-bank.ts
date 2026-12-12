/**
 * The synthetic electrocardiograms, targets, matched filters and detector of the one-dimensional CNN filter-bank figure,
 * shared by the widget and its training stage. The ECG comes from the heartbeat figures' generator in
 * sparse-representations/_shared/synthetic-ecg.ts, composed on omai-engine/random (it stands in for the missing engine
 * generator, gap DS-9 `syntheticEcg` / `syntheticBeat`).
 */
import { conv1d } from 'omai-engine/nn'
import { padArray } from 'omai-engine/numerics/convolution'
import { keyFromPath } from 'omai-engine/random'
import { add, fromStorage, full, pad, reshape, sub, toFlat, type Tensor, type Value } from 'omai-engine/tensor'
import {
  syntheticBeat,
  syntheticEcg,
} from '../../../../part-2-signals-systems-and-information/signal-processing/sparse-representations/_shared/synthetic-ecg'

/** Kernel taps; the kernel reads 22 samples before the output position and 41 after, so tap 22 sits on the R peak. */
export const K = 64
export const OFFSET = 22
/** Samples in the training and test traces (about 30 and 40 beats at 60 Hz). */
export const N_TRAIN = 1800
export const N_TEST = 2400
/** Width of the moving average subtracted to remove baseline wander. */
const DETREND = 121
/** Width (standard deviation, samples) of the soft target around each R peak. */
const TARGET_WIDTH = 1.5
/** A detected peak counts as a hit within this many samples of an R peak of its kind. */
const TOLERANCE = 3

export type Event = { t: number; kind: 0 | 1 }
export type Trace = { x: Float64Array; events: Event[] }

/** The padding that makes output t read inputs t − OFFSET … t + K − 1 − OFFSET (applied once to each trace). */
export const padToWindow = (x: Value) =>
  pad(x, [
    [0, 0],
    [0, 0],
    [OFFSET, K - 1 - OFFSET],
  ])

/**
 * A synthetic ECG with its baseline wander removed (a moving average over DETREND samples subtracted) and the R peak
 * of every complete beat: the beat's start plus the position of the peak in the beat shape of its length and kind.
 */
export function ecgTrace(key: string, n: number, noise: number): Trace {
  const ecg = syntheticEcg(keyFromPath(0, key), { n, ectopic: 0.3, noise, wander: 0.2 })
  const y = fromStorage(Float64Array.from(ecg.y), [1, 1, n], 'float64')
  const half = (DETREND - 1) / 2
  const trend = conv1d(
    padArray(
      y,
      [
        [0, 0],
        [0, 0],
        [half, half],
      ],
      'edge',
    ),
    full([1, 1, DETREND], 1 / DETREND),
  )
  const x = Float64Array.from(toFlat(sub(y, trend)))
  const events: Event[] = []
  for (let i = 0; i + 1 < ecg.beats.length; i++) {
    const b = ecg.beats[i]
    const shape = syntheticBeat(ecg.beats[i + 1].start - b.start, b.ectopic)
    const t = b.start + shape.indexOf(Math.max(...shape))
    if (t < n) events.push({ t, kind: b.ectopic ? 1 : 0 })
  }
  return { x, events }
}

/** Two soft target channels: a Gaussian bump at each R peak, in the channel of the beat's kind. */
export function targets(tr: Trace): Tensor {
  const n = tr.x.length
  const y = new Float64Array(2 * n)
  for (const e of tr.events) {
    for (let t = Math.max(0, e.t - 8); t < Math.min(n, e.t + 9); t++) {
      const v = Math.exp(-((t - e.t) ** 2) / (2 * TARGET_WIDTH ** 2))
      y[e.kind * n + t] = Math.max(y[e.kind * n + t], v)
    }
  }
  return fromStorage(y, [1, 2, n], 'float64')
}

/** The beat shape of a 60-sample beat of each kind, R peak on tap OFFSET, mean removed and scaled to unit norm. */
export const TEMPLATES: number[][] = [false, true].map((ectopic) => {
  const b = syntheticBeat(60, ectopic)
  const r = b.indexOf(Math.max(...b))
  const w = Array.from({ length: K }, (_, u) => b[u - OFFSET + r] ?? 0)
  const m = w.reduce((a, v) => a + v, 0) / K
  const z = w.map((v) => v - m)
  const norm = Math.hypot(...z)
  return z.map((v) => v / norm)
})

export type Params = { w: Value; b: Value }
/** The logits on a trace already padded by `padToWindow`. */
export const logits = (p: Params, x: Value) => add(conv1d(x, p.w), reshape(p.b, [1, 2, 1]))

/** Peaks above half the channel's largest response, matched to R peaks of the channel's kind. */
export function detections(r: ArrayLike<number>, events: Event[], kind: 0 | 1) {
  let top = -Infinity
  for (let t = 0; t < r.length; t++) top = Math.max(top, r[t])
  const wanted = events.filter((e) => e.kind === kind).map((e) => e.t)
  const found = new Set<number>()
  let falseAlarms = 0
  for (let t = 1; t + 1 < r.length; t++) {
    if (r[t] <= 0.5 * top || r[t] < r[t - 1] || r[t] <= r[t + 1]) continue
    const hit = wanted.find((s) => Math.abs(s - t) <= TOLERANCE)
    if (hit === undefined) falseAlarms++
    else found.add(hit)
  }
  return { found: found.size, of: wanted.length, falseAlarms }
}
