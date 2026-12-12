/**
 * A synthetic electrocardiogram for the heartbeat figures, composed on omai-engine/random. It stands in for a missing
 * engine generator (OMAI_ENGINE_GAPS.md DS-9, `syntheticEcg` / `syntheticBeat`) and keeps the beat shapes and the
 * recipe of aifn-methods/data/signals: beats of 54 to 66 samples one after another, each ectopic with probability
 * `ectopic`, on a baseline wander w sin(2π t / 700 + φ), with white noise of standard deviation `noise`. At 60 Hz a beat
 * lasts about a second; MIT-BIH record 208 decimated to 90 Hz has a similar number of samples per beat.
 */
import { type Key, normal, split, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/**
 * One synthetic heartbeat of `length` samples, a sum of Gaussian bumps in the beat's own time u in [0, 1]: a P wave, a
 * Q dip, a sharp R spike, an S dip and a broad T wave; an ectopic beat (a premature ventricular contraction) is a wide
 * spike, a dip and a low T wave, with no P wave. The R spike peaks near 1.
 *
 * @param length The number of samples, at least 2.
 * @param ectopic Draw the ectopic shape instead of a normal beat.
 * @returns The beat's samples.
 */
export function syntheticBeat(length: number, ectopic = false): number[] {
  const g = (u: number, at: number, width: number) => Math.exp(-(((u - at) / width) ** 2))
  return Array.from({ length }, (_, k) => {
    const u = k / (length - 1)
    if (ectopic) return 0.9 * g(u, 0.38, 0.06) - 0.45 * g(u, 0.52, 0.07) + 0.25 * g(u, 0.75, 0.08)
    return (
      0.15 * g(u, 0.17, 0.05) -
      0.15 * g(u, 0.31, 0.02) +
      g(u, 0.35, 0.022) -
      0.3 * g(u, 0.4, 0.025) +
      0.35 * g(u, 0.66, 0.08)
    )
  })
}

/** Options of `syntheticEcg`. */
export interface SyntheticEcgOptions {
  /** The number of samples. */
  n: number
  /** The fraction of beats drawn with the ectopic shape, from 0 to 1 (default 0.25). */
  ectopic?: number
  /** The standard deviation of the white noise added to every sample (default 0.08). */
  noise?: number
  /** The amplitude of the baseline wander, a sinusoid of period 700 samples (default 0.2). */
  wander?: number
}

/** A synthetic ECG: the noisy trace, the trace without noise, and every beat's first sample and kind. */
export interface SyntheticEcg {
  y: number[]
  clean: number[]
  /** Every beat in order; the last may run past the end of the trace. */
  beats: { start: number; ectopic: boolean }[]
}

/**
 * A synthetic electrocardiogram of n samples (see the module comment). The beat lengths and kinds come from the first
 * of three keys split from `key` (two uniform draws per beat), the noise from the second and the wander's phase from the
 * third, so the same key gives the same trace.
 *
 * @param key The key the trace is drawn from.
 * @param options The length, the ectopic fraction, the noise and the wander.
 * @returns The trace, its clean form and its beats.
 */
export function syntheticEcg(key: Key, options: SyntheticEcgOptions): SyntheticEcg {
  const { n, ectopic = 0.25, noise = 0.08, wander = 0.2 } = options
  const [beatKey, noiseKey, phaseKey] = split(key, 3)
  const draws = toFlat(uniform(beatKey, [2 * Math.ceil(n / 50)]))
  const sum: number[] = []
  const beats: SyntheticEcg['beats'] = []
  for (let b = 0; sum.length < n; b++) {
    const isEctopic = (draws[2 * b + 1] ?? 1) < ectopic
    beats.push({ start: sum.length, ectopic: isEctopic })
    sum.push(...syntheticBeat(54 + Math.floor((draws[2 * b] ?? 0) * 13), isEctopic))
  }
  const white = toFlat(normal(noiseKey, [n]))
  const phase = 2 * Math.PI * (toFlat(uniform(phaseKey, [1]))[0] ?? 0)
  const clean = Array.from({ length: n }, (_, t) => (sum[t] ?? 0) + wander * Math.sin((2 * Math.PI * t) / 700 + phase))
  return { y: clean.map((v, t) => v + noise * (white[t] ?? 0)), clean, beats }
}
