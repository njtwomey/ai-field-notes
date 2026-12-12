/**
 * A series that switches between oscillators (time-series-representation-learning figure): each regime is a sine wave
 * of its own period with a random phase at every switch, plus Gaussian noise, and regimes last a geometric number of
 * steps. Every regime has mean 0 and variance 1/2 plus the noise variance, so the mean and spread of a window do not
 * tell the regimes apart; only the rhythm does. Randomness comes from omai-engine keys.
 */

import { keyFromPath, normal } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { uniformStream } from './corpora'

/** The periods, in steps, of the three regimes. */
export const REGIME_PERIODS = [8, 11, 15]

export interface RegimeSeries {
  readonly x: number[]
  /** The regime (index into REGIME_PERIODS) at every step. */
  readonly regime: number[]
}

/**
 * Draw a regime-switching series.
 *
 * @param length - Steps.
 * @param meanDuration - The mean number of steps a regime lasts (geometric durations).
 * @param noise - The standard deviation of the added noise.
 * @param seed - The seed.
 * @param stream - Which stream of the seed (training and held-out series use different streams).
 * @returns The series and its regimes.
 */
export function oscillatorRegimes(
  length: number,
  meanDuration: number,
  noise: number,
  seed: number,
  stream: number,
): RegimeSeries {
  const u = uniformStream(seed, 71, stream)
  const eps = toFlat(normal(keyFromPath(seed, 72, stream), [length])) as number[]
  const x: number[] = []
  const regime: number[] = []
  let r = Math.min(REGIME_PERIODS.length - 1, Math.floor(u() * REGIME_PERIODS.length))
  let phase = 2 * Math.PI * u()
  for (let t = 0; t < length; t++) {
    if (t > 0 && u() < 1 / meanDuration) {
      // Switch to one of the other regimes, with a fresh phase.
      r =
        (r + 1 + Math.min(REGIME_PERIODS.length - 2, Math.floor(u() * (REGIME_PERIODS.length - 1)))) %
        REGIME_PERIODS.length
      phase = 2 * Math.PI * u()
    }
    phase += (2 * Math.PI) / (REGIME_PERIODS[r] as number)
    x.push(Math.sin(phase) + noise * (eps[t] as number))
    regime.push(r)
  }
  return { x, regime }
}
