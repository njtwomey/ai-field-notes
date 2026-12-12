/**
 * Probe helpers of the evaluating-representations figures. The probes themselves are omai-engine's
 * `explain.trainProbe` (a softmax probe fitted by L-BFGS) and `explain.onlineCodelength` (the online code of Voita and
 * Titov, 2020); this module holds the train/test split and the online code's block ends the figures share.
 */
import { type Key, permutation } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** A random split of rows 0 to n - 1 into training and held-out rows. */
export function splitRows(n: number, key: Key, testFraction = 0.3): { train: number[]; test: number[] } {
  const order = Array.from(toFlat(permutation(key, n)))
  const nTest = Math.round(testFraction * n)
  return { train: order.slice(nTest), test: order.slice(0, nTest) }
}

/** The ends of the online code's blocks, as shares of the rows (Voita and Titov use 0.1% to 100% on larger sets). */
export const ONLINE_BLOCKS = [0.025, 0.05, 0.1, 0.2, 0.4, 0.7, 1] as const
