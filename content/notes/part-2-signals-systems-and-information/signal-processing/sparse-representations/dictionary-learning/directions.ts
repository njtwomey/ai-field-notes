import { ksvdAlgorithm, modAlgorithm, sparseEncode } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, toArray, toFlat, transpose } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The dictionary update rule: the method of optimal directions, or K-SVD. */
export type DictionaryUpdate = 'mod' | 'ksvd'

/** The angles of the three hidden directions, in radians. */
export const HIDDEN = [0.3, 1.25, 2.4]
/** Points per hidden direction. */
const PER = 30

/**
 * The training signals, 2 × 90: point i lies on hidden direction i mod 3, at a signed distance between 0.25 and 1
 * from the origin, plus Gaussian noise of standard deviation `noise` in each coordinate.
 */
export function directionData(noise: number): number[][] {
  const gen = (part: string) => new Generator(keyFromPath(0, 'dictionary-learning/directions', part))
  const n = HIDDEN.length * PER
  const size = toFlat(gen('size').uniform([n], 0.25, 1))
  const sign = toFlat(gen('sign').uniform([n], 0, 1))
  const e = toFlat(gen('noise').normal([2, n]))
  const Y: number[][] = [[], []]
  for (let i = 0; i < n; i++) {
    const a = HIDDEN[i % HIDDEN.length]
    const c = size[i] * (sign[i] < 0.5 ? -1 : 1)
    Y[0].push(c * Math.cos(a) + noise * e[i])
    Y[1].push(c * Math.sin(a) + noise * e[n + i])
  }
  return Y
}

/** One round of the fit: the atoms (columns of a 2 × k matrix), the codes and the objective. */
export type Round = { D: number[][]; X: number[][]; objective: number; replaced: number }

/**
 * Dictionary learning with one atom per signal, traced round by round for at most 40 rounds, stopping once the
 * objective changes by less than 10⁻⁶ of itself. The start is `k` training signals drawn at random (`signals`) or `k`
 * random Gaussian directions (`directions`), both from keys named by `start`. An atom is replaced in a round when no
 * signal's code over the previous dictionary uses it.
 */
export function learnDirections(
  Y: number[][],
  k: number,
  update: DictionaryUpdate,
  init: 'signals' | 'directions',
  start: number,
): Round[] {
  // omai takes the signals and the atoms as rows: X is n × 2, the dictionary k × 2 and the codes n × k.
  const X = transpose(Y)
  const m = Y.length
  const n = Y[0].length
  const options =
    init === 'directions'
      ? { init: new Generator(keyFromPath(0, start, 'init')).normal([k, m]), tol: 1e-6 }
      : { key: keyFromPath(0, start), tol: 1e-6 }
  const algorithm = update === 'ksvd' ? ksvdAlgorithm(X, k, 1, options) : modAlgorithm(X, k, 1, options)
  const rounds: Round[] = []
  let previous: Float64Array | null = null
  // An exact fit also ends the run: the relative change of a zero objective is rounding noise and never settles.
  const exact = 1e-9 * Math.hypot(...Y.flat())
  for (const { state } of iterate(algorithm, { maxSteps: 40 })) {
    const dictionary = fromStorage(state.dictionary, [k, m], 'float64')
    let replaced = 0
    if (previous) {
      const used = toArray(
        sparseEncode(X, fromStorage(previous, [k, m], 'float64'), { algorithm: 'omp', nNonzeroCoefs: 1 }),
      ) as number[][]
      for (let j = 0; j < k; j++) if (used.every((row) => row[j] === 0)) replaced += 1
    }
    previous = state.dictionary
    rounds.push({
      D: toArray(transpose(dictionary)) as number[][],
      X: toArray(transpose(fromStorage(state.code, [n, k], 'float64'))) as number[][],
      objective: state.error ** 2 / 2,
      replaced,
    })
    if (state.error <= exact) break
  }
  return rounds
}

/** The largest angle, in degrees, between a hidden direction and the learnt atom nearest it (atoms are lines). */
export function worstAngle(D: number[][]): number {
  const k = D[0].length
  return Math.max(
    ...HIDDEN.map((a) => {
      let best = 90
      for (let j = 0; j < k; j++) {
        const cos = Math.abs(Math.cos(a) * D[0][j] + Math.sin(a) * D[1][j]) / Math.hypot(D[0][j], D[1][j])
        best = Math.min(best, (Math.acos(Math.min(1, cos)) * 180) / Math.PI)
      }
      return best
    }),
  )
}
