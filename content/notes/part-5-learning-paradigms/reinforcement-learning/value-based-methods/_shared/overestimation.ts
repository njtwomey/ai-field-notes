/**
 * Overestimation by the maximum over fitted action values, after van Hasselt, Guez and Silver (2016, Figure 2): every
 * action has the same true value V*(s), each action's estimate is a polynomial (omai `polyfit`) fitted to that value
 * at its own sample of states, and the maximum over the estimates sits above V*(s). The double estimate takes the
 * action that maximises one set of fits and reads its value from a second set fitted to other states.
 */
import { polyfit, polyval } from 'omai-engine/numerics/polynomial'
import { keyFromPath, normal } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

export type TrueValue = 'sine' | 'bump'

export interface OverestimationOptions {
  readonly truth: TrueValue
  /** Number of actions, all with the true value V*(s). */
  readonly actions: number
  /** Degree of the fitted polynomials. */
  readonly degree: number
  /** Standard deviation of noise added to the sampled values (0: exact samples, as in the paper). */
  readonly noise: number
  readonly seed: number
}

/** States span [-6, 6]; samples sit at the integers. */
export const S_MIN = -6
export const S_MAX = 6
const GRID = 241

export const trueValue = (truth: TrueValue, s: number) => (truth === 'sine' ? Math.sin(s) : 2 * Math.exp(-s * s))

/**
 * The integer states of action a's sample: all of -6 … 6 except two adjacent interior ones, which differ between actions
 * (the end points stay, so no fit extrapolates).
 */
export function sampleStates(a: number, actions: number, shift: number): number[] {
  const n = S_MAX - S_MIN + 1
  const positions = n - 3
  const drop = 1 + ((Math.round((a * positions) / Math.max(1, actions)) + shift) % positions)
  return Array.from({ length: n }, (_, i) => S_MIN + i).filter((_, i) => i !== drop && i !== drop + 1)
}

export interface Overestimation {
  readonly s: number[]
  readonly truth: number[]
  /** One fitted curve per action (the first set). */
  readonly fits: number[][]
  readonly maxEstimate: number[]
  readonly doubleEstimate: number[]
  /** Sample points of the first action, for the chart. */
  readonly samples: { readonly s: number[]; readonly q: number[] }
  /** Mean of the estimate minus V* over the states. */
  readonly maxBias: number
  readonly doubleBias: number
}

/** Fit one set of action-value curves; `set` 0 or 1 chooses the sampled states and the noise draws. */
function fitSet(o: OverestimationOptions, set: number, grid: readonly number[]) {
  return Array.from({ length: o.actions }, (_, a) => {
    const states = sampleStates(a, o.actions, set === 0 ? 0 : 5)
    const draws =
      o.noise > 0 ? Array.from(toArray(normal(keyFromPath(o.seed, set, a), [states.length])) as number[]) : []
    const q = states.map((s, i) => trueValue(o.truth, s) + o.noise * (draws[i] ?? 0))
    // Fit in the scaled variable s / 6 for conditioning.
    const c = polyfit(
      states.map((s) => s / S_MAX),
      q,
      o.degree,
    )
    return {
      curve: Array.from(
        toArray(
          polyval(
            grid.map((s) => s / S_MAX),
            c,
          ),
        ) as number[],
      ),
      states,
      q,
    }
  })
}

export function overestimation(o: OverestimationOptions): Overestimation {
  const s = Array.from({ length: GRID }, (_, i) => S_MIN + ((S_MAX - S_MIN) * i) / (GRID - 1))
  const truth = s.map((x) => trueValue(o.truth, x))
  const first = fitSet(o, 0, s)
  const second = fitSet(o, 1, s)
  const maxEstimate: number[] = []
  const doubleEstimate: number[] = []
  s.forEach((_, i) => {
    let best = 0
    first.forEach((f, a) => {
      if ((f.curve[i] ?? -Infinity) > (first[best]?.curve[i] ?? -Infinity)) best = a
    })
    maxEstimate.push(first[best]?.curve[i] ?? 0)
    doubleEstimate.push(second[best]?.curve[i] ?? 0)
  })
  const meanGap = (xs: number[]) => xs.reduce((acc, v, i) => acc + v - (truth[i] ?? 0), 0) / xs.length
  return {
    s,
    truth,
    fits: first.map((f) => f.curve),
    maxEstimate,
    doubleEstimate,
    samples: { s: first[0]?.states ?? [], q: first[0]?.q ?? [] },
    maxBias: meanGap(maxEstimate),
    doubleBias: meanGap(doubleEstimate),
  }
}
