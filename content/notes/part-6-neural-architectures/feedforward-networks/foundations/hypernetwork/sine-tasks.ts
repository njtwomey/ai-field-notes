/** The sine-task family of the hypernetwork figure and the shapes of its networks, shared by the stage and the widget. */

/** The task box and the input range of every task. */
export const AMPLITUDE: [number, number] = [0.5, 2]
export const PHASE: [number, number] = [0, Math.PI]
export const X_RANGE: [number, number] = [-5, 5]
/** The target regressor, 1-16-1 with tanh, and the hypernetwork's hidden widths. */
export const TARGET = [1, 16, 1]
export const HIDDEN = [32, 32]
/** The comparison network on (a, φ, x). */
export const CONCAT = [3, 32, 32, 1]

/** The conditioning vector the networks see: amplitude and phase scaled to [−1, 1]. */
export const condition = (a: number, phase: number): number[] => [
  (2 * (a - AMPLITUDE[0])) / (AMPLITUDE[1] - AMPLITUDE[0]) - 1,
  (2 * (phase - PHASE[0])) / (PHASE[1] - PHASE[0]) - 1,
]
