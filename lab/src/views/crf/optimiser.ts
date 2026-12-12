/**
 * The optimiser of a template CRF: L-BFGS with CRF++'s `-c` (L2), OWL-QN with c₁ and c₂ (L1 + L2, elastic net), SGD
 * and Adam with `-c`, a step size and a minibatch size; the controls' plain values, the number fields each optimiser
 * shows (drawn by `CrfOptimiserControls`), the training options they give (`crfTrainingOptions`) and the
 * hyperparameters of omai-engine's `crf` estimator (`crfHyper`).
 */
import type { CrfHyper } from 'omai-engine/pgm'

/** The optimisers offered. */
export type CrfOptimiser = 'lbfgs' | 'owlqn' | 'sgd' | 'adam'

export const CRF_OPTIMISERS: readonly { value: CrfOptimiser; label: string }[] = [
  { value: 'lbfgs', label: 'L-BFGS (L2)' },
  { value: 'owlqn', label: 'OWL-QN (L1 + L2)' },
  { value: 'sgd', label: 'SGD (L2)' },
  { value: 'adam', label: 'Adam (L2)' },
]

/** Minibatch sizes of SGD and Adam; 0 is the full batch (every sequence in one step). */
export const CRF_BATCHES = [1, 4, 16, 64, 256, 0] as const

/** The values of the optimiser controls; each optimiser reads the ones it uses. */
export type CrfOptimiserValue = {
  optimiser: CrfOptimiser
  /** CRF++'s `-c`: the L2 strength is c₂ = 1/(2C) (L-BFGS, SGD, Adam). */
  C: number
  /** OWL-QN's L1 and L2 coefficients. */
  c1: number
  c2: number
  /** SGD and Adam: the step size and the sequences per step (0: all of them). */
  stepSize: number
  batchSize: number
}

/** The controls' values at first. */
export function crfOptimiserDefaults(
  defaults: Partial<Omit<CrfOptimiserValue, 'stepSize'>> & { stepSize?: number } = {},
): CrfOptimiserValue {
  const optimiser = defaults.optimiser ?? 'lbfgs'
  return {
    optimiser,
    C: defaults.C ?? 1,
    c1: defaults.c1 ?? 0.5,
    c2: defaults.c2 ?? 0.01,
    stepSize: defaults.stepSize ?? (optimiser === 'adam' ? 0.05 : 0.1),
    batchSize: defaults.batchSize ?? 16,
  }
}

/** A number field of an optimiser: its key in the values, label, bounds and suggested values. */
export type CrfOptimiserField = {
  key: 'C' | 'c1' | 'c2' | 'stepSize'
  label: string
  min: number
  log?: boolean
  ladder: readonly number[]
}

const C_FIELD = (l2: string): CrfOptimiserField => ({
  key: 'C',
  label: `-c C (${l2})`,
  min: 1e-4,
  log: true,
  ladder: [0.1, 1, 10, 100],
})

/** The number fields an optimiser shows (SGD and Adam also show the batch size). */
export function crfOptimiserFields(o: CrfOptimiser): readonly CrfOptimiserField[] {
  switch (o) {
    case 'owlqn':
      return [
        { key: 'c1', label: 'c₁ (L1)', min: 0, log: true, ladder: [0.05, 0.2, 0.5, 1, 2] },
        { key: 'c2', label: 'c₂ (L2)', min: 0, ladder: [0, 0.01, 0.1, 0.5] },
      ]
    case 'sgd':
      return [
        C_FIELD('L2'),
        { key: 'stepSize', label: 'step size', min: 1e-5, log: true, ladder: [0.01, 0.05, 0.1, 0.3] },
      ]
    case 'adam':
      return [C_FIELD('L2'), { key: 'stepSize', label: 'step size', min: 1e-5, log: true, ladder: [0.01, 0.05, 0.1] }]
    default:
      return [C_FIELD('L2: c₂ = 1/2C')]
  }
}

/** Whether an optimiser takes minibatches. */
export const usesBatches = (o: CrfOptimiser) => o === 'sgd' || o === 'adam'

/** The plain training options of the chosen optimiser (CRF++'s C as c₂ = 1/(2C)). */
export type CrfTraining = {
  optimizer: CrfOptimiser
  c1: number
  c2: number
  stepSize?: number
  batchSize?: number
}

/** The training options of the controls' values. */
export function crfTrainingOptions(v: CrfOptimiserValue): CrfTraining {
  switch (v.optimiser) {
    case 'owlqn':
      return { optimizer: 'owlqn', c1: v.c1, c2: v.c2 }
    case 'sgd':
    case 'adam':
      return { optimizer: v.optimiser, c1: 0, c2: 1 / (2 * v.C), stepSize: v.stepSize, batchSize: v.batchSize }
    default:
      return { optimizer: 'lbfgs', c1: 0, c2: 1 / (2 * v.C) }
  }
}

/**
 * The hyperparameters of omai-engine's `crf` estimator for a training: `lbfgs` (OWL-QN when c₁ > 0), or the
 * `gradient` solver of `crfEstimatorSolvers` with the SGD or Adam optimiser, its learning rate and batch (0: every
 * sequence).
 */
export function crfHyper(o: CrfTraining): Pick<CrfHyper, 'algorithm' | 'c1' | 'c2' | 'solver'> {
  if (o.optimizer === 'sgd' || o.optimizer === 'adam')
    return {
      algorithm: 'gradient',
      c1: 0,
      c2: o.c2,
      solver: {
        kind: 'gradient',
        optimiser: { kind: o.optimizer },
        learningRate: o.stepSize ?? 0.1,
        batch: o.batchSize ?? 16,
      },
    }
  return { algorithm: 'lbfgs', c1: o.optimizer === 'owlqn' ? o.c1 : 0, c2: o.c2 }
}

/** A short description of the regularisation of a training run, e.g. "L-BFGS, -c 1 (c₂ = 0.5)". */
export function describeOptimiser(o: CrfTraining): string {
  const C = o.c2 > 0 ? 1 / (2 * o.c2) : Number.POSITIVE_INFINITY
  const c = Number.isFinite(C) ? `-c ${Number(C.toPrecision(3))}` : 'no L2'
  switch (o.optimizer) {
    case 'owlqn':
      return `OWL-QN, c₁ = ${o.c1}, c₂ = ${o.c2}`
    case 'sgd':
      return `SGD (η = ${o.stepSize}, batch ${batchName(o.batchSize)}), ${c}`
    case 'adam':
      return `Adam (η = ${o.stepSize}, batch ${batchName(o.batchSize)}), ${c}`
    default:
      return `L-BFGS, ${c}`
  }
}

/** A batch size in words: 0 is the full batch. */
export const batchName = (b: number | undefined) => (b === 0 ? 'full' : String(b ?? 16))
