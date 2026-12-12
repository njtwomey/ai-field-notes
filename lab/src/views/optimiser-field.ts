/**
 * The optimiser of a small network's training run: Adam with a typed learning rate, or full-batch L-BFGS (an omai-engine
 * `fit` phase of `{ lbfgs: { memory }, steps }`) with its memory. Offer L-BFGS only where the whole training set fits
 * one evaluation; its iterations are line-searched steps on the full objective, so the iteration count means the same.
 * The choice is plain data, so a page holds it in `useParams` and a worker run receives it as is:
 *
 *   const { values, set } = useParams({ ...optimiserField({ stepSize: 0.01 }) })   // the defaults
 *   // a Select of values.optimiser, a NumberField of stepSize (log, ladder optimiserSuggestions()) or memory
 *   method: trainingMethodOf(values)                                              // in the run's input
 *   fit(model, data, { loss, ...fitOptionsOf(method, epochs) })                   // in the worker
 */
import type { FitOptions } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'

export type OptimiserFieldOptions = {
  /** Adam's initial learning rate (default 0.01). */
  stepSize?: number
  /** Adam's suggested rates (default around `stepSize`). */
  suggestions?: readonly number[]
  /** Offer full-batch L-BFGS (default true). */
  lbfgs?: boolean
  /** The case first chosen (default `adam`). */
  initial?: 'adam' | 'lbfgs'
  /** The row's label. */
  label?: string
  /** Adam's label, e.g. 'AdamW (decoupled decay)' when the run uses it. */
  adamLabel?: string
}

/** The chosen optimiser and both cases' settings (the unchosen one is kept for when the reader switches back). */
export type OptimiserSettings = {
  optimiser: 'adam' | 'lbfgs'
  /** Adam's learning rate. */
  stepSize: number
  /** L-BFGS's memory m (curvature pairs kept). */
  memory: number
}

/** The plain training method a worker run receives. */
export type TrainingMethod =
  { method: 'adam'; stepSize: number; batchSize?: number; clipNorm?: number } | { method: 'lbfgs'; memory: number }

/** The optimiser's initial settings (L-BFGS memory 10), to spread into a page's `useParams`. */
export function optimiserField(options: OptimiserFieldOptions = {}): OptimiserSettings {
  const { stepSize = 0.01, lbfgs = true, initial = 'adam' } = options
  return { optimiser: lbfgs ? initial : 'adam', stepSize, memory: 10 }
}

/** The suggested Adam rates of the options: given, or a third of, equal to and three times `stepSize`. */
export function optimiserSuggestions(options: OptimiserFieldOptions = {}): readonly number[] {
  const stepSize = options.stepSize ?? 0.01
  return options.suggestions ?? [stepSize / 3, stepSize, stepSize * 3].map((v) => Number(v.toPrecision(2)))
}

/** The plain training method of the settings (`batchSize` for Adam's minibatches, default the whole set). */
export function trainingMethodOf(
  v: OptimiserSettings,
  extra: { batchSize?: number; clipNorm?: number } = {},
): TrainingMethod {
  if (v.optimiser === 'lbfgs') return { method: 'lbfgs', memory: v.memory }
  return { method: 'adam', stepSize: v.stepSize, ...extra }
}

/**
 * The omai-engine `fit` options of a training method over `epochs` passes: Adam as the optimiser of one phase (with
 * the minibatch size and gradient clipping), or one L-BFGS phase of `epochs` full-batch iterations.
 */
export function fitOptionsOf(
  m: TrainingMethod,
  epochs: number,
): Pick<FitOptions, 'optimizer' | 'epochs' | 'phases' | 'batchSize' | 'clipNorm'> {
  if (m.method === 'lbfgs') return { phases: [{ name: 'lbfgs', lbfgs: { memory: m.memory }, steps: epochs }] }
  return {
    optimizer: adam({ learningRate: m.stepSize }),
    epochs,
    ...(m.batchSize === undefined ? {} : { batchSize: m.batchSize }),
    ...(m.clipNorm === undefined ? {} : { clipNorm: m.clipNorm }),
  }
}

/** A short label of the chosen optimiser, for captions and readouts. */
export const optimiserLabel = (v: OptimiserSettings) =>
  v.optimiser === 'lbfgs' ? `L-BFGS (full batch, m = ${v.memory})` : `Adam (η = ${v.stepSize})`
