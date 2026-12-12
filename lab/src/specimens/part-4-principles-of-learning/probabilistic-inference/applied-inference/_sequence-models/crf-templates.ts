/**
 * The template CRF's training run, shared by the page and its worker: omai-engine's linear-chain `crf` over CRF++
 * templates (`crfppExtractor`) on the toy part-of-speech corpus (./toy-pos), trained one iteration at a time through
 * its session by L-BFGS, OWL-QN or SGD, with the curves of the tape.
 */
import { crf, crfData, crfppExtractor, type CrfParams } from 'omai-engine/pgm'
import { metricSeries } from 'omai-engine/trace'
import { toyPosCorpus, TOY_POS_TAGS } from './toy-pos'

/** The first sentences train the tagger; the rest are held out. */
export const TRAIN = 36

export type Optimiser = 'lbfgs' | 'owlqn' | 'l2sgd'

/** What one training run is given (cloneable, posted to the worker). */
export interface CrfTemplatesInput {
  readonly templates: string
  /** CRF++'s -f: strings seen fewer times are dropped. */
  readonly minFrequency: number
  readonly optimiser: Optimiser
  /** L1 and L2 coefficients: the objective adds c1 ‖λ‖₁ + c2 ‖λ‖² (c1 only for OWL-QN). */
  readonly c1: number
  readonly c2: number
  /** The most iterations (epochs for SGD). */
  readonly maxIterations: number
}

export interface CrfTemplatesResult {
  readonly params: CrfParams
  readonly history: {
    readonly iteration: number[]
    /** The penalised objective: −log-likelihood + c1 ‖λ‖₁ + c2 ‖λ‖². */
    readonly objective: number[]
    /** The (pseudo-)gradient norm. */
    readonly gradient: number[]
    readonly nonzeros: number[]
  }
  /** The training −log-likelihood at the end (without the penalty). */
  readonly nll: number
  readonly iterations: number
  readonly converged: boolean
  readonly ms: number
}

export function trainTemplates(input: CrfTemplatesInput, progress: (f: number) => void): CrfTemplatesResult {
  const train = toyPosCorpus().slice(0, TRAIN)
  const estimator = crf({
    features: crfppExtractor(input.templates),
    algorithm: input.optimiser,
    c1: input.optimiser === 'owlqn' ? input.c1 : 0,
    c2: input.c2,
    maxIterations: input.maxIterations,
    minAttributeFrequency: input.minFrequency,
    labels: TOY_POS_TAGS,
  })
  const started = performance.now()
  const session = estimator.session(
    crfData(
      train.map((s) => s.rows),
      train.map((s) => s.labels),
    ),
  )
  while (session.status === undefined) {
    session.advance({ steps: 1 })
    progress(Math.min(1, session.t / input.maxIterations))
  }
  const fitted = session.fittedAt(session.t)
  const run = session.run()
  const objective = metricSeries(run, 'solver/objective')
  return {
    params: fitted.params,
    history: {
      iteration: [...objective.steps],
      objective: objective.values,
      gradient: metricSeries(run, 'solver/gradient').values,
      nonzeros: metricSeries(run, 'solver/nonzeros').values,
    },
    nll: train.reduce((a, s) => a - fitted.logLikelihood(s.rows, s.labels), 0),
    iterations: session.t,
    converged: session.status === 'converged',
    ms: performance.now() - started,
  }
}
