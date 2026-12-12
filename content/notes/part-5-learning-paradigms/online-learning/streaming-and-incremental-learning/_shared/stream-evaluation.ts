/**
 * One Hoeffding tree on a drifting stream, scored three ways for the figure of `evaluating-learners-on-data-streams`
 * (run in the stage worker by `stream-evaluation.stage.ts`): prequentially (each example predicted before it is
 * learnt), on a holdout set fixed at the start, and against the true error under the concept in force, which the
 * engine stream's truth makes computable.
 *
 * The true error at step t is the chance the tree misclassifies a fresh example from the stream at t. With label noise
 * rho a label is replaced by a random one of the two classes with probability rho, so for a tree that disagrees with
 * the concept's rule on a share d of inputs the error is rho/2 + (1 - rho) d. During a gradual transition an example
 * comes from the new concept with probability `mix`, and d is the mixture of the two disagreements. d is estimated on
 * `test` standard normal inputs drawn once.
 */
import { toFlat } from 'omai-engine/tensor'
import { hoeffdingTreeOf, predictTree } from 'omai-engine/trees'
import { driftingStream, type StreamSettings, streamTree, testInputs } from './stream-learners'

export interface EvaluationInput extends StreamSettings {
  /** Steps between evaluations of the true and holdout errors. */
  readonly every: number
  /** Test inputs used to estimate them. */
  readonly test: number
}

export interface EvaluationResult {
  /** 1 where the tree misclassified the example before learning it. */
  readonly errors: number[]
  readonly predictions: number[]
  readonly labels: number[]
  /** The steps (examples learnt) at which the true and holdout errors were computed. */
  readonly checkpoints: number[]
  /** The error on a fresh example from the concept in force. */
  readonly trueError: number[]
  /** The error on a holdout set drawn from the first concept. */
  readonly holdoutError: number[]
  readonly changepoints: number[]
}

/** Run the tree over the stream and score it. */
export function evaluateOnStream(
  input: EvaluationInput,
  progress: (fraction: number) => void = () => {},
): EvaluationResult {
  const rows = driftingStream(input)
  const truth = rows.source.truth
  const tree = streamTree(rows)
  const X = testInputs(input.seed, input.test, input.dim)
  const rules = Array.from({ length: truth.concepts }, (_, c) => X.map((x) => truth.predict(c, x)))
  const info = { classes: [0, 1], nFeatures: input.dim }
  const disagreement = (pred: readonly number[], c: number) =>
    pred.reduce((s, p, i) => s + (p === rules[c]?.[i] ? 0 : 1), 0) / Math.max(1, pred.length)
  const noisy = (d: number) => input.noise / 2 + (1 - input.noise) * d

  let s = tree.init()
  const out: EvaluationResult = {
    errors: [],
    predictions: [],
    labels: rows.y,
    checkpoints: [],
    trueError: [],
    holdoutError: [],
    changepoints: rows.changepoints,
  }
  const T = rows.y.length
  for (let t = 0; t < T; t++) {
    const p = tree.predict(s, rows.x[t] ?? [])
    out.predictions.push(p)
    out.errors.push(p === rows.y[t] ? 0 : 1)
    s = tree.teach(s, t, 1)
    if ((t + 1) % input.every === 0) {
      const pred = Array.from(toFlat(predictTree(hoeffdingTreeOf(s, info), X)))
      const { from, to, mix } = truth.transitionAt(Math.min(t + 1, T - 1))
      out.checkpoints.push(t + 1)
      out.trueError.push(noisy((1 - mix) * disagreement(pred, from) + mix * disagreement(pred, to)))
      out.holdoutError.push(noisy(disagreement(pred, 0)))
      if ((t + 1) % (input.every * 25) === 0) progress(t / T)
    }
  }
  progress(1)
  return out
}
