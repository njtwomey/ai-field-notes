/**
 * The coupled SGD runs behind `CoupledSgdRuns`, in the site's stage worker, composed from omai-engine's training
 * loop: a line y = wx + b fitted by per-example SGD (`fit` with batch size 1 and plain `sgd`) on the loss
 * ½(y − wx − b)² + (λ/2)w², from w = b = 0, with the parameters read after every epoch. Both runs share the fit's key,
 * so they visit the examples in the same shuffled order each epoch, as in the coupling argument of the stability proof.
 */

import { xy } from 'omai-engine/data'
import { fit, Linear } from 'omai-engine/nn'
import { sgd } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { add, concat, mean, mul, reshape, square, sub, sum, toFlat, type Value, zeros } from 'omai-engine/tensor'

/** The runs' settings: the sample S (its first example replaced by (zx, zy) in S⁽¹⁾), the step size and the penalty. */
export interface CoupledInput {
  readonly x: number[]
  readonly y: number[]
  readonly zx: number
  readonly zy: number
  readonly eta: number
  readonly alpha: number
  readonly epochs: number
  readonly seed: number
}

/** The slope and intercept after each epoch, from the start (epochs + 1 values). */
export interface SgdPath {
  readonly slope: number[]
  readonly intercept: number[]
}

/** One SGD run on (x, y), epoch by epoch, with the shuffling key of the seed. */
function run(x: readonly number[], y: readonly number[], input: CoupledInput): SgdPath {
  const model = new Linear(1, 1)
  model.setParams({ weight: zeros([1, 1]), bias: zeros([1]) })
  const weight = (p: Record<string, unknown>) => p['weight'] as Value
  const result = fit(
    model,
    xy(
      x.map((v) => [v]),
      [...y],
    ),
    {
      objective: (p, batch, scope) =>
        add(
          mul(mean(square(sub(batch.y, reshape(scope.apply(p, batch.x), [-1])))), 0.5),
          mul(sum(square(weight(p))), input.alpha / 2),
        ),
      optimizer: sgd({ learningRate: input.eta }),
      epochs: input.epochs,
      batchSize: 1,
      key: keyFromPath(0, 'sgd-stability/order', input.seed),
      readouts: {
        line: { every: x.length, read: (p) => concat([reshape(weight(p), [1]), p['bias'] as Value], 0) },
      },
    },
  )
  const read = (result.readouts['line'] ?? []).map((r) => toFlat(r.value as Value))
  return { slope: read.map((v) => v[0]), intercept: read.map((v) => v[1]) }
}

/** The run on S and the run on S⁽¹⁾, visiting the examples in the same order. */
export function coupledSgd(input: CoupledInput, progress: (fraction: number) => void): { a: SgdPath; b: SgdPath } {
  const a = run(input.x, input.y, input)
  progress(0.5)
  const x2 = [input.zx, ...input.x.slice(1)]
  const y2 = [input.zy, ...input.y.slice(1)]
  return { a, b: run(x2, y2, input) }
}
