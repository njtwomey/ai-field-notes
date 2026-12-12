/**
 * The one trained network of the classifier dashboard: a two-hidden-layer tanh perceptron on standardised inputs,
 * trained full batch with AdamW (decoupled weight decay) on the binary cross-entropy of its logit.
 */

import { xy } from 'omai-engine/data'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { fit, mlp, Tanh } from 'omai-engine/nn'
import { expit } from 'omai-engine/numerics/special'
import { adamw } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

type Rows = number[][]

/**
 * Train the network and return its probability of class 1.
 *
 * @param x - Training rows `[n, 2]`.
 * @param y - Labels 0 or 1.
 * @param width - Units in each hidden layer.
 * @returns The trained network's P(class 1 | x) for any rows.
 */
export function fitMlpProbability(x: Rows, y: readonly number[], width: number): (rows: Rows) => number[] {
  const scaler = standardScaler().fit({ x })
  const net = mlp([2, width, width, 1], { activation: () => new Tanh(), key: keyFromPath(0, 'dash/mlp') })
  fit(
    net,
    xy(
      scaler.transform(x),
      y.map((v) => [v]),
    ),
    {
      loss: (p, t) => binaryCrossEntropyWithLogits(p, t),
      optimizer: adamw({ learningRate: 0.03, weightDecay: 1e-4 }),
      epochs: 250,
    },
  )
  return (rows) => toFlat(expit(net.forward(scaler.transform(rows))))
}
