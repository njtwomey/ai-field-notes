/**
 * Preference losses as functions of the margin z = β h, where h is the difference between the chosen and the rejected
 * response's log-ratio to the reference (the generalised preference optimisation view): DPO's logistic loss,
 * conservative DPO with label smoothing ε, IPO's squared loss with target margin 1 (τ = β / 2), and the hinge
 * max(0, 1 − z) of SLiC. Losses from omai-engine's `dpo` and `ipo`, the hinge from `relu`, and the gradient weight
 * −dL/dz from `valueAndGrad`.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { dpo, ipo } from 'omai-engine/losses'
import { item, relu, sub, sum, tensor, type Value } from 'omai-engine/tensor'

/** The margin losses of the figure. */
export type MarginLoss = 'dpo' | 'cdpo' | 'ipo' | 'hinge'

/** The loss of one pair whose margin is z, with the reference log-ratios at zero and β = 1. */
function marginLoss(kind: MarginLoss, z: Value, epsilon: number): Value {
  const batch = { policyChosen: z, policyRejected: [0], referenceChosen: [0], referenceRejected: [0] }
  if (kind === 'dpo') return dpo(batch, { beta: 1 })
  if (kind === 'cdpo') return dpo(batch, { beta: 1, labelSmoothing: epsilon })
  // IPO regresses h onto 1/(2τ); with τ = 1/2 and β = 1 the target margin is 1.
  if (kind === 'ipo') return ipo(batch, { tau: 0.5 })
  return sum(relu(sub(1, z)))
}

/** The loss and the gradient weight −dL/dz of one margin loss at z. */
export function marginPoint(kind: MarginLoss, z: number, epsilon: number): { loss: number; weight: number } {
  const { value, grad } = valueAndGrad((v: Value) => marginLoss(kind, v, epsilon))(tensor([z]))
  return { loss: item(value), weight: -item(grad as Value) }
}

/** Loss and gradient-weight curves of each margin loss on a grid of margins. */
export function marginCurves(zs: readonly number[], epsilon: number) {
  const kinds: MarginLoss[] = ['dpo', 'cdpo', 'ipo', 'hinge']
  return Object.fromEntries(
    kinds.map((kind) => {
      const pts = zs.map((z) => marginPoint(kind, z, epsilon))
      return [kind, { loss: pts.map((p) => p.loss), weight: pts.map((p) => p.weight) }]
    }),
  ) as Record<MarginLoss, { loss: number[]; weight: number[] }>
}
