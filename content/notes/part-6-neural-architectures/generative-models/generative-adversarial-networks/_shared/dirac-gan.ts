/**
 * The Dirac GAN of Mescheder, Geiger and Nowozin (2018): data at the single point 0, a generator that outputs the single
 * point theta, and a linear discriminator D(x) = psi x. The engine's GAN losses (`discriminatorLoss`,
 * `generatorLoss`) and R1 penalty (`r1Penalty`) give the two players' losses, `grad` their gradients, and gradient
 * steps (simultaneous or alternating) trace the dynamics around the unique equilibrium (0, 0).
 */
import { grad } from 'omai-engine/autodiff'
import { discriminatorLoss, generatorLoss, r1Penalty } from 'omai-engine/losses'
import { add, item, mul, sum, tensor, type Value } from 'omai-engine/tensor'

/** How the two players step. */
export type DiracOrder = 'simultaneous' | 'alternating'

/** The generator's objective. */
export type DiracObjective = 'non-saturating' | 'minimax'

/** Settings of a Dirac GAN run. */
export interface DiracSettings {
  readonly objective: DiracObjective
  /** R1 weight gamma (0 turns the penalty off). */
  readonly gamma: number
  readonly rate: number
  readonly order: DiracOrder
}

/** The discriminator's loss at (theta, psi) as a function of psi: logistic loss on real 0 and fake theta, plus R1. */
function discriminatorObjective(theta: number, settings: DiracSettings) {
  return (psi: Value): Value => {
    const adv = discriminatorLoss(tensor([0]), mul(psi, theta) as Value, { objective: settings.objective })
    if (settings.gamma <= 0) return adv
    // R1 at the data point 0: (gamma / 2) |dD/dx|^2 = (gamma / 2) psi^2.
    const critic = (x: Value) => sum(mul(x, psi), 1)
    return add(adv, r1Penalty(critic, [[0]], { gamma: settings.gamma }))
  }
}

/** The generator's loss at (theta, psi) as a function of theta. */
function generatorObjective(psi: number, settings: DiracSettings) {
  return (theta: Value): Value => generatorLoss(mul(theta, psi) as Value, { objective: settings.objective })
}

/** The two partial derivatives: dL_G/dtheta and dL_D/dpsi. */
export function diracGradients(theta: number, psi: number, settings: DiracSettings): [number, number] {
  const gTheta = item(grad(generatorObjective(psi, settings))(tensor([theta])) as Value)
  const gPsi = item(grad(discriminatorObjective(theta, settings))(tensor([psi])) as Value)
  return [gTheta, gPsi]
}

/** A trajectory of `steps` gradient steps from (theta0, psi0): both players descend their own loss. */
export function diracTrajectory(
  start: readonly [number, number],
  steps: number,
  settings: DiracSettings,
): { theta: number[]; psi: number[] } {
  const theta = [start[0]]
  const psi = [start[1]]
  let t = start[0]
  let p = start[1]
  for (let i = 0; i < steps; i++) {
    if (settings.order === 'simultaneous') {
      const [gt, gp] = diracGradients(t, p, settings)
      t -= settings.rate * gt
      p -= settings.rate * gp
    } else {
      // The discriminator first, then the generator against the updated discriminator.
      p -= settings.rate * diracGradients(t, p, settings)[1]
      t -= settings.rate * diracGradients(t, p, settings)[0]
    }
    theta.push(t)
    psi.push(p)
    // A diverging run stops once it has left the plotted box far behind.
    if (Math.abs(t) > 1e3 || Math.abs(p) > 1e3) break
  }
  return { theta, psi }
}
