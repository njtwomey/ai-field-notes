import { psisLoo, pseudoBmaPlusWeights, pseudoBmaWeights, stackingWeights } from 'omai-engine/probprog'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, mean, softmax, take, toFlat, type Tensor } from 'omai-engine/tensor'
import { drawData, logLikDraws, polynomialEvidence, predictiveLogDensity, type Target } from './blr'

/**
 * The study of the model-weights figure: BMA, pseudo-BMA, pseudo-BMA+ and stacking weights of degree 1, 3 and 5
 * Bayesian polynomial regressions on the first n points of one growing sample, beside each model's held-out log
 * predictive density per point. Run in the stage worker.
 */

export const CANDIDATES = [1, 3, 5] as const
export const SIZES = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]
/** Bayesian-bootstrap replicates of pseudo-BMA+. */
const BOOTSTRAP = 1000

export type Rule = 'bma' | 'pseudo' | 'pseudoPlus'

export interface WeightsInput {
  target: Target
  noise: number
  alpha: number
  seed: number
}

/** One sample size: each rule's weights, the stacking weights and the held-out log density, one value per candidate. */
export interface WeightsRow {
  w: Record<Rule, number[]>
  stacking: number[]
  heldOut: number[]
}

/** The study, with the design it was made with. */
export interface WeightsStudy {
  input: WeightsInput
  rows: WeightsRow[]
}

/** Every sample size of the study: about 2.3 s. */
export function modelWeights(input: WeightsInput): WeightsStudy {
  const { target, noise, alpha, seed } = input
  const all = drawData(`bma/${target}/${seed}`, SIZES[SIZES.length - 1], noise, target)
  const fresh = drawData(`bma/${target}/fresh`, 2000, noise, target)
  const beta = 1 / (noise * noise)
  // regression1d sorts its inputs, so a random order makes the first n points a uniform sample.
  const order = toFlat(new Generator(keyFromPath(0, `bma/order/${seed}`)).permutation(SIZES[SIZES.length - 1]))
  const rows = SIZES.map((n) => {
    const x = take(all.x, order.slice(0, n), 0) as Tensor
    const y = take(all.y, order.slice(0, n), 0) as Tensor
    const fits = CANDIDATES.map((d) => polynomialEvidence(x, y, d, alpha, beta))
    // Each model's PSIS-LOO estimate: its pointwise leave-one-out log predictive densities and their sum.
    const loos = fits.map((f, k) => psisLoo(logLikDraws(f.ev, f.X, y, 1000, `bma/draws/${seed}/${n}/${k}`)))
    const pointwise = loos.map((l) => l.pointwise)
    const evidence = fits.map((f) => f.ev.logEvidence)
    const w: Record<Rule, number[]> = {
      bma: toFlat(softmax(evidence)),
      pseudo: pseudoBmaWeights(loos.map((l) => l.elpd)),
      pseudoPlus: pseudoBmaPlusWeights(pointwise, {
        key: keyFromPath(0, `bma/bootstrap/${seed}/${n}`),
        replicates: BOOTSTRAP,
      }).weights,
    }
    return {
      w,
      stacking: stackingWeights(pointwise),
      heldOut: fits.map((f) => item(mean(predictiveLogDensity(f.ev, f.map(fresh.x), fresh.y)))),
    }
  })
  return { input, rows }
}
