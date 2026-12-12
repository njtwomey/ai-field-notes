/**
 * The quantities of Arora et al.'s latent-class analysis of contrastive learning (2019), computed by Monte Carlo for the
 * figure of the theory-of-contrastive-learning note. Each of K equally likely latent classes is a Gaussian in K
 * dimensions with mean the unit vector e_c and spread sigma in every coordinate, so every pair of classes is equally
 * far apart and the class collision probability is tau = 1/K. The encoder is f(x) = s x. For one negative, with the logistic loss in bits,
 * l(v) = log2(1 + e^-v), so l(0) = 1, the run returns over a grid of scales s:
 *
 * - the contrastive loss when the negative's class differs from the anchor's, L_un^≠, and when it is the same, L_un^=;
 * - the contrastive loss L_un = tau L_un^= + (1 - tau) L_un^≠;
 * - the bound (L_un - tau) / (1 - tau) of Arora et al.'s Lemma 4.3;
 * - the loss and the error of the mean classifier on binary tasks between two classes, L_sup^mu.
 *
 * Draws come from `Generator` (omai-engine/random); the loss is the engine's `softplus`.
 */
import { softplus } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mul, toArray, toFlat } from 'omai-engine/tensor'

/** Monte Carlo draws per quantity. */
const DRAWS = 3000

export interface LatentClassStudy {
  readonly scales: number[]
  /** The class-collision probability 1/K. */
  readonly tau: number
  readonly same: number[]
  readonly different: number[]
  readonly contrastive: number[]
  readonly bound: number[]
  readonly meanClassifierLoss: number[]
  readonly meanClassifierError: number
}

/** Mean logistic loss in bits of the margins s^2 d. */
function meanLoss(d: number[], s: number): number {
  const v = toFlat(softplus(mul(d, -s * s)))
  return v.reduce((a, b) => a + b, 0) / v.length / Math.LN2
}

/**
 * Mean loss of the antithetic pairs a + b and a - b. By convexity each pair's average is at least l(a), so the Jensen
 * steps of the bound hold draw by draw and not only in expectation.
 */
function antitheticLoss(a: number[], b: number[], s: number): number {
  return (
    (meanLoss(
      a.map((v, i) => v + b[i]),
      s,
    ) +
      meanLoss(
        a.map((v, i) => v - b[i]),
        s,
      )) /
    2
  )
}

/**
 * The latent-class quantities over a grid of encoder scales.
 *
 * @param classes - K, the number of equally likely latent classes (at least 2).
 * @param spread - sigma, the standard deviation of each class around its mean.
 * @param scales - The encoder scales s.
 * @param seed - The seed of the draws.
 */
export function latentClassStudy(classes: number, spread: number, scales: number[], seed: number): LatentClassStudy {
  const g = new Generator(keyFromPath(seed, 31, classes))
  const dot = (a: number[], b: number[]) => a.reduce((t, v, j) => t + v * b[j], 0)
  const noise = toArray(g.normal([DRAWS, 4, classes])) as number[][][]
  const anchors = toFlat(g.integers(0, classes, [DRAWS]))
  // A class different from the anchor's for each draw: shift by 1 to K - 1.
  const shifts = toFlat(g.integers(1, classes, [DRAWS]))
  // With x = e_c + sigma e0, x+ = e_c + sigma e1 and x- = e_c' + sigma e2, the margin x.(x+ - x-) is the mean
  // classifier's margin a = x.(e_c - e_c') plus the noise term b = sigma x.(e1 - e2).
  const supervised: number[] = []
  const differentNoise: number[] = []
  const sameNoise: number[] = []
  for (let i = 0; i < DRAWS; i++) {
    const c = anchors[i]
    const other = (c + shifts[i]) % classes
    const x = noise[i][0].map((e, j) => (j === c ? 1 : 0) + spread * e)
    supervised.push(x[c] - x[other])
    differentNoise.push(spread * (dot(x, noise[i][1]) - dot(x, noise[i][2])))
    sameNoise.push(spread * (dot(x, noise[i][1]) - dot(x, noise[i][3])))
  }
  const zero = supervised.map(() => 0)
  const tau = 1 / classes
  const lSame = scales.map((s) => antitheticLoss(zero, sameNoise, s))
  const lDifferent = scales.map((s) => antitheticLoss(supervised, differentNoise, s))
  const contrastive = scales.map((_, k) => tau * lSame[k] + (1 - tau) * lDifferent[k])
  return {
    scales,
    tau,
    same: lSame,
    different: lDifferent,
    contrastive,
    bound: contrastive.map((l) => (l - tau) / (1 - tau)),
    meanClassifierLoss: scales.map((s) => meanLoss(supervised, s)),
    meanClassifierError: supervised.filter((d) => d < 0).length / DRAWS,
  }
}
