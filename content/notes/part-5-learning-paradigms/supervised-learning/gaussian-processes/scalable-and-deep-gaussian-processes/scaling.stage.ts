/**
 * The cost and accuracy study of the scalable-GP note, in the site's stage worker. For each training-set size n it
 * solves the GP regression system (K + σ²I)α = y three ways on the same data and squared exponential kernel: exactly by
 * omai-engine's Cholesky factorisation; by conjugate gradients (omai `cg`) with the log-determinant from stochastic
 * Lanczos quadrature (omai `stochasticLogdet`), which together stand in for the missing engine method
 * `gpConjugateGradient` (OMAI_ENGINE_GAPS.md, gaussian-processes-1); and by Bayesian linear regression on D random
 * Fourier features (omai `randomFourierFeatures`). It reports floating-point operation counts, wall-clock times and
 * the error of each approximation against the exact answer.
 */

import { randomFourierFeatures, rbfKernel } from 'omai-engine/kernels'
import { choSolve, cholesky, stochasticLogdet } from 'omai-engine/numerics/linalg'
import { cg } from 'omai-engine/numerics/sparse'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, diagonal, eye, linspace, matmul, mul, toFlat, transpose } from 'omai-engine/tensor'

/** The inputs of {@link scalingStudy}. */
export interface ScalingInput {
  readonly sizes: readonly number[]
  /** Noise variance σ². */
  readonly noise: number
  /** Relative residual tolerance of conjugate gradients. */
  readonly rtol: number
  /** Number of random Fourier features D. */
  readonly features: number
  /** Probe vectors of the stochastic log-determinant. */
  readonly probes: number
}

/** One size's results. */
export interface ScalingRow {
  readonly n: number
  readonly iterations: number
  /** Counted floating-point operations of each method. */
  readonly flops: { readonly cholesky: number; readonly cg: number; readonly rff: number }
  /** Measured wall-clock milliseconds (0 where the clock does not advance). */
  readonly ms: { readonly cholesky: number; readonly cg: number; readonly rff: number }
  /** Relative errors against the exact Cholesky answers. */
  readonly error: { readonly cgMean: number; readonly rffMean: number; readonly logdet: number }
}

const LENGTH_SCALE = 0.5
const TEST = toFlat(linspace(0, 10, 200)).map((v) => [v])
const relative = (a: readonly number[], b: readonly number[]) => {
  let num = 0
  let den = 0
  a.forEach((v, i) => {
    num += (v - b[i]) ** 2
    den += b[i] ** 2
  })
  return Math.sqrt(num / Math.max(den, 1e-300))
}

/**
 * The study over the sizes. Inputs are uniform on [0, 10], targets sin(2x) plus Gaussian noise of variance σ², the
 * kernel is a squared exponential with length-scale 0.5 and unit variance.
 *
 * @param input - Sizes, noise, CG tolerance, feature count and probe count.
 * @param progress - Progress callback.
 * @returns One row per size.
 */
export function scalingStudy(input: ScalingInput, progress: (fraction: number) => void): ScalingRow[] {
  const kernel = rbfKernel({ lengthScale: LENGTH_SCALE })
  return input.sizes.map((n, s) => {
    const g = new Generator(keyFromPath(0, 4400, n))
    const x = toFlat(g.uniform([n], 0, 10))
    const e = toFlat(g.normal([n]))
    const y = x.map((v, i) => Math.sin(2 * v) + Math.sqrt(input.noise) * e[i])
    const X = x.map((v) => [v])
    const A = add(kernel.k(X), mul(eye(n), input.noise))
    const Ks = kernel.k(TEST, X)

    let t0 = performance.now()
    const L = cholesky(A)
    const alpha = choSolve(L, y)
    const exactMean = toFlat(matmul(Ks, alpha))
    const exactLogdet = 2 * toFlat(diagonal(L)).reduce((acc, v) => acc + Math.log(v), 0)
    const msCholesky = performance.now() - t0

    t0 = performance.now()
    const solved = cg(A, y, { rtol: input.rtol, maxIterations: 10 * n })
    const cgMean = toFlat(matmul(Ks, solved.x))
    const msCg = performance.now() - t0
    const logdet = stochasticLogdet(A, {
      samples: input.probes,
      key: keyFromPath(0, 4401, n),
      lanczosSteps: 30,
    }).estimate

    t0 = performance.now()
    const D = input.features
    const map = randomFourierFeatures({ inputDim: 1, nComponents: D, kernel, key: keyFromPath(0, 4402, n) })
    const Z = map.transform(X)
    // Bayesian linear regression on the features: w = (ZᵀZ + σ²I)⁻¹ Zᵀ y, the posterior mean of unit-variance weights.
    const Zt = transpose(Z)
    const w = choSolve(cholesky(add(matmul(Zt, Z), mul(eye(D), input.noise))), matmul(Zt, y))
    const rffMean = toFlat(matmul(map.transform(TEST), w))
    const msRff = performance.now() - t0

    progress((s + 1) / input.sizes.length)
    return {
      n,
      iterations: solved.iterations,
      flops: {
        cholesky: n ** 3 / 3 + 2 * n ** 2,
        cg: solved.iterations * (2 * n ** 2 + 10 * n),
        rff: n * D * D + D ** 3 / 3,
      },
      ms: { cholesky: msCholesky, cg: msCg, rff: msRff },
      error: {
        cgMean: relative(cgMean, exactMean),
        rffMean: relative(rffMean, exactMean),
        logdet: Math.abs(logdet - exactLogdet) / Math.abs(exactLogdet),
      },
    }
  })
}
