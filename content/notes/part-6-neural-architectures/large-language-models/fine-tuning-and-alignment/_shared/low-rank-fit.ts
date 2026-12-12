/**
 * A low-rank (LoRA-style) fit of a target change ΔW for the LoRA rank figure: the target ΔW = U diag(σ) Vᵀ with random
 * orthogonal U and V and a chosen spectrum, and the training of s·B·A on ½‖sBA − ΔW‖² by gradient descent or Adam from
 * LoRA's start (B = 0, A uniform) or PiSSA's (the target's best rank-r approximation), with the loss at every step,
 * the Eckart–Young floor and the singular values of the update at checkpoints. Composed from omai-engine calls
 * (`haarOrthogonal`, `qr`, `svd`, `eigvalsh`, `valueAndGrad`, `adam`, `sgd`).
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { eigvalsh, haarOrthogonal, qr, svd } from 'omai-engine/numerics/linalg'
import { adam, applyUpdates, sgd } from 'omai-engine/optim'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import {
  add,
  item,
  matmul,
  mul,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  tensor,
  toFlat,
  transpose,
  zeros,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'

/** The target's size and spectrum: σᵢ = i^−d, or rank 4 plus Gaussian noise of scale 0.05/√n. */
export interface LowRankTargetOptions {
  readonly size: number
  readonly decay: number | 'low-rank-plus-noise'
  readonly seed: number
}

/** A Haar-random orthogonal matrix from omai-engine's `haarOrthogonal`. */
const randomOrthogonal = (seed: number, part: string, n: number): Value =>
  haarOrthogonal(keyFromPath(seed, 'low-rank-target', part), n)

/** The target ΔW = U diag(σ) Vᵀ (+ noise for the rank-4 spectrum). */
export function lowRankTarget(options: LowRankTargetOptions): Value {
  const { size: n, decay, seed } = options
  const U = randomOrthogonal(seed, 'U', n)
  const V = randomOrthogonal(seed, 'V', n)
  const sigma = Array.from({ length: n }, (_, i) =>
    decay === 'low-rank-plus-noise' ? (i < 4 ? 1 : 0) : (i + 1) ** -decay,
  )
  const clean = matmul(mul(U, tensor(sigma)), transpose(V))
  if (decay !== 'low-rank-plus-noise') return clean
  const noise = mul(normal(keyFromPath(seed, 'low-rank-target', 'noise'), [n, n]), 0.05 / Math.sqrt(n))
  return add(clean, noise)
}

/** Options of one fit. */
export interface LowRankFitOptions {
  readonly rank: number
  readonly scale: 'inverse' | 'inverse-sqrt'
  readonly alpha: number
  readonly optimiser: 'sgd' | 'adam'
  readonly learningRate: number
  readonly steps: number
  readonly init: 'lora' | 'pissa'
  readonly seed: number
  /** Record the update's spectrum every this many steps (and at the last). */
  readonly every: number
}

/** One fit: the loss at every step, the update's singular values at checkpoints, the floor and the scale. */
export interface LowRankFitResult {
  readonly losses: number[]
  readonly checkpoints: { readonly step: number; readonly spectrum: number[] }[]
  /** The Eckart–Young floor ½ Σ_{i > r} σᵢ². */
  readonly floor: number
  /** s = α/r or α/√r. */
  readonly scale: number
  readonly targetSpectrum: number[]
}

/**
 * The singular values of s·B·A, largest first, from the r × r core C = R_B R_Aᵀ of the QR factors of B and Aᵀ: the
 * square roots of the eigenvalues of CᵀC (half the cost of an SVD of C, exact to rounding at the scale of the plot).
 */
function productSpectrum(B: Value, A: Value, s: number): number[] {
  const core = matmul(qr(B).r, transpose(qr(transpose(A)).r))
  const squares = [...toFlat(eigvalsh(matmul(transpose(core), core)) as Tensor)]
  return squares.reverse().map((v) => Math.abs(s) * Math.sqrt(Math.max(v, 0)))
}

/**
 * Fit s·B·A to the target from LoRA's or PiSSA's start.
 *
 * @param target - ΔW (m × n).
 * @param options - The rank, the scale convention and α, the optimiser and its step size, the steps, the start, the
 *   seed and the checkpoint interval.
 * @param progress - Called with the share of the steps done.
 * @returns The fit.
 */
export function lowRankFit(
  target: Value,
  options: LowRankFitOptions,
  progress: (fraction: number) => void = () => {},
): LowRankFitResult {
  const { rank: r, alpha, steps, every } = options
  const [m, n] = (target as Tensor).shape as [number, number]
  const s = options.scale === 'inverse' ? alpha / r : alpha / Math.sqrt(r)
  const { u, s: sv, vh } = svd(target)
  const sigma = [...toFlat(sv as Tensor)]
  const floor = sigma.slice(r).reduce((a, v) => a + v * v, 0) / 2

  let params: { A: Value; B: Value }
  if (options.init === 'pissa') {
    // B = U_r diag(√(σ/|s|)) sign(s), A = diag(√(σ/|s|)) V_rᵀ, so s·B·A is the best rank-r approximation.
    const root = sqrt(mul(sliceAxis(sv, 0, 0, r), 1 / Math.abs(s)))
    params = {
      B: mul(mul(sliceAxis(u, 1, 0, r), root), Math.sign(s)),
      A: mul(sliceAxis(vh, 0, 0, r), transpose(tensor([toFlat(root as Tensor) as number[]]))),
    }
  } else {
    const bound = 1 / Math.sqrt(n)
    params = {
      A: uniform(keyFromPath(options.seed, 'low-rank-fit', 'A', r), [r, n], { low: -bound, high: bound }),
      B: zeros([m, r]),
    }
  }

  const objective = valueAndGrad((p: { A: Value; B: Value }): Value =>
    mul(sum(square(sub(mul(matmul(p.B, p.A), s), target))), 0.5),
  )
  const opt =
    options.optimiser === 'adam'
      ? adam({ learningRate: options.learningRate })
      : sgd({ learningRate: options.learningRate })
  let state = opt.init(params)
  const losses: number[] = []
  const checkpoints: { step: number; spectrum: number[] }[] = []
  for (let t = 0; t <= steps; t++) {
    const { value, grad } = objective(params)
    losses.push(item(value))
    if (t % every === 0 || t === steps) checkpoints.push({ step: t, spectrum: productSpectrum(params.B, params.A, s) })
    if (t === steps) break
    if (t % 50 === 0) progress(t / steps)
    const out = opt.update(grad, state, params)
    params = applyUpdates(params, out.updates) as { A: Value; B: Value }
    state = out.state
  }
  return { losses, checkpoints, floor, scale: s, targetSpectrum: sigma }
}

/**
 * The fits of one target at several ranks, as the figure runs them: the chosen rank and the ranks a factor of 4 either
 * side. Each fit's work grows with its rank, so the progress weighs the fits by rank.
 */
export function lowRankStudy(
  input: {
    readonly target: LowRankTargetOptions
    readonly options: Omit<LowRankFitOptions, 'rank'>
    readonly roles: readonly { readonly rank: number; readonly slot: number }[]
  },
  progress: (fraction: number) => void = () => {},
): LowRankRun[] {
  const target = lowRankTarget(input.target)
  const total = input.roles.reduce((a, role) => a + role.rank, 0)
  let done = 0
  return input.roles.map(({ rank, slot }) => {
    const fit = lowRankFit(target, { ...input.options, rank }, (f) => progress((done + f * rank) / total))
    done += rank
    return { rank, slot, fit }
  })
}

/** One rank's fit in the figure, with the colour slot it is drawn in. */
export interface LowRankRun {
  readonly rank: number
  readonly slot: number
  readonly fit: LowRankFitResult
}
