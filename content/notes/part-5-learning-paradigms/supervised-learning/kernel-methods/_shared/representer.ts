/**
 * The representer-theorem study, composed from engine calls: kernel ridge regression (`kernelRidge`) through a few
 * points, its expansion f = Σ αᵢ k(xᵢ, ·) as weighted kernel bumps (`crossGram`), and a function h that vanishes at
 * every training input, built from the representer of a further point z by projecting out the span of the training
 * representers: h = k(z, ·) − Σ βᵢ k(xᵢ, ·) with β = K⁻¹ k(X, z) (`gram`, `solve`). Adding εh leaves the loss
 * unchanged and adds ε²‖h‖² to the squared norm.
 */
import { kernelRidge } from 'omai-engine/kernel-methods'
import { crossGram, gram } from 'omai-engine/kernels'
import { solve } from 'omai-engine/numerics/linalg'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'
import { kernelByName, type KernelName, rows } from './kernels'

export const X_RANGE: [number, number] = [0, 1]
export const GRID = toFlat(linspace(X_RANGE[0], X_RANGE[1], 201))
const GRID_ROWS = rows(GRID)

/** The settings of one study. */
export interface RepresenterSetting {
  readonly points: readonly (readonly [number, number])[]
  readonly kernel: KernelName
  readonly lengthScale: number
  /** The ridge λ in ‖y − Kα‖² + λ αᵀKα. */
  readonly lambda: number
  /** Where the orthogonal component's representer sits. */
  readonly z: number
  /** How much of the orthogonal component is added. */
  readonly eps: number
}

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, v, i) => s + v * b[i], 0)

export function representerStudy(s: RepresenterSetting) {
  const k = kernelByName(s.kernel, s.lengthScale)
  const x = s.points.map((p) => p[0])
  const y = s.points.map((p) => p[1])
  const X = rows(x)
  const fitted = kernelRidge.with({ kernel: k, alpha: s.lambda }).fit({ x: X, y })
  const alpha = toFlat(fitted.dualCoef)
  const f = toFlat(fitted.predict(GRID_ROWS))
  const kGrid = toArray(crossGram(k, GRID_ROWS, X)) as number[][]
  const bumps = alpha.map((a, i) => kGrid.map((row) => a * row[i]))

  const K = toArray(gram(k, X)) as number[][]
  const fitValues = K.map((row) => dot(row, alpha))
  const loss = y.reduce((acc, v, i) => acc + (v - fitValues[i]) ** 2, 0)
  const norm2 = dot(alpha, fitValues)

  // The orthogonal component: a tiny ridge keeps K invertible when two inputs coincide.
  const Kj = toArray(gram(k, X, { jitter: 1e-9 })) as number[][]
  const kz = toFlat(crossGram(k, X, [[s.z]]))
  const beta = toFlat(solve(Kj, kz))
  const kzGrid = toFlat(crossGram(k, GRID_ROWS, [[s.z]]))
  const h = kzGrid.map((v, g) => v - dot(beta, kGrid[g]))
  const kzz = toFlat(gram(k, [[s.z]]))[0]
  const h2 = Math.max(kzz - dot(beta, kz), 0)
  const hAtData = kz.map((v, j) => v - dot(beta, Kj[j]))
  const perturbedLoss = y.reduce((acc, v, i) => acc + (v - fitValues[i] - s.eps * hAtData[i]) ** 2, 0)
  const perturbedNorm2 = norm2 + s.eps * s.eps * h2

  return {
    x,
    y,
    alpha,
    f,
    bumps,
    h,
    perturbed: f.map((v, g) => v + s.eps * h[g]),
    loss,
    norm2,
    h2,
    objective: loss + s.lambda * norm2,
    perturbedLoss,
    perturbedNorm2,
    perturbedObjective: perturbedLoss + s.lambda * perturbedNorm2,
  }
}
