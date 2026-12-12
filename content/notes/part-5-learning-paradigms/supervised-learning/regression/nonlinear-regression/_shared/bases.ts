/**
 * Design matrices of four bases on [0, 1] for the basis-expansion figure, composed on omai: Legendre polynomials
 * (`orthovander`), Gaussian radial basis functions (`crossGram` of an `rbfKernel`), Haar wavelets (the inverse
 * discrete wavelet transform `waverec` of unit coefficient vectors) and a Fourier series, written out because the
 * engine has no Fourier basis constructor (OMAI_ENGINE_GAPS.md, nonlinear-regression-1). Fits are least squares by
 * omai's `lstsq`.
 */
import { crossGram, rbfKernel } from 'omai-engine/kernels'
import { lstsq } from 'omai-engine/numerics/linalg'
import { orthovander } from 'omai-engine/numerics/polynomial'
import { waverec } from 'omai-engine/signal'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'

export type Matrix = number[][]
export type BasisKind = 'polynomial' | 'fourier' | 'rbf' | 'haar'

/** The number of columns a basis of nominal size M uses: Haar wavelets come in powers of two. */
export const basisSize = (kind: BasisKind, M: number): number => (kind === 'haar' ? 2 ** Math.floor(Math.log2(M)) : M)

/**
 * The Haar basis with L = 2^J functions on [0, 1], as its values on the L cells [k/L, (k+1)/L): column m is the
 * inverse transform of the m-th unit coefficient vector, laid out as [approximation, coarsest detail, …, finest detail].
 */
function haarCells(L: number): Matrix {
  const J = Math.round(Math.log2(L))
  const columns = Array.from({ length: L }, (_, m) => {
    const e = Array.from({ length: L }, (_, i) => (i === m ? 1 : 0))
    const parts = [e.slice(0, 1)]
    for (let level = 0, start = 1; level < J; start += 2 ** level, level++)
      parts.push(e.slice(start, start + 2 ** level))
    return Array.from(toFlat(waverec(parts, 'haar')))
  })
  return Array.from({ length: L }, (_, k) => columns.map((c) => c[k]))
}

/** The n × M design matrix of a basis at the inputs xs in [0, 1]. */
export function design(kind: BasisKind, xs: number[], M: number): Matrix {
  if (xs.length === 0) return []
  switch (kind) {
    case 'polynomial':
      // Legendre polynomials of degree 0 … M − 1 on [0, 1]: the span of 1, x, …, x^(M−1), well conditioned.
      return toArray(
        orthovander(
          'legendre',
          xs.map((x) => 2 * x - 1),
          M - 1,
        ),
      ) as Matrix
    case 'fourier':
      // 1, sin 2πx, cos 2πx, sin 4πx, cos 4πx, … : period 1.
      return xs.map((x) =>
        Array.from({ length: M }, (_, m) => {
          if (m === 0) return 1
          const k = Math.ceil(m / 2)
          return m % 2 === 1 ? Math.sin(2 * Math.PI * k * x) : Math.cos(2 * Math.PI * k * x)
        }),
      )
    case 'rbf': {
      // Gaussian bumps centred on an even grid, each as wide as the spacing between centres.
      const centres = Array.from(toFlat(linspace(0, 1, M))).map((c) => [c])
      const kernel = rbfKernel({ lengthScale: 1 / Math.max(1, M - 1) })
      return toArray(
        crossGram(
          kernel,
          xs.map((x) => [x]),
          centres,
        ),
      ) as Matrix
    }
    case 'haar': {
      const L = basisSize('haar', M)
      const cells = haarCells(L)
      return xs.map((x) => cells[Math.min(L - 1, Math.max(0, Math.floor(x * L)))])
    }
  }
}

/** Least-squares fit of a basis to (x, y), and the fitted curve on a grid. */
export function fitBasis(kind: BasisKind, x: number[], y: number[], M: number, grid: number[]) {
  const coef = Array.from(toFlat(lstsq(design(kind, x, M), y)))
  const curve = design(kind, grid, M).map((row) => row.reduce((s, h, j) => s + h * coef[j], 0))
  return { coef, curve }
}
