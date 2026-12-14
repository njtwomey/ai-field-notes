import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { solve } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { crossGram, gram, linearKernel, polynomialKernel, rbfKernel } from 'omai-engine/kernels'
import { item, linspace, matmul, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type KernelName = 'rbf' | 'polynomial' | 'linear'
const KERNELS = [
  { value: 'rbf' as const, label: 'Gaussian (RBF)' },
  { value: 'polynomial' as const, label: 'polynomial, degree 3' },
  { value: 'linear' as const, label: 'linear' },
]

const N = 30
const GRID = toFlat(linspace(-3.2, 3.2, 161))

/** Noisy samples of a smooth curve, sorted by x so that the Gram matrix shows locality along its diagonal. */
function makeData(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const x = Array.from({ length: N }, () => -3 + 6 * item(g.uniform([]))).sort((a, b) => a - b)
  const y = x.map((v) => Math.sin(1.5 * v) + 0.3 * v + 0.25 * item(g.normal([])))
  return { x, y }
}

/** The kernel from omai-engine: Gaussian with length scale = width, (x·y + 1)³, or x·y. */
function kernelOf(name: KernelName, width: number) {
  if (name === 'rbf') return rbfKernel({ lengthScale: width })
  if (name === 'polynomial') return polynomialKernel({ degree: 3, gamma: 1, coef0: 1 })
  return linearKernel()
}

/** Points on the line as the n × 1 rows a kernel takes. */
const rows = (x: number[]) => x.map((v) => [v])

const diverging = (mode: 'light' | 'dark'): string[] => [
  ...palette.diverging.negative,
  palette.diverging.midpoint[mode],
  ...palette.diverging.positive,
]

/** Kernel ridge regression: a linear model in the kernel's feature space, fitted through the N × N Gram matrix. */
export function KernelRegression() {
  const tk = useTokens()
  const { values: state, set } = useParams({ name: 'rbf' as KernelName, width: 0.6, logLambda: -2, seed: 3 })
  const data = useMemo(() => makeData(state.seed), [state.seed])

  const r = useMemo(() => {
    const { x, y } = data
    const lambda = 10 ** state.logLambda
    const kernel = kernelOf(state.name, state.width)
    const K = toArray(gram(kernel, rows(x))) as number[][]
    // (K + λI)α = y, solved by the engine.
    const alpha = toFlat(solve(gram(kernel, rows(x), { jitter: lambda }), y))
    const fit = toFlat(matmul(crossGram(kernel, rows(GRID), rows(x)), alpha))
    const fitted = toFlat(matmul(K, alpha))
    const rmse = Math.sqrt(fitted.reduce((s, f, i) => s + (f - y[i]) ** 2, 0) / N)
    const peak = Math.max(...K.flat().map(Math.abs))
    return { K, fit, rmse, peak, alphaMax: Math.max(...alpha.map(Math.abs)) }
  }, [data, state.name, state.width, state.logLambda])

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training data', x: data.x, y: data.y, colour: tk.tab0 }]),
          lines([{ name: 'f(x) = Σ αᵢ k(x, xᵢ)', x: GRID, y: r.fit, colour: tk.tab1 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [-3.2, 3.2] }, y: { label: 'y', limits: [-3, 3] } },
      ),
    [data, r, tk],
  )
  const rbf = state.name === 'rbf'
  const buildGram = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(r.K, {
            x: [1, N],
            y: [1, N],
            smooth: 'cells',
            ...(rbf
              ? { ramp: palette.sequential, range: [0, 1] as [number, number] }
              : { ramp: diverging(tk.mode), centre: 0, range: [-r.peak, r.peak] as [number, number] }),
            label: 'k(xᵢ, xⱼ)',
            cellText: (v, row, col) => `k(x${row + 1}, x${col + 1}) = ${formatNumber(v)}`,
          }),
        ],
        { figure: fig, x: { label: 'point j (sorted by x)' }, y: { label: 'point i' } },
      ),
    [r, rbf, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A linear model in feature space, fitted through the Gram matrix"
      controls={
        <>
          <Select width="auto" label="kernel" value={state.name} options={KERNELS} onChange={(name) => set({ name })} />
          <NumberField
            label="RBF width ℓ"
            value={state.width}
            onChange={(width) => set({ width })}
            min={0.1}
            max={3}
            step={0.05}
          />
          <NumberField
            label="log₁₀ λ (ridge penalty)"
            value={state.logLambda}
            onChange={(logLambda) => set({ logLambda })}
            min={-5}
            max={1}
            step={0.1}
          />
          <NumberField
            label="data seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={20}
            integer
          />
        </>
      }
      caption="Kernel ridge regression solves $(K + \lambda I)\alpha = y$ for the $N \times N$ Gram matrix $K$ and predicts $f(x) = \sum_i \alpha_i k(x, x_i)$. The model is linear in the kernel's features but not in $x$. The right panel shows $K$ with the points sorted by $x$: the Gaussian kernel makes each point similar only to its neighbours, and the width sets how far that reaches. A narrow width with small $\lambda$ chases the noise; a wide one smooths it away. The polynomial kernel can only produce cubics, and the linear kernel only straight lines."
      readouts={[
        { label: 'training RMSE', value: formatNumber(r.rmse) },
        { label: 'largest |αᵢ|', value: formatNumber(r.alphaMax) },
        { label: 'features used', value: rbf ? 'infinitely many' : state.name === 'polynomial' ? '4' : '1' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1} build={buildFit} />
        <ResponsiveChart aspect={1} build={buildGram} />
      </div>
    </FigureFrame>
  )
}
