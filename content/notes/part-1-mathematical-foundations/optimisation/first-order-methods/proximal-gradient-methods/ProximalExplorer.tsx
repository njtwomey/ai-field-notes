import { useCallback, useMemo } from 'react'
import { proximalGradientAlgorithm, proxL1, type ProximalGradientState } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { abs, add, matmul, mul, square, sub, sum, tensor, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, histogram, lines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const FEATURES = Array.from({ length: 20 }, (_, j) => j)
/** Bars 0.8 wide centred on the coefficient indices. */
const EDGES = FEATURES.flatMap((j) => [j - 0.4, j + 0.4])

export function ProximalExplorer() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ logLambda: -0.5 })
  const logLambda = state.logLambda
  const lambda = 10 ** logLambda

  const problem = useMemo(() => {
    // Least squares ½‖Ax − b‖² with A 40×20 Gaussian and a sparse truth.
    const draws = (part: string) => new Generator(keyFromPath(0, 'optim/lasso-explorer', part))
    const A = draws('A').normal([40, 20])
    const truth = Array.from({ length: 20 }, (_, j) => (j % 5 === 0 ? 3 - j / 5 : 0))
    const b = add(matmul(A, tensor(truth)), draws('noise').normal([40], 0, 0.1))
    // The smooth part, differentiated by the engine.
    const f = (x: Value) => mul(0.5, sum(square(sub(matmul(A, x), b))))
    return { f, x0: new Array<number>(20).fill(0), truth }
  }, [])

  const runs = useMemo(() => {
    // The prox of t·λ‖x‖₁, and λ‖x‖₁ itself so the recorded objective is F = f + g. Backtracking starts at η = 0.1.
    const prox = (x: Value, t: number) => proxL1(x, lambda * t)
    const g = (x: Value) => mul(lambda, sum(abs(x)))
    const run = (accelerate: boolean): ProximalGradientState[] =>
      Array.from(
        iterate(proximalGradientAlgorithm(problem.f, prox, problem.x0, { g, initialStep: 0.1, tol: 0, accelerate }), {
          maxSteps: 300,
        }),
        (item) => item.state,
      )
    const a = run(false)
    const b = run(true)
    const best = Math.min(...a.map((s) => s.value), ...b.map((s) => s.value))
    return { a, b, best }
  }, [problem, lambda])

  const gaps = useMemo(
    () =>
      (
        [
          ['ISTA (O(1/k))', runs.a],
          ['FISTA (O(1/k²))', runs.b],
        ] as const
      ).map(([name, tr]) => ({
        name,
        x: tr.map((_, k) => k),
        y: tr.map((s) => Math.max(s.value - runs.best, 1e-14)),
      })),
    [runs],
  )

  const finalA = runs.a.at(-1)
  const finalB = runs.b.at(-1)
  const coefsA = useMemo(() => (finalA ? Array.from(finalA.x) : []), [finalA])
  const coefsB = useMemo(() => (finalB ? Array.from(finalB.x) : []), [finalB])
  const nonZeroA = coefsA.filter((v) => Math.abs(v) > 1e-6).length
  const nonZeroB = coefsB.filter((v) => Math.abs(v) > 1e-6).length

  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { ...gaps[0], colour: tokens.tab0 },
            { ...gaps[1], colour: tokens.tab1 },
          ]),
        ],
        {
          figure: fig,
          title: 'Convergence rate comparison (log gap)',
          x: { label: 'iteration $k$' },
          y: { label: '$F(x_k) - F^*$', scale: 'log', limits: [1e-14, 1e2] },
        },
      ),
    [gaps, tokens],
  )

  const buildCoefficients = useCallback(
    (fig: Figure) => {
      const [lo, hi] = padRange(extentOf([0, ...coefsB, ...problem.truth]) ?? [0, 1], 0.08)
      return cartesian(
        [
          histogram(FEATURES, {
            bins: EDGES,
            weights: coefsB,
            name: 'FISTA estimate',
            colour: tokens.tab1,
            opacity: 1,
          }),
          lines([{ name: 'Ground truth', x: FEATURES, y: problem.truth, colour: tokens.tab2, markers: true }]),
        ],
        {
          figure: fig,
          title: 'Estimated coefficients vs Ground Truth',
          x: { label: 'coefficient index $j$', limits: [-0.5, 19.5] },
          y: { label: 'coefficient value', limits: [lo, hi] },
        },
      )
    },
    [coefsB, problem, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ISTA versus FISTA on Lasso ($L_1$ proximal gradient)"
      purpose="Compare standard ISTA against accelerated FISTA for non-smooth L1-penalized optimization and observe sparsity patterns induced by the soft-thresholding proximal operator."
      caption="Left: objective gap $F(x_k) - F^*$ on a log scale over 300 iterations. ISTA converges at $O(1/k)$; accelerated FISTA (with Nesterov extrapolation) attains $O(1/k^2)$. Right: recovered coefficients $x_j$ against true values; increasing $\lambda$ increases sparsity via soft-thresholding."
      controls={
        <NumberField
          label="Regularisation $\log_{10} \lambda$"
          value={logLambda}
          onChange={(v) => set({ logLambda: v })}
          min={-2}
          max={1.5}
          step={0.1}
        />
      }
      readouts={[
        { label: '$\\lambda$', value: formatNumber(lambda) },
        { label: 'non-zero (ISTA)', value: `${nonZeroA} / 20` },
        { label: 'non-zero (FISTA)', value: `${nonZeroB} / 20` },
        { label: 'true non-zero', value: '4 / 20' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildGap} />
        <ResponsiveChart aspect={1.2} build={buildCoefficients} />
      </div>
    </FigureFrame>
  )
}
