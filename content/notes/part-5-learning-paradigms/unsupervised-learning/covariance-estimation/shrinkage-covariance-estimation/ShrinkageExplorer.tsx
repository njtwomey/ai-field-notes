import { useCallback, useMemo } from 'react'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { covarianceEstimator, quadraticInverseShrinkage } from 'omai-engine/covariance'
import { linspace, toFlat } from 'omai-engine/tensor'
import { ar1Covariance, eigenvalues, gaussianRows, scaledFrobenius, type Matrix } from '../_shared/covariance'

const P = 40
const TRUTHS = [
  { value: 'ar1', label: 'AR(1), $\\rho = 0.5$' },
  { value: 'clusters', label: 'two clusters of eigenvalues' },
] as const
type Truth = (typeof TRUTHS)[number]['value']
/** Σ_ij = 0.5^|i−j|, eigenvalues between about 0.33 and 2.97; or eight eigenvalues of 10 and thirty-two of 1. */
const SIGMAS: Record<Truth, Matrix> = {
  ar1: ar1Covariance(P, 0.5),
  clusters: Array.from({ length: P }, (_, i) =>
    Array.from({ length: P }, (_, j) => (i === j ? (i < P / 5 ? 10 : 1) : 0)),
  ),
}
const INDEX = Array.from({ length: P }, (_, i) => i + 1)
const DELTAS = toFlat(linspace(0, 1, 51))

/**
 * Sample covariance (mean known to be zero, divisor n), its mean eigenvalue m, the Ledoit–Wolf and OAS intensities
 * toward mI, and the analytical nonlinear (quadratic-inverse) shrinkage, all from omai's covariance estimators.
 */
function fit(x: Matrix) {
  const s = covarianceEstimator({ method: 'empirical', assumeCentered: true }).fit({ x }).params.covariance
  const m = s.reduce((t, row, i) => t + row[i], 0) / P
  const lw = covarianceEstimator({ method: 'ledoit-wolf', assumeCentered: true }).fit({ x }).params.shrinkage
  const oas = covarianceEstimator({ method: 'oas', assumeCentered: true }).fit({ x }).params.shrinkage
  const nonlinear = quadraticInverseShrinkage(x, { assumeCentered: true })
  return { s, m, lw, oas, nonlinear }
}

const shrink = (s: Matrix, m: number, delta: number): Matrix =>
  s.map((row, i) => row.map((v, j) => (1 - delta) * v + (i === j ? delta * m : 0)))

export function ShrinkageExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ truth: 'ar1' as Truth, n: 50, delta: 0.3 })
  const { truth, n, delta } = values
  const sigma = SIGMAS[truth]
  const trueEig = useMemo(() => eigenvalues(sigma), [sigma])
  const sample = useMemo(() => fit(gaussianRows(9, n, sigma)), [n, sigma])
  const sampleEig = useMemo(() => eigenvalues(sample.s), [sample])
  const nonlinearEig = useMemo(() => [...sample.nonlinear.shrunkEigenvalues].sort((a, b) => b - a), [sample])
  // Shrinkage keeps the eigenvectors and maps each eigenvalue λ to (1 − δ)λ + δm.
  const shrunkEig = sampleEig.map((l) => (1 - delta) * l + delta * sample.m)
  const curve = useMemo(() => DELTAS.map((d) => scaledFrobenius(shrink(sample.s, sample.m, d), sigma)), [sample, sigma])
  const current = scaledFrobenius(shrink(sample.s, sample.m, delta), sigma)
  const nonlinearError = useMemo(() => scaledFrobenius(sample.nonlinear.covariance, sigma), [sample, sigma])
  const oracle = DELTAS[curve.indexOf(Math.min(...curve))]
  const cond = (e: number[]) => (e[P - 1] > 1e-9 ? formatNumber(e[0] / e[P - 1]) : '∞')

  const eigRange = useHeldRange(niceRange([0, Math.max(...sampleEig, ...trueEig)]), truth)
  const errorRange = useHeldRange(niceRange([0, Math.max(...curve)]), truth)

  const buildEig = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true $\\Sigma$', x: INDEX, y: trueEig, colour: t.tab2, width: 2, dash: 'dashed' },
            { name: 'sample $S$', x: INDEX, y: sampleEig, colour: t.tab0, width: 2 },
            { name: 'linear shrinkage', x: INDEX, y: shrunkEig, colour: t.tab1, width: 2 },
            { name: 'nonlinear shrinkage', x: INDEX, y: nonlinearEig, colour: t.tab4, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'eigenvalue rank', limits: [1, P] },
          y: { label: 'eigenvalue', limits: eigRange },
        },
      ),
    [trueEig, sampleEig, shrunkEig, nonlinearEig, eigRange, t],
  )

  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'linear shrinkage', x: DELTAS, y: curve, colour: t.tab1, width: 2 },
            {
              name: 'nonlinear shrinkage',
              x: [0, 1],
              y: [nonlinearError, nonlinearError],
              colour: t.tab4,
              width: 1.5,
              dash: 'dotted',
            },
          ]),
          pointLayer([
            { name: 'current $\\delta$', x: [delta], y: [current], colour: t.fg, symbol: 'diamond', size: 16 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'shrinkage $\\delta$', limits: [0, 1] },
          y: { label: '$\\lVert \\hat{\\Sigma} - \\Sigma \\rVert^2 / p$', limits: errorRange },
        },
      ),
    [curve, nonlinearError, delta, current, errorRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Shrinking the sample covariance: one intensity for all, or one per eigenvalue"
      caption="Forty variables. Left: the sorted eigenvalues of the true covariance (dashed green), the sample covariance (blue), the linear shrinkage estimate at $\delta$ (orange) and the nonlinear (quadratic-inverse) shrinkage estimate (pink). With few observations the sample eigenvalues spread far beyond the true range, and below $n = 40$ the smallest are zero. Right: the estimation error of linear shrinkage for every intensity $\delta$ (orange, the current $\delta$ an ink diamond), and the error of nonlinear shrinkage (dotted pink). Drag the line labelled $\delta$, use the field, or apply the Ledoit–Wolf or OAS estimate, which land near the minimum without knowing the truth. With two clusters of true eigenvalues, linear shrinkage cannot pull both clusters to their own centres; nonlinear shrinkage can."
      controls={
        <>
          <Select label="truth" value={truth} options={TRUTHS} onChange={(v) => set({ truth: v })} />
          <NumberField
            label="observations $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={400}
            step={5}
            integer
            ladder={[20, 50, 200]}
          />
          <NumberField
            label="shrinkage $\delta$"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <Button variant="outline" size="sm" onClick={() => set({ delta: sample.lw })}>
            Ledoit–Wolf δ
          </Button>
          <Button variant="outline" size="sm" onClick={() => set({ delta: sample.oas })}>
            OAS δ
          </Button>
        </>
      }
      readouts={[
        { label: 'Ledoit–Wolf δ, OAS δ', value: `${formatNumber(sample.lw)}, ${formatNumber(sample.oas)}` },
        { label: 'best δ for this sample', value: formatNumber(oracle) },
        { label: 'error of S', value: formatNumber(curve[0]) },
        { label: 'error at δ', value: formatNumber(current) },
        { label: 'error of nonlinear shrinkage', value: formatNumber(nonlinearError) },
        { label: 'condition number: S, shrunk', value: `${cond(sampleEig)}, ${cond(shrunkEig)}` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildEig} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 320}
          narrowAspect={350 / 320}
          build={buildError}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={delta}
              min={0}
              max={1}
              step={0.01}
              label="$\delta$"
              onChange={(v) => set({ delta: v })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
