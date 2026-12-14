import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { COLLAPSE_TARGETS, densityAt, nllAgainstScale } from './mdn'

const T_RANGE: [number, number] = [0, 1]
const DENSITY_TOP = 6
const HANDLE_Y = 5.4
const NLL_TOP = 2
const SNAP = 0.012
const SIGMAS = Array.from({ length: 121 }, (_, i) => 10 ** (-6 + i / 20))
const WEIGHTS = [0.5, 0.5]
const BASE_GRID = Array.from({ length: 401 }, (_, i) => i / 400)
const RUG = { x: COLLAPSE_TARGETS, y: COLLAPSE_TARGETS.map(() => 0.15) }

/** μ₁ moved onto the nearest target when it comes within SNAP of one. */
function snapped(mu: number): number {
  const nearest = COLLAPSE_TARGETS.reduce((b, t) => (Math.abs(t - mu) < Math.abs(b - mu) ? t : b))
  return Math.abs(nearest - mu) < SNAP ? nearest : mu
}

/** The evaluation grid with points around each mean added, so a narrow component's peak is drawn. */
function gridAround(means: readonly number[], scales: readonly number[]): number[] {
  const extra = means.flatMap((m, k) => [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3].map((z) => m + z * scales[k]))
  return [...BASE_GRID, ...extra.filter((t) => t > T_RANGE[0] && t < T_RANGE[1])].sort((a, b) => a - b)
}

export function VarianceCollapse() {
  const t = useTokens()
  const { values, set } = useParams({ mu1: 0.2, mu2: 0.5, sigma1: 0.05, sigma2: 0.25, floor: 0 })
  const { mu1, mu2, sigma1, sigma2, floor } = values
  const means = useMemo(() => [mu1, mu2], [mu1, mu2])

  const curve = useMemo(
    () => nllAgainstScale(COLLAPSE_TARGETS, WEIGHTS, means, [0, sigma2], SIGMAS, floor),
    [means, sigma2, floor],
  )
  const current = useMemo(
    () => nllAgainstScale(COLLAPSE_TARGETS, WEIGHTS, means, [0, sigma2], [sigma1], floor)[0],
    [means, sigma1, sigma2, floor],
  )
  const density = useMemo(() => {
    const scales = [floor + sigma1, sigma2]
    const ts = gridAround(means, scales)
    return { ts, p: densityAt(WEIGHTS, means, scales, ts).map((v) => Math.min(v, DENSITY_TOP)) }
  }, [means, sigma1, sigma2, floor])
  const best = useMemo(() => {
    let b = 0
    curve.forEach((v, i) => {
      if (v < curve[b]) b = i
    })
    return { sigma: SIGMAS[b], nll: curve[b], atEdge: b === 0 }
  }, [curve])
  const onSample = COLLAPSE_TARGETS.includes(mu1)

  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'mixture density $p(t)$', x: density.ts, y: density.p, colour: t.tab0, width: 2 }]),
          points([{ name: 'targets', ...RUG, colour: t.fg, symbol: 'diamond' as const, size: 8 }]),
        ],
        {
          figure: fig,
          x: { label: 'target $t$', limits: T_RANGE },
          y: { label: 'density $p(t)$, cut at 6', limits: [0, DENSITY_TOP] },
        },
      ),
    [density, t],
  )
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'average NLL against $s$',
              x: SIGMAS,
              y: curve.map((v) => Math.min(v, NLL_TOP)),
              colour: t.tab1,
              width: 2,
            },
          ]),
          points([
            {
              name: 'current $s$',
              x: [sigma1],
              y: [Math.min(current, NLL_TOP)],
              colour: t.fg,
              symbol: 'diamond' as const,
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$s = \\sigma_1 - \\epsilon$ (log scale)', scale: 'log', limits: [SIGMAS[0], 1] },
          y: { label: 'average negative log-likelihood', limits: [Math.min(-1, Math.floor(best.nll)), NLL_TOP] },
        },
      ),
    [curve, sigma1, current, best, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Variance collapse in a two-component mixture"
      purpose="The likelihood of a Gaussian mixture is unbounded: a component centred on one target lowers the negative log-likelihood without limit as its standard deviation shrinks, unless a floor stops it."
      controls={
        <>
          <NumberField
            label="$s$, with $\sigma_1 = \epsilon + s$"
            value={sigma1}
            onChange={(v) => set({ sigma1: v })}
            min={1e-6}
            max={1}
            ladder={[1e-6, 1e-4, 0.01, 0.05, 0.2]}
          />
          <NumberField
            label="$\sigma_2$"
            value={sigma2}
            onChange={(v) => set({ sigma2: v })}
            min={0.02}
            max={1}
            ladder={[0.06, 0.1, 0.25, 0.5]}
          />
          <NumberField
            label="floor $\epsilon$"
            value={floor}
            onChange={(v) => set({ floor: v })}
            min={0}
            max={0.1}
            ladder={[0, 0.001, 0.01, 0.03]}
          />
        </>
      }
      readouts={[
        { label: 'average NLL', value: formatNumber(current) },
        { label: '$\\mu_1$', value: onSample ? `${formatNumber(mu1)} (on a target)` : formatNumber(mu1) },
        {
          label: 'best $s$ on the axis',
          value: best.atEdge
            ? 'none: falls without limit'
            : `${formatNumber(best.sigma)} (NLL ${formatNumber(best.nll)})`,
        },
      ]}
      caption="Eight targets observed at one input, fitted by two Gaussian components with weights 0.5 each. Left: the mixture density (cut at 6) and the targets (diamonds). Drag the two handles to move the means $\mu_1$ and $\mu_2$; $\mu_1$ snaps onto a target when it comes within 0.012 of one. Right: the average negative log-likelihood as the first standard deviation $\sigma_1 = \epsilon + s$ varies, with the current $s$ as a diamond. It opens with $\mu_1$ on the target 0.2 and no floor: the curve has a local minimum of $-0.08$ near $\sigma_1 = 0.05$, rises to 0.34 near $\sigma_1 = 0.01$, and then falls by $\ln 10 / 8 \approx 0.29$ for every tenfold decrease of $\sigma_1$, below the local minimum once $\sigma_1 < 3.5 \times 10^{-4}$ and to $-0.82$ at $10^{-6}$. With $\mu_1$ moved between targets the curve levels off at 0.83 instead. A floor $\epsilon = 0.01$ bounds it: the minimum is again $-0.08$, at $\sigma_1 \approx 0.052$."
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.2}
          build={buildDensity}
          overlay={
            <DraggablePoints
              points={means.map((m) => [m, HANDLE_Y] as [number, number])}
              constrain={chain(alongAxis('x', HANDLE_Y), inBox(T_RANGE, [HANDLE_Y, HANDLE_Y]))}
              onChange={(pts) => {
                const a = pts[0]
                const b = pts[1]
                if (a && b) set({ mu1: snapped(a[0]), mu2: b[0] })
              }}
              colour={(i) => (i === 0 ? t.tab2 : t.tab3)}
              labels={['mean μ₁', 'mean μ₂']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildCurve} />
      </div>
    </FigureFrame>
  )
}
