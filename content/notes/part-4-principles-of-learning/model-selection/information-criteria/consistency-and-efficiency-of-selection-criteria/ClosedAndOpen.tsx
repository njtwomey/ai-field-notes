import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useSettled } from 'omai-render/react'
import { MAX_DEGREE, N_GRID, selectionStudy, type SelectionSummary } from '../_shared/polynomialSelection'

const TRUE_DEGREE = 2
const N_RANGE: [number, number] = [N_GRID[0], N_GRID[N_GRID.length - 1]]
const fmt = (v: number) => (Number.isFinite(v) ? v.toFixed(2) : '—')
const last = (rows: SelectionSummary[]) => rows[rows.length - 1]

/**
 * Consistency and efficiency side by side. Left, a quadratic truth that the degree-2 candidate contains: the fraction of
 * samples in which AIC and BIC pick the true degree. Right, the truth sin(πx), which no polynomial contains: the mean
 * degree each criterion picks beside the mean degree of the best fit on each sample.
 */
export function ClosedAndOpen() {
  const { values: state, set } = useParams({ noise: 0.8, replicates: 20 })
  // Both studies rerun once the controls come to rest.
  const inputs = useMemo(() => ({ noise: state.noise, replicates: state.replicates }), [state.noise, state.replicates])
  const settled = useSettled(inputs)
  const closed = useMemo(
    () => selectionStudy('closed-and-open', 'quadratic', settled.noise, settled.replicates),
    [settled],
  )
  const open = useMemo(() => selectionStudy('closed-and-open', 'sine', settled.noise, settled.replicates), [settled])
  const stale = settled !== inputs

  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildClosed = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'AIC',
              x: N_GRID,
              y: closed.map((r) => r.frequency.aic[TRUE_DEGREE]),
              colour: t.tab0,
              width: 2,
              markers: true,
              opacity,
            },
            {
              name: 'BIC',
              x: N_GRID,
              y: closed.map((r) => r.frequency.bic[TRUE_DEGREE]),
              colour: t.tab1,
              width: 2,
              markers: true,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'a candidate is true',
          x: { label: 'observations $n$', scale: 'log', limits: N_RANGE },
          y: { label: 'fraction choosing the true degree', limits: [0, 1] },
        },
      ),
    [closed, opacity, t],
  )
  const buildOpen = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'best degree (oracle)',
              x: N_GRID,
              y: open.map((r) => r.bestDegree),
              colour: t.fg,
              width: 2,
              dash: 'dashed',
              opacity,
            },
            {
              name: 'AIC',
              x: N_GRID,
              y: open.map((r) => r.meanDegree.aic),
              colour: t.tab0,
              width: 2,
              markers: true,
              opacity,
            },
            {
              name: 'BIC',
              x: N_GRID,
              y: open.map((r) => r.meanDegree.bic),
              colour: t.tab1,
              width: 2,
              markers: true,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'no candidate is true',
          x: { label: 'observations $n$', scale: 'log', limits: N_RANGE },
          y: { label: 'mean chosen degree', limits: [0, MAX_DEGREE] },
        },
      ),
    [open, opacity, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Consistency when a candidate is true, efficiency when none is"
      caption={`Polynomials of degree 0 to ${MAX_DEGREE} fitted by maximum likelihood to $n$ points with $x$ uniform on $[-1, 1]$ and Gaussian noise $\\sigma$; AIC (blue) and BIC (orange) each pick a degree. Left: the truth is $x^2 - 0.3$, which the degree-${TRUE_DEGREE} candidate contains. The fraction of samples in which BIC picks degree ${TRUE_DEGREE} rises towards one as $n$ grows: BIC is consistent. AIC's stays below one, because it keeps spurious terms with a probability that does not shrink. Right: the truth is $\\sin(\\pi x)$, which no polynomial contains. The ink dashed curve is the mean degree of the best fit on each sample, the oracle's choice, measured by squared distance from the true function over $[-1, 1]$; it rises with $n$, because more data pay for more terms. AIC follows it. BIC's heavier penalty keeps it a step or two behind, so at large $n$ its fits are too smooth: the readouts give the excess error of each criterion's choice divided by the oracle's at the largest $n$. At small $n$ the lag can help BIC, which shows that efficiency is a large-sample property. Each point averages the samples per $n$.`}
      controls={
        <>
          <NumberField
            label="noise $\sigma$"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0.2}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="samples per $n$"
            value={state.replicates}
            onChange={(v) => set({ replicates: v })}
            min={10}
            max={400}
            integer
            ladder={[20, 50, 100, 200]}
          />
        </>
      }
      readouts={[
        {
          label: `closed, n = ${last(closed).n}: AIC picks degree ${TRUE_DEGREE}`,
          value: fmt(last(closed).frequency.aic[TRUE_DEGREE]),
        },
        { label: 'BIC picks it', value: fmt(last(closed).frequency.bic[TRUE_DEGREE]) },
        { label: `open, n = ${last(open).n}: AIC excess error ÷ oracle's`, value: fmt(last(open).lossRatio.aic) },
        { label: "BIC excess error ÷ oracle's", value: fmt(last(open).lossRatio.bic) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildClosed} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildOpen} />
      </div>
    </FigureFrame>
  )
}
