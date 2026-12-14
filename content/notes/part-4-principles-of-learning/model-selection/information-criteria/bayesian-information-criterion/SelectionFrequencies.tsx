import { useCallback, useMemo } from 'react'
import { cartesian, columns, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { DEGREES, MAX_DEGREE, N_GRID, selectionStudy } from '../_shared/polynomialSelection'

const TRUE_DEGREE = 2
const nearest = (n: number) =>
  N_GRID.reduce((best, v, i) => (Math.abs(Math.log(v / n)) < Math.abs(Math.log(N_GRID[best] / n)) ? i : best), 0)
const pct = (v: number) => `${(100 * v).toFixed(0)}%`
const sum = (v: readonly number[]) => v.reduce((a, b) => a + b, 0)
const BAR = 0.19

/**
 * How often AIC, AICc and BIC choose the true degree of a quadratic regression function, against n. Left: the fraction
 * of samples in which each criterion picks degree 2, and the fraction in which it picks a larger degree. Right: the
 * distribution of the chosen degree at the n under the handle.
 */
export function SelectionFrequencies() {
  const { values: state, set } = useParams({ n: 250, noise: 0.5, replicates: 40 })
  // The study reruns once the controls come to rest.
  const inputs = useMemo(() => ({ noise: state.noise, replicates: state.replicates }), [state.noise, state.replicates])
  const settled = useSettled(inputs)
  const rows = useMemo(
    () => selectionStudy('selection-frequencies', 'quadratic', settled.noise, settled.replicates),
    [settled],
  )
  const stale = settled !== inputs
  const at = rows[nearest(state.n)]
  const over = (f: number[]) => sum(f.slice(TRUE_DEGREE + 1))

  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildRates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'AIC: true degree',
              x: N_GRID,
              y: rows.map((r) => r.frequency.aic[TRUE_DEGREE]),
              colour: t.tab0,
              width: 2,
              markers: true,
              opacity,
            },
            {
              name: 'AICc: true degree',
              x: N_GRID,
              y: rows.map((r) => r.frequency.aicc[TRUE_DEGREE]),
              colour: t.tab2,
              width: 2,
              markers: true,
              opacity,
            },
            {
              name: 'BIC: true degree',
              x: N_GRID,
              y: rows.map((r) => r.frequency.bic[TRUE_DEGREE]),
              colour: t.tab1,
              width: 2,
              markers: true,
              opacity,
            },
            {
              name: 'AIC: too large',
              x: N_GRID,
              y: rows.map((r) => over(r.frequency.aic)),
              colour: t.tab0,
              width: 2,
              dash: 'dashed',
              opacity,
            },
            {
              name: 'BIC: too large',
              x: N_GRID,
              y: rows.map((r) => over(r.frequency.bic)),
              colour: t.tab1,
              width: 2,
              dash: 'dashed',
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: `true degree ${TRUE_DEGREE}`,
          x: { label: 'observations $n$', scale: 'log', limits: [N_GRID[0], N_GRID[N_GRID.length - 1]] },
          y: { label: 'fraction of samples', limits: [0, 1] },
        },
      ),
    [rows, opacity, t],
  )
  const buildDegrees = useCallback(
    (fig: Figure) => {
      const bars = (shift: number, weights: readonly number[], name: string, colour: string) =>
        columns([
          {
            x: DEGREES.map((d) => d + shift),
            height: weights,
            width: 2 * BAR,
            name,
            colour,
            opacity: 0.85 * opacity,
          },
        ])
      return cartesian([bars(-0.2, at.frequency.aic, 'AIC', t.tab0), bars(0.2, at.frequency.bic, 'BIC', t.tab1)], {
        figure: fig,
        title: `$n = ${at.n}$`,
        x: { label: 'chosen degree', limits: [-0.5, MAX_DEGREE + 0.5], ticks: { interval: 1 } },
        y: { label: 'fraction of samples', limits: [0, 1] },
      })
    },
    [at, opacity, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How often each criterion finds the true degree"
      caption={`Samples of $n$ points with $x$ uniform on $[-1, 1]$ and $y = x^2 - 0.3 + \\sigma\\varepsilon$, so the true degree is ${TRUE_DEGREE}. Polynomials of degree 0 to ${MAX_DEGREE} are fitted by maximum likelihood and each criterion picks one. Left: the fraction of samples in which AIC (blue), AICc (green) and BIC (orange) pick degree ${TRUE_DEGREE} (solid), and the fraction in which AIC and BIC pick a larger degree (dashed), against $n$. BIC's overfitting fraction falls towards zero as $n$ grows; AIC's stays near a fixed level, because its penalty does not grow. At small $n$ with large noise both can also underfit. Right: the distribution of the degree chosen by AIC and BIC at the $n$ under the handle. Drag the handle on the left chart.`}
      controls={
        <>
          <NumberField
            label="$n$ under the handle"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={2000}
            integer
            log
          />
          <NumberField
            label="noise $\sigma$"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={1}
            step={0.05}
          />
          <NumberField
            label="samples per $n$"
            value={state.replicates}
            onChange={(v) => set({ replicates: v })}
            min={10}
            max={400}
            integer
            ladder={[20, 40, 100, 200]}
          />
        </>
      }
      readouts={[
        { label: `n = ${at.n}: AIC picks degree ${TRUE_DEGREE}`, value: pct(at.frequency.aic[TRUE_DEGREE]) },
        { label: 'BIC picks it', value: pct(at.frequency.bic[TRUE_DEGREE]) },
        { label: 'AIC overfits', value: pct(over(at.frequency.aic)) },
        { label: 'BIC overfits', value: pct(over(at.frequency.bic)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildRates}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={state.n}
              onChange={(v) => set({ n: Math.max(30, Math.min(2000, Math.round(v))) })}
              min={30}
              max={2000}
              step={1}
              label="n"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildDegrees} />
      </div>
    </FigureFrame>
  )
}
