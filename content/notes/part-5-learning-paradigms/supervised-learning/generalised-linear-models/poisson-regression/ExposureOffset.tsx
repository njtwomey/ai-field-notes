import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { exposureStudy } from '../_shared/counts'

/** Claim rates with and without the exposure offset, and the rate ratio each model estimates. */
export function ExposureOffset() {
  const t = useTokens()
  const { values, set } = useParams({ n: 2000, dependence: 0.8, rateRatio: 2, seed: 1 })
  const r = useMemo(() => exposureStudy(values), [values])
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab3], [t])
  const top = Math.max(...r.binRate, ...r.truth, ...r.offset, ...r.naive) * 1.15

  const buildRates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true rate', x: r.grid, y: r.truth, colour: t.tab2, dash: 'dashed', width: 2 },
            { name: 'offset model', x: r.grid, y: r.offset, colour: colours[0], width: 2.5 },
            { name: 'no exposure, per mean policy-year', x: r.grid, y: r.naive, colour: colours[1], width: 2.5 },
          ]),
          points([{ name: 'observed claims / policy-years, binned', x: r.binX, y: r.binRate, colour: t.fg, size: 8 }]),
        ],
        {
          figure: fig,
          x: { label: 'rating factor x', limits: [0, 1] },
          y: { label: 'claims per policy-year', limits: [0, top] },
        },
      ),
    [r, top, t, colours],
  )

  const buildRatios = useCallback(
    (fig: Figure) => {
      const ys = r.ratios.map((_, i) => 3 - i)
      const lo = Math.min(values.rateRatio, ...r.ratios.map((q) => q.lower)) / 1.3
      const hi = Math.max(values.rateRatio, ...r.ratios.map((q) => q.upper)) * 1.3
      return cartesian(
        [
          lines([
            ...r.ratios.map((q, i) => ({
              x: [q.lower, q.upper],
              y: [ys[i] ?? 0, ys[i] ?? 0],
              colour: colours[i],
              width: 3,
            })),
            {
              name: 'true rate ratio',
              x: [values.rateRatio, values.rateRatio],
              y: [0.4, 3.6],
              colour: t.tab2,
              dash: 'dashed',
            },
          ]),
          points([
            ...r.ratios.map((q, i) => ({
              name: q.label,
              x: [q.estimate],
              y: [ys[i] ?? 0],
              colour: colours[i],
              size: 10,
            })),
            {
              x: r.ratios.map((q) => q.estimate),
              y: ys.map((y) => y + 0.28),
              labels: r.ratios.map((q) => q.label),
              labelPosition: 'inside' as const,
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'rate ratio per unit of x, 95% interval', scale: 'log', limits: [lo, hi] },
          y: { label: '', limits: [0.4, 3.6] },
        },
      )
    },
    [r, values.rateRatio, t, colours],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exposure as an offset"
      caption={
        <>
          {values.n} policies with a rating factor x uniform on [0, 1] and an exposure of 0.1 to 1 policy-years that
          depends on x. Claims are Poisson with mean (exposure) × 0.2 × {formatNumber(values.rateRatio)}
          <sup>x</sup>. Left: observed claims per policy-year in eight bins of x, the true rate, the Poisson fit with
          the offset log t, and the fit that ignores exposure (scaled to an average policy). Right: the rate ratio per
          unit of x that each model estimates. When exposure rises with x, the model without it credits x with the extra
          claims that longer exposure brings; with log t as a free feature, x and log t are collinear and the interval
          widens.
        </>
      }
      controls={
        <>
          <NumberField
            label="exposure–x dependence"
            value={values.dependence}
            onChange={(v) => set({ dependence: v })}
            min={-0.9}
            max={0.9}
            step={0.1}
            ladder={[-0.8, 0, 0.8]}
          />
          <NumberField
            label="true rate ratio"
            value={values.rateRatio}
            onChange={(v) => set({ rateRatio: v })}
            min={0.5}
            max={4}
            step={0.1}
            ladder={[1, 2, 3]}
          />
          <NumberField
            label="policies"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={200}
            max={8000}
            integer
            ladder={[500, 2000, 8000]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'offset model: deviance / df',
          value: `${formatNumber(r.fit.deviance)} / ${r.fit.df} (p = ${formatNumber(r.fit.devianceP, { digits: 2 })})`,
        },
        {
          label: 'Pearson X² / df',
          value: `${formatNumber(r.fit.pearson)} / ${r.fit.df} (p = ${formatNumber(r.fit.pearsonP, { digits: 2 })})`,
        },
        { label: 'dispersion X²/(n − p)', value: formatNumber(r.fit.dispersion, { digits: 3 }) },
        {
          label: 'coefficient of log t as a feature',
          value: `${formatNumber(r.logExposureCoef, { digits: 3 })} ± ${formatNumber(r.logExposureSe, { digits: 2 })}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildRates} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildRatios} />
      </div>
    </FigureFrame>
  )
}
