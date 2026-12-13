import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { overdispersionStudy, type OverdispersionInput } from '../_shared/counts'

type Source = OverdispersionInput['source']

const SOURCES = [
  { value: 'bikes' as Source, label: 'bike rentals (UCI)' },
  { value: 'simulated' as Source, label: 'simulated NB2 counts' },
]

const p = (v: number) => (v < 1e-4 ? '< 0.0001' : formatNumber(v, { digits: 2 }))

/** Binned squared residuals of a Poisson fit against its fitted means, beside three variance functions. */
export function VarianceFunction() {
  const t = useTokens()
  const { values, set } = useParams({ source: 'bikes' as Source, alpha: 0.5, n: 400, seed: 1 })
  const r = useMemo(() => overdispersionStudy(values), [values])
  const all = [...r.binVariance, ...r.nbVar, ...r.quasiVar, ...r.poissonVar].filter((v) => v > 0)
  const yLimits: [number, number] = [Math.min(...all) / 1.5, Math.max(...all) * 1.5]
  const xLimits: [number, number] = [(r.grid[0] ?? 1) / 1.2, (r.grid[r.grid.length - 1] ?? 10) * 1.2]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Poisson: V = μ', x: r.grid, y: r.poissonVar, colour: t.tab0, width: 2 },
            {
              name: `quasi-Poisson: ${formatNumber(r.phi, { digits: 3 })} μ`,
              x: r.grid,
              y: r.quasiVar,
              colour: t.tab1,
              width: 2.5,
            },
            {
              name: `NB2: μ + ${formatNumber(r.alphaHat, { digits: 3 })} μ²`,
              x: r.grid,
              y: r.nbVar,
              colour: t.tab2,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'mean (y − μ̂)² in bins of μ̂',
              x: r.binMean,
              y: r.binVariance,
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'fitted mean μ̂', scale: 'log', limits: xLimits },
          y: { label: 'variance', scale: 'log', limits: yLimits },
        },
      ),
    [r, t, xLimits, yLimits],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which variance function do the counts follow?"
      caption={
        <>
          {r.label}. A Poisson regression is fitted by IRLS; the observations are cut into twelve bins of the fitted
          mean, and each diamond is the bin&apos;s mean squared residual against its mean fitted value, on log–log axes.
          The Poisson line has slope 1 through the origin, quasi-Poisson shifts it up by the Pearson dispersion φ̂, and
          NB2 (with α by maximum likelihood) bends from slope 1 to slope 2. On the bike data the squared residuals sit
          two to three orders of magnitude above the Poisson line.
        </>
      }
      controls={
        <>
          <Choice
            label="data"
            value={values.source}
            options={SOURCES}
            onChange={(v) => set({ source: v })}
            width="auto"
          />
          {values.source === 'simulated' ? (
            <>
              <NumberField
                label="true α"
                value={values.alpha}
                onChange={(v) => set({ alpha: v })}
                min={0.01}
                max={2}
                step={0.01}
                ladder={[0.01, 0.2, 0.5, 1]}
              />
              <NumberField
                label="counts"
                value={values.n}
                onChange={(v) => set({ n: v })}
                min={50}
                max={3000}
                integer
                ladder={[100, 400, 2000]}
              />
              <NumberField
                label="seed"
                value={values.seed}
                onChange={(v) => set({ seed: v })}
                min={0}
                max={999}
                integer
              />
            </>
          ) : null}
        </>
      }
      readouts={[
        { label: 'Pearson dispersion φ̂', value: formatNumber(r.phi, { digits: 3 }) },
        { label: 'NB2 α̂ (maximum likelihood)', value: formatNumber(r.alphaHat, { digits: 3 }) },
        {
          label: 'Cameron–Trivedi test of α = 0',
          value: `α̂ = ${formatNumber(r.ct.alpha, { digits: 3 })}, t = ${formatNumber(r.ct.t, { digits: 3 })}, p ${p(r.ct.p).startsWith('<') ? '' : '= '}${p(r.ct.p)}`,
        },
        {
          label: 'likelihood ratio NB2 vs Poisson',
          value: `${formatNumber(r.lr, { digits: 4 })}, p ${p(r.lrP).startsWith('<') ? '' : '= '}${p(r.lrP)}`,
        },
        {
          label: `${r.effect.name} ± se: Poisson / quasi / NB2`,
          value: `${formatNumber(r.effect.poisson, { digits: 3 })} ± ${formatNumber(r.effect.sePoisson, { digits: 2 })} / ± ${formatNumber(r.effect.seQuasi, { digits: 2 })} / ${formatNumber(r.effect.nb, { digits: 3 })} ± ${formatNumber(r.effect.seNb, { digits: 2 })}`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
