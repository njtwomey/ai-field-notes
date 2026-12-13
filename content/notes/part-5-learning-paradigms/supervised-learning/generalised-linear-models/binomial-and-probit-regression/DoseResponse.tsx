import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { doseResponseStudy, type BinaryLink } from '../_shared/binomial'

type Source = 'bliss' | 'simulated'

const LINK_OPTIONS: { value: BinaryLink; label: string }[] = [
  { value: 'logit', label: 'logit' },
  { value: 'probit', label: 'probit' },
  { value: 'cloglog', label: 'complementary log-log' },
]

/** Grouped dose-response counts fitted with the logit, probit and complementary log-log links. */
export function DoseResponse() {
  const t = useTokens()
  const { values, set } = useParams({ source: 'bliss' as Source, truth: 'cloglog' as BinaryLink, m: 60, seed: 1 })
  const { source, truth, m, seed } = values
  const r = useMemo(() => doseResponseStudy({ source, truth, m, seed }), [source, truth, m, seed])
  const colour: Record<BinaryLink, string> = useMemo(() => ({ logit: t.tab0, probit: t.tab1, cloglog: t.tab2 }), [t])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...r.fits.map((f) => ({ name: f.link, x: r.grid, y: f.curve, colour: colour[f.link], width: 2.5 })),
            ...(r.truthCurve
              ? [
                  {
                    name: `true curve (${truth})`,
                    x: r.grid,
                    y: r.truthCurve,
                    colour: t.muted,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
          points([
            {
              name: 'observed proportion killed',
              x: r.dose,
              y: r.killed.map((k, i) => k / (r.exposed[i] ?? 1)),
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'dose, log₁₀ CS₂ (mg/l)', limits: [1.65, 1.92] },
          y: { label: 'proportion killed', limits: [0, 1] },
        },
      ),
    [r, colour, truth, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One data set, three links"
      caption={
        <>
          Grouped binary outcomes at eight doses, fitted by maximum likelihood with each link (response: proportion
          killed; weights: beetles exposed). Bliss&apos;s beetles die slowly at low doses and reach 100% abruptly at
          high doses; only the asymmetric complementary log-log follows both ends, and its residual deviance is a third
          of the others on 6 degrees of freedom. Switch to simulated counts to see how many subjects per dose it takes
          to tell the links apart: with 60 per dose the wrong symmetric link often fits as well as the true one; with
          1000 the deviance picks the true link.
        </>
      }
      controls={
        <>
          <Select
            label="data"
            value={source}
            options={[
              { value: 'bliss', label: 'Bliss beetles (1935)' },
              { value: 'simulated', label: 'simulated at the same doses' },
            ]}
            onChange={(v) => set({ source: v as Source })}
          />
          {source === 'simulated' && (
            <>
              <Select
                label="true link"
                value={truth}
                options={LINK_OPTIONS}
                onChange={(v) => set({ truth: v as BinaryLink })}
              />
              <NumberField
                label="subjects per dose"
                value={m}
                onChange={(v) => set({ m: v })}
                min={5}
                max={5000}
                integer
                ladder={[20, 60, 500, 5000]}
              />
              <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
            </>
          )}
        </>
      }
      readouts={r.fits.flatMap((f) => [
        {
          label: `${f.link}: deviance (p)`,
          value: `${formatNumber(f.deviance, { digits: 3 })} (${formatNumber(f.pValue, { digits: 2 })})`,
        },
        {
          label: `${f.link}: LD₁₀, LD₅₀, LD₉₀`,
          value: [f.ld10, f.ld50, f.ld90].map((v) => v.toFixed(3)).join(', '),
        },
      ])}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
