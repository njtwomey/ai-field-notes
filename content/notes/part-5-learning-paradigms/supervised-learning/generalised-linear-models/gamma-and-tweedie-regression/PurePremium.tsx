import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { PremiumInput, PremiumResult } from '../_shared/tweedie'

/** Pure premium by one Tweedie GLM and by frequency times severity, on a simulated motor portfolio. */
export function PurePremium() {
  const t = useTokens()
  const { values, set } = useParams({ n: 8000, severityShape: 1, seed: 2 })
  const input = useMemo((): PremiumInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, PremiumResult>({
        name: 'fitting the Tweedie and two-part models',
        module: 'generalised-linear-models/_shared/tweedie',
        fn: 'premium',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<PremiumResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<PremiumResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const r = finished ?? last

  const buildPremium = useCallback(
    (fig: Figure) => {
      const top = r ? Math.max(...r.binLoss, ...r.truth, ...r.tweedie, ...r.twoPart) * 1.15 : 1000
      return cartesian(
        [
          lines([
            {
              name: 'true pure premium',
              x: r ? r.grid : [],
              y: r ? r.truth : [],
              colour: t.tab2,
              dash: 'dashed',
              width: 2,
            },
            {
              name: `Tweedie GLM, $p$ = ${r ? formatNumber(r.power) : '…'}`,
              x: r ? r.grid : [],
              y: r ? r.tweedie : [],
              colour: t.tab0,
              width: 2.5,
            },
            {
              name: 'Poisson frequency × gamma severity',
              x: r ? r.grid : [],
              y: r ? r.twoPart : [],
              colour: t.tab1,
              width: 2.5,
              dash: 'dotted',
            },
          ]),
          ...(r && r.binX.length
            ? [
                points([
                  { name: 'observed loss per policy-year, binned', x: r.binX, y: r.binLoss, colour: t.fg, size: 8 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'rating factor $x$', limits: [0, 1] },
          y: { label: 'loss per policy-year', limits: [0, top] },
        },
      )
    },
    [r, t],
  )

  const buildProfile = useCallback(
    (fig: Figure) => {
      const lo = r ? Math.min(...r.profile) : 0
      const hi = r ? Math.max(...r.profile) : 1
      return cartesian(
        [
          lines([
            {
              name: 'profile log-likelihood',
              x: r ? r.powers : [],
              y: r ? r.profile : [],
              colour: t.tab0,
              width: 2.5,
              markers: true,
            },
          ]),
          ...(r
            ? [
                points([{ name: 'best power', x: [r.power], y: [hi], colour: t.fg, symbol: 'diamond', size: 11 }]),
                lines([
                  {
                    name: `power implied by the claim sizes, ${formatNumber(r.impliedPower, { digits: 3 })}`,
                    x: [r.impliedPower, r.impliedPower],
                    y: [lo, hi],
                    colour: t.tab2,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'variance power $p$', limits: [1.15, 1.85] },
          y: { label: 'log-likelihood', limits: [lo - 0.05 * (hi - lo + 1), hi + 0.05 * (hi - lo + 1)] },
        },
      )
    },
    [r, t],
  )

  const status =
    job.phase === 'running'
      ? ` (running… ${Math.round(100 * job.progress)}%)`
      : job.phase === 'error'
        ? ` (failed: ${String(job.error)})`
        : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pure premium: one Tweedie model or two parts"
      caption={`${values.n} policies with a rating factor $x$ uniform on [0, 1] and 0.2 to 1 policy-years of exposure. Claims arrive at $0.2 e^{0.9x}$ per year and cost gamma amounts with mean $1500 e^{-0.3x}$ and shape ${formatNumber(values.severityShape)}, so the true pure premium is $300 e^{0.6x}$. Left: the Tweedie GLM of loss per policy-year (weights = exposure) at the power with the highest profile likelihood, and the product of a Poisson frequency GLM and a gamma severity GLM. Right: the Tweedie profile log-likelihood over $p$, with the power $(a + 2)/(a + 1)$ that the claim-size shape $a$ implies.${status}`}
      controls={
        <>
          <NumberField
            label="policies"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={1000}
            max={20000}
            integer
            ladder={[2000, 8000, 20000]}
          />
          <NumberField
            label="claim-size shape $a$"
            value={values.severityShape}
            onChange={(v) => set({ severityShape: v })}
            min={0.3}
            max={5}
            step={0.1}
            ladder={[0.5, 1, 2, 4]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'share of policies with no claim', value: r ? formatNumber(r.zeroShare, { digits: 3 }) : '…' },
        {
          label: 'Tweedie power $\\hat{p}$ / dispersion $\\hat{\\phi}$',
          value: r ? `${formatNumber(r.power)} / ${formatNumber(r.phi, { digits: 3 })}` : '…',
        },
        {
          label: 'effect per unit $x$: frequency × severity',
          value: r
            ? `${formatNumber(r.frequencyRatio, { digits: 3 })} × ${formatNumber(r.severityRatio, { digits: 3 })} = ${formatNumber(r.frequencyRatio * r.severityRatio, { digits: 3 })}`
            : '…',
        },
        {
          label: 'effect per unit $x$: Tweedie (truth 1.82)',
          value: r ? formatNumber(r.tweedieRatio, { digits: 3 }) : '…',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildPremium} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildProfile} />
      </div>
    </FigureFrame>
  )
}
