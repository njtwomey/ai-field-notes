import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { CountModel, ExcessZerosInput, ExcessZerosResult } from '../_shared/zero-inflated'

const LABEL: Record<CountModel, string> = {
  poisson: 'Poisson',
  'negative-binomial': 'negative binomial',
  'zero-inflated': 'zero-inflated Poisson',
  hurdle: 'hurdle Poisson',
}

/** Observed count frequencies against the frequencies four fitted count regressions expect. */
export function ExcessZeros() {
  const t = useTokens()
  const { values, set } = useParams({ inflation: 0.3, n: 300, seed: 1 })
  const input = useMemo((): ExcessZerosInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, ExcessZerosResult>({
        name: 'fitting four count models',
        module: 'generalised-linear-models/_shared/zero-inflated',
        fn: 'excessZeros',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ExcessZerosResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<ExcessZerosResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const r = finished ?? last
  const colour: Record<CountModel, string> = useMemo(
    () => ({ poisson: t.tab1, 'negative-binomial': t.tab2, 'zero-inflated': t.tab3, hurdle: t.tab4 }),
    [t],
  )

  const build = useCallback(
    (fig: Figure) => {
      if (!r)
        return cartesian([lines([{ x: [], y: [] }])], {
          figure: fig,
          x: { label: 'count y', limits: [-0.6, 10.6] },
          y: { label: 'number of rows', limits: [0, 1] },
        })
      const top = Math.max(...r.observed, ...r.models.flatMap((m) => m.expected)) * 1.1
      const kMax = r.counts[r.counts.length - 1] ?? 10
      return cartesian(
        [
          histogram(r.counts, {
            bins: r.counts.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: r.observed,
            name: 'observed',
            colour: t.tab0,
            opacity: 0.5,
          }),
          lines(
            r.models.map((m) => ({
              name: LABEL[m.model],
              x: r.counts,
              y: m.expected,
              colour: colour[m.model],
              width: 2,
              markers: true,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'count y', limits: [-0.6, kMax + 0.6] },
          y: { label: 'number of rows', limits: [0, top] },
        },
      )
    },
    [r, colour, t],
  )

  const status =
    job.phase === 'running' ? ' (fitting…)' : job.phase === 'error' ? ` (failed: ${String(job.error)})` : ''
  const zerosOf = (m: CountModel) => r?.models.find((s) => s.model === m)?.expected[0] ?? Number.NaN
  const aicOf = (m: CountModel) => r?.models.find((s) => s.model === m)?.aic ?? Number.NaN

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where the zeros go"
      caption={`${values.n} counts with log rate $0.8 + 0.7x$ ($x$ uniform on $[-1.5, 1.5]$); each row is a structural zero with probability ${formatNumber(values.inflation)}, otherwise a Poisson draw. Bars: the observed number of rows with each count. Lines: the number each fitted regression expects, $\\sum_i P(y_i = k \\mid x_i)$. The Poisson fit cannot place enough mass at 0 and too much at 1 and 2. The negative binomial reaches the zeros only by widening the whole law, so it overshoots the long tail. The zero-inflated and hurdle models match the zeros and the positive counts at once. Set the inflation to 0: all four fits agree and the extra parameters buy nothing in AIC.${status}`}
      controls={
        <>
          <NumberField
            label="structural-zero probability"
            value={values.inflation}
            onChange={(v) => set({ inflation: v })}
            min={0}
            max={0.9}
            step={0.05}
            ladder={[0, 0.3, 0.6]}
          />
          <NumberField
            label="rows"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={3000}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'observed zeros (structural)', value: r ? `${r.zeros} (${r.structural})` : '…' },
        {
          label: 'expected zeros: Poisson, NB, ZIP, hurdle',
          value: r
            ? (['poisson', 'negative-binomial', 'zero-inflated', 'hurdle'] as const)
                .map((m) => zerosOf(m).toFixed(1))
                .join(', ')
            : '…',
        },
        {
          label: 'AIC: Poisson, NB, ZIP, hurdle',
          value: r
            ? (['poisson', 'negative-binomial', 'zero-inflated', 'hurdle'] as const)
                .map((m) => aicOf(m).toFixed(1))
                .join(', ')
            : '…',
        },
        {
          label: 'ZIP: π̂ (true), slope (true 0.7)',
          value: r
            ? `${formatNumber(r.piHat, { digits: 3 })} (${formatNumber(r.truth.inflation)}), ${formatNumber(r.slopeZip, { digits: 3 })}`
            : '…',
        },
        {
          label: 'Poisson slope; NB α̂',
          value: r ? `${formatNumber(r.slopePoisson, { digits: 3 })}; ${formatNumber(r.alphaNb, { digits: 3 })}` : '…',
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
