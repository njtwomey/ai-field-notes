import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { ACTIVE, type CoxPathInput, type CoxPathResult } from '../_shared/cox-path'

/** Elastic-net Cox coefficient paths on 50 features with five active, and the cross-validated partial likelihood. */
export function CoxLassoPath() {
  const t = useTokens()
  const { values, set } = useParams({ l1Ratio: 1, n: 150, p: 50, censoringRate: 0.1, folds: 5, seed: 1, logLambda: -1 })
  const input = useMemo(
    (): CoxPathInput => ({
      n: values.n,
      p: values.p,
      l1Ratio: values.l1Ratio,
      censoringRate: values.censoringRate,
      folds: values.folds,
      seed: values.seed,
    }),
    [values.n, values.p, values.l1Ratio, values.censoringRate, values.folds, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, CoxPathResult>({
        name: 'fitting the path on every fold',
        module: 'penalised-cox-regression/path',
        fn: 'path',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CoxPathResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<CoxPathResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const r = finished ?? last
  const xLimits: [number, number] = r
    ? [r.logLambdas[r.logLambdas.length - 1] ?? -3, (r.logLambdas[0] ?? 0) + 0.05]
    : [-3, 0]
  const at = r
    ? r.logLambdas.reduce(
        (best, v, i) =>
          Math.abs(v - values.logLambda) < Math.abs((r.logLambdas[best] ?? 0) - values.logLambda) ? i : best,
        0,
      )
    : 0
  const chosen = r?.coefs[at] ?? []
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4], [t])

  const buildPath = useCallback(
    (fig: Figure) => {
      const lim = r ? Math.max(0.2, ...r.coefs.flat().map(Math.abs)) * 1.1 : 1
      const p = r?.coefs[0]?.length ?? 0
      return cartesian(
        [
          lines(
            Array.from({ length: p }, (_, j) => ({
              name:
                j < ACTIVE.length
                  ? `$x_{${j + 1}}$ (true ${formatNumber(ACTIVE[j] ?? 0)})`
                  : j === ACTIVE.length
                    ? 'null features'
                    : undefined,
              x: r ? r.logLambdas : [],
              y: r ? r.coefs.map((c) => c[j] ?? 0) : [],
              colour: j < ACTIVE.length ? (colours[j] ?? t.fg) : t.muted,
              width: j < ACTIVE.length ? 2.5 : 1,
            })),
          ),
          ...(r
            ? [
                lines([
                  {
                    name: 'maximum CV partial likelihood',
                    x: [Math.log10(r.best), Math.log10(r.best)],
                    y: [-lim, lim],
                    colour: t.fg,
                    dash: 'dashed',
                  },
                  {
                    name: 'one-standard-error rule',
                    x: [Math.log10(r.oneSe), Math.log10(r.oneSe)],
                    y: [-lim, lim],
                    colour: t.tab7,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10}$ penalty $\\lambda$', limits: xLimits },
          y: { label: 'coefficient (standardised feature)', limits: [-lim, lim] },
        },
      )
    },
    [r, xLimits, colours, t],
  )

  const buildCv = useCallback(
    (fig: Figure) => {
      const lo = r ? Math.min(...r.cvMean.map((m, i) => m - (r.cvSe[i] ?? 0))) : -6
      const hi = r ? Math.max(...r.cvMean.map((m, i) => m + (r.cvSe[i] ?? 0))) : -4
      const ib = r ? r.lambdas.indexOf(r.best) : -1
      const io = r ? r.lambdas.indexOf(r.oneSe) : -1
      return cartesian(
        [
          band([
            {
              name: '$\\pm 1$ standard error',
              x: r ? r.logLambdas : [],
              lower: r ? r.cvMean.map((m, i) => m - (r.cvSe[i] ?? 0)) : [],
              upper: r ? r.cvMean.map((m, i) => m + (r.cvSe[i] ?? 0)) : [],
              colour: t.tab0,
              opacity: 0.2,
            },
          ]),
          lines([
            {
              name: 'cross-validated partial log-likelihood',
              x: r ? r.logLambdas : [],
              y: r ? r.cvMean : [],
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          ...(r && ib >= 0 && io >= 0
            ? [
                points([
                  {
                    name: 'maximum',
                    x: [r.logLambdas[ib] ?? 0],
                    y: [r.cvMean[ib] ?? 0],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 11,
                  },
                  {
                    name: 'one-standard-error choice',
                    x: [r.logLambdas[io] ?? 0],
                    y: [r.cvMean[io] ?? 0],
                    colour: t.tab7,
                    symbol: 'diamond',
                    size: 11,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10}$ penalty $\\lambda$', limits: xLimits },
          y: { label: 'per held-out event', limits: [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)] },
        },
      )
    },
    [r, xLimits, t],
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
      title="Elastic-net Cox regression along a penalty path"
      caption={`${values.n} simulated subjects with ${values.p} standard normal features, of which the first five have log hazard ratios 1.0, −0.8, 0.6, −0.5 and 0.4 (coloured) and the rest none (grey); event times are exponential and censoring exponential at rate ${formatNumber(values.censoringRate)} per year. Left: the coefficients along 30 penalties, each fit by Newton rounds with a weighted elastic net inside, warm-started from the previous penalty. Drag the vertical line to read the coefficients at a penalty; the dashed ink and red lines mark the two choices on the right. Right: the ${values.folds}-fold cross-validated partial log-likelihood per held-out event (blue, with a band of $\\pm 1$ standard error), its maximum (ink diamond), and the largest penalty within one standard error of it (red diamond).${status}`}
      controls={
        <>
          <NumberField
            label="$\ell_1$ share $\alpha$"
            value={values.l1Ratio}
            onChange={(v) => set({ l1Ratio: v })}
            min={0.05}
            max={1}
            step={0.05}
            ladder={[0.1, 0.5, 1]}
          />
          <NumberField
            label="subjects"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={60}
            max={600}
            integer
            ladder={[100, 150, 400]}
          />
          <NumberField
            label="features"
            value={values.p}
            onChange={(v) => set({ p: v })}
            min={5}
            max={100}
            integer
            ladder={[10, 50, 100]}
          />
          <NumberField
            label="censoring rate"
            value={values.censoringRate}
            onChange={(v) => set({ censoringRate: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.3]}
          />
          <NumberField
            label="folds"
            value={values.folds}
            onChange={(v) => set({ folds: v })}
            min={3}
            max={10}
            integer
            ladder={[3, 5, 10]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'events', value: r ? String(r.events) : '…' },
        { label: 'penalty λ at the line', value: r ? formatNumber(r.lambdas[at] ?? 0, { digits: 3 }) : '…' },
        { label: 'non-zero coefficients', value: r ? String(chosen.filter((c) => c !== 0).length) : '…' },
        {
          label: 'first five at the line',
          value: r
            ? chosen
                .slice(0, 5)
                .map((c) => formatNumber(c, { digits: 2 }))
                .join(', ')
            : '…',
        },
        {
          label: 'maximum / one-standard-error λ',
          value: r ? `${formatNumber(r.best, { digits: 3 })} / ${formatNumber(r.oneSe, { digits: 3 })}` : '…',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildPath}
          overlay={
            <DraggableLine
              colour={t.tab5}
              axis="x"
              value={values.logLambda}
              onChange={(v) =>
                set({ logLambda: Math.round(Math.min(xLimits[1], Math.max(xLimits[0], v)) * 100) / 100 })
              }
              min={xLimits[0]}
              max={xLimits[1]}
              step={0.01}
              label="penalty"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildCv} />
      </div>
    </FigureFrame>
  )
}
