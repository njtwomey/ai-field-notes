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
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { TRUE_COEF, type PathFamily, type PathInput, type PathResult } from '../_shared/glm-path'

const FAMILIES = [
  { value: 'binomial' as PathFamily, label: 'logistic' },
  { value: 'poisson' as PathFamily, label: 'Poisson' },
]

/** Elastic-net paths of a logistic or Poisson regression with eight correlated features, and the cross-validated deviance. */
export function GlmLassoPath() {
  const t = useTokens()
  const { values, set } = useParams({
    family: 'binomial' as PathFamily,
    l1Ratio: 1,
    rho: 0.5,
    n: 300,
    folds: 5,
    seed: 1,
    logAlpha: -1.5,
  })
  const { family, l1Ratio, rho, n, folds, seed, logAlpha } = values
  const input = useMemo(
    (): PathInput => ({ family, l1Ratio, rho, n, folds, seed }),
    [family, l1Ratio, rho, n, folds, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, PathResult>({
        name: 'fitting the path on every fold',
        module: 'generalised-linear-models/_shared/glm-path',
        fn: 'path',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<PathResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<PathResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const r = finished ?? last
  const xLimits: [number, number] = r
    ? [r.logAlphas[r.logAlphas.length - 1] ?? -4, (r.logAlphas[0] ?? 0) + 0.05]
    : [-4, 0]
  const truth = TRUE_COEF[values.family]
  const colours = [t.tab0, t.tab1, t.tab2]
  // The grid point nearest the dragged penalty.
  const at = r
    ? r.logAlphas.reduce(
        (best, v, i) => (Math.abs(v - logAlpha) < Math.abs((r.logAlphas[best] ?? 0) - logAlpha) ? i : best),
        0,
      )
    : 0
  const chosen = r?.coefs[at] ?? []

  const buildPath = useCallback(
    (fig: Figure) => {
      const all = r ? r.coefs.flat() : [0]
      const lim = Math.max(0.2, ...all.map(Math.abs)) * 1.1
      return cartesian(
        [
          lines(
            truth.map((b, j) => ({
              name: b !== 0 ? `x${j + 1} (true ${formatNumber(b)})` : j === 3 ? 'null features' : undefined,
              x: r ? r.logAlphas : [],
              y: r ? r.coefs.map((c) => c[j] ?? 0) : [],
              colour: b !== 0 ? colours[j] : t.muted,
              width: b !== 0 ? 2.5 : 1.5,
            })),
          ),
          ...(r
            ? [
                lines([
                  {
                    name: 'minimum CV deviance',
                    x: [Math.log10(r.best), Math.log10(r.best)],
                    y: [-lim, lim],
                    colour: t.fg,
                    dash: 'dashed',
                  },
                  {
                    name: 'one-standard-error rule',
                    x: [Math.log10(r.oneSe), Math.log10(r.oneSe)],
                    y: [-lim, lim],
                    colour: t.tab3,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'log₁₀ penalty λ', limits: xLimits },
          y: { label: 'coefficient', limits: [-lim, lim] },
        },
      )
    },
    [r, truth, xLimits, colours, t],
  )

  const buildCv = useCallback(
    (fig: Figure) => {
      const lo = r ? Math.min(...r.cvMean.map((m, i) => m - (r.cvSe[i] ?? 0))) : 0
      const hi = r ? Math.max(...r.cvMean.map((m, i) => m + (r.cvSe[i] ?? 0))) : 1
      const ib = r ? r.alphas.indexOf(r.best) : -1
      const io = r ? r.alphas.indexOf(r.oneSe) : -1
      return cartesian(
        [
          band([
            {
              name: '± 1 standard error',
              x: r ? r.logAlphas : [],
              lower: r ? r.cvMean.map((m, i) => m - (r.cvSe[i] ?? 0)) : [],
              upper: r ? r.cvMean.map((m, i) => m + (r.cvSe[i] ?? 0)) : [],
              colour: t.tab0,
              opacity: 0.2,
            },
          ]),
          lines([
            {
              name: 'mean held-out deviance',
              x: r ? r.logAlphas : [],
              y: r ? r.cvMean : [],
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          ...(r && ib >= 0 && io >= 0
            ? [
                points([
                  {
                    name: 'minimum',
                    x: [r.logAlphas[ib] ?? 0],
                    y: [r.cvMean[ib] ?? 0],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 11,
                  },
                  {
                    name: 'one-standard-error choice',
                    x: [r.logAlphas[io] ?? 0],
                    y: [r.cvMean[io] ?? 0],
                    colour: t.tab3,
                    symbol: 'diamond',
                    size: 11,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'log₁₀ penalty λ', limits: xLimits },
          y: { label: 'deviance per observation', limits: [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)] },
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
      title="Elastic-net paths of a GLM"
      caption={`${values.n} rows of eight standard normal features with correlation ${formatNumber(values.rho)} between neighbours; three features are active (coloured) and five are null (grey). Left: coefficients of the penalised ${values.family === 'binomial' ? 'logistic' : 'Poisson'} regression along 30 penalties, each fit by IRLS with coordinate descent inside and warm-started at the previous one. Drag the vertical line to read the coefficients at a penalty. Right: the ${values.folds}-fold cross-validated deviance per held-out observation, its minimum, and the largest penalty within one standard error of it.${status}`}
      controls={
        <>
          <Choice
            label="model"
            value={values.family}
            options={FAMILIES}
            onChange={(v) => set({ family: v })}
            width="auto"
          />
          <NumberField
            label="L1 share α"
            value={values.l1Ratio}
            onChange={(v) => set({ l1Ratio: v })}
            min={0.05}
            max={1}
            step={0.05}
            ladder={[0.1, 0.5, 1]}
          />
          <NumberField
            label="correlation ρ"
            value={values.rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={0.95}
            step={0.05}
            ladder={[0, 0.5, 0.9]}
          />
          <NumberField
            label="rows"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={60}
            max={1500}
            integer
            ladder={[100, 300, 1000]}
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
        { label: 'penalty λ at the line', value: r ? formatNumber(r.alphas[at] ?? 0, { digits: 3 }) : '…' },
        { label: 'non-zero coefficients', value: r ? String(chosen.filter((c) => c !== 0).length) : '…' },
        {
          label: 'coefficients at the line',
          value: r ? chosen.map((c) => formatNumber(c, { digits: 2 })).join(', ') : '…',
        },
        {
          label: 'minimum / one-standard-error λ',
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
              colour={t.tab4}
              axis="x"
              value={logAlpha}
              onChange={(v) => set({ logAlpha: Math.round(Math.min(xLimits[1], Math.max(xLimits[0], v)) * 100) / 100 })}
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
