import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { concordanceIndex } from 'omai-engine/survival'
import { contentStage } from '@/workers/stage'
import { type DeepSurvInput, type DeepSurvResult, PROFILES } from '../_shared/deepsurv'

/** The 21-point grid of each feature on which the network's risk is mapped. */
const GRID = Array.from({ length: 21 }, (_, k) => -1 + 0.1 * k)

/** Survival curves from linear Cox and a DeepSurv network on data whose risk is an interaction, and the network's risk map. */
export function DeepSurvCurves() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({
    epochs: 300,
    learningRate: 0.01,
    hidden: 16,
    weightDecay: 0.001,
    n: 400,
    seed: 1,
  })
  const input = useMemo(
    (): DeepSurvInput => ({
      n: values.n,
      hidden: values.hidden,
      epochs: values.epochs,
      learningRate: values.learningRate,
      weightDecay: values.weightDecay,
      seed: values.seed,
    }),
    [values.n, values.hidden, values.epochs, values.learningRate, values.weightDecay, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, DeepSurvResult>({
        name: 'training the network',
        module: 'neural-survival-models/deepsurv',
        fn: 'train',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<DeepSurvResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<DeepSurvResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const r = finished ?? last
  const concordance = useMemo(
    () =>
      r
        ? {
            cox: concordanceIndex(r.test.time, r.test.event, r.test.cox).concordance,
            network: concordanceIndex(r.test.time, r.test.event, r.test.network).concordance,
          }
        : undefined,
    [r],
  )
  const colours = useMemo(() => [t.tab0, t.tab1], [t])

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            PROFILES.flatMap((x, k) => {
              const c = r?.curves[k]
              const label = `x = (${x[0]}, ${x[1]})`
              return c
                ? [
                    { name: `${label}: network`, x: r.grid, y: c.network, colour: colours[k], width: 2.5 },
                    {
                      name: `${label}: linear Cox`,
                      x: r.grid,
                      y: c.cox,
                      colour: colours[k],
                      dash: 'dashed' as const,
                      width: 1.5,
                    },
                    { name: `${label}: truth`, x: r.grid, y: c.truth, colour: t.fg, dash: 'dotted' as const, width: 1 },
                  ]
                : []
            }),
          ),
        ],
        {
          figure: fig,
          x: { label: 'time $t$ (years)', limits: [0, 15] },
          y: { label: 'survival $S(t \\mid x)$', limits: [0, 1] },
        },
      ),
    [r, colours, t],
  )

  const buildSurface = useCallback(
    (fig: Figure) => {
      // surface is row-major over x1 (outer) and x2 (inner); heatmap row j is y = x2[j] (row 0 at the bottom).
      // The Cox partial likelihood fixes the log risk only up to a constant, so the network's surface is drawn less its
      // mean; uncentred, an offset of about 5 hid the saddle under one colour.
      const raw = r?.surface ?? []
      const mean = raw.length > 0 ? raw.reduce((a, b) => a + b, 0) / raw.length : 0
      const s = raw.map((v) => v - mean)
      const rows = GRID.map((_, j) => GRID.map((_, i) => s[i * 21 + j] ?? Number.NaN))
      const m = Math.max(0.5, ...s.map(Math.abs))
      return cartesian(
        s.length > 0
          ? [
              heatmap(rows, {
                x: GRID,
                y: GRID,
                ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
                range: [-m, m],
                centre: 0,
                label: 'log risk − mean',
              }),
            ]
          : [],
        {
          figure: fig,
          aspect: 'equal',
          // Keep the square of features and shrink the box beside the colour bar, rather than widen x₂ to ±2.5.
          adjustable: 'box',
          x: { label: '$x_1$', limits: [-1.05, 1.05] },
          y: { label: '$x_2$', limits: [-1.05, 1.05] },
        },
      )
    },
    [r, mode],
  )

  const status =
    job.phase === 'running'
      ? ` (training… ${Math.round(100 * job.progress)}%)`
      : job.phase === 'error'
        ? ` (failed: ${String(job.error)})`
        : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A DeepSurv network on an interaction"
      caption={`${values.n} simulated subjects with two features uniform on $[-1, 1]$ and log hazard ratio $1.5 x_1 x_2$ (Weibull shape 1.5): neither feature has a main effect, so a linear Cox model fits coefficients near zero and predicts nearly the same curve for everyone. A multilayer perceptron with two hidden layers of ${values.hidden} ReLU units, trained by full-batch Adam on the negative Cox partial log-likelihood for ${values.epochs} epochs, recovers the interaction. Left: survival of two subjects from the network (solid, with Breslow's baseline on its scores), linear Cox (dashed) and the truth (dotted). Right: the network's log risk over the feature square, less its mean (the Cox partial likelihood fixes log risk only up to a constant); the true log risk $1.5 x_1 x_2$ is a saddle, positive where $x_1$ and $x_2$ share a sign.${status}`}
      controls={
        <>
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.0005}
            max={0.1}
            step={0.0005}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField
            label="hidden units"
            value={values.hidden}
            onChange={(v) => set({ hidden: v })}
            min={2}
            max={64}
            integer
            ladder={[4, 16, 32]}
          />
          <NumberField
            label="weight decay"
            value={values.weightDecay}
            onChange={(v) => set({ weightDecay: v })}
            min={0}
            max={0.1}
            step={0.0005}
            ladder={[0, 0.001, 0.01]}
          />
          <NumberField
            label="subjects"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={1000}
            integer
            ladder={[200, 400, 800]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: "test Harrell's C: linear Cox / network",
          value: concordance
            ? `${formatNumber(concordance.cox, { digits: 3 })} / ${formatNumber(concordance.network, { digits: 3 })}`
            : '…',
        },
        {
          label: 'final loss per event: training / test',
          value: r
            ? `${formatNumber(r.trainLoss[r.trainLoss.length - 1] ?? 0, { digits: 3 })} / ${formatNumber(r.testLoss[r.testLoss.length - 1] ?? 0, { digits: 3 })}`
            : '…',
        },
        {
          label: 'linear Cox coefficients',
          value: r ? r.coxBeta.map((b) => formatNumber(b, { digits: 2 })).join(', ') : '…',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart className="min-w-0" aspect={420 / 300} build={buildCurves} />
        <ResponsiveChart className="min-w-0" square build={buildSurface} />
      </div>
    </FigureFrame>
  )
}
