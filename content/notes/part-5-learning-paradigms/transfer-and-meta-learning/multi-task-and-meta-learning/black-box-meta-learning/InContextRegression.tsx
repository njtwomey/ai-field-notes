import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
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
import type { Learner } from '../_shared/in-context-regression'
import type { InContextResult } from '../_shared/in-context-regression.stage'

const MAX = 20
const MIN_TRAINED = 4
const NS = Array.from({ length: MAX }, (_, i) => i + 1)
const FLOOR = 0.003
const CEIL = 30
const LEARNERS: { id: Learner; label: string }[] = [
  { id: 'transformer', label: 'linear-attention transformer (in context)' },
  { id: 'one-step', label: 'one gradient step' },
  { id: 'least-squares', label: 'least squares' },
  { id: 'ridge', label: 'ridge, $\\lambda = \\sigma^2$ (Bayes-optimal)' },
]

/** The last defined value, kept on screen while the next one is computed. */
function useLast<R>(value: R | undefined): R | undefined {
  const [held, setHeld] = useState(value)
  useEffect(() => {
    if (value !== undefined) setHeld(value)
  }, [value])
  return value ?? held
}

const clamp = (v: number) => Math.min(CEIL, Math.max(FLOOR, v))

/**
 * A stack of linear self-attention layers trained on random linear-regression prompts predicts a query from the
 * context examples alone, beside least squares, ridge and one gradient step on the same prompts (computed in the
 * worker, in-context-regression.stage.ts).
 */
export function InContextRegression() {
  const t = useTokens()
  const { values, set } = useParams({ layers: 1, sigma: 0.1, steps: 2000, n: 10 })
  const { layers, sigma, steps, n } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, InContextResult>({
        name: 'training on regression prompts',
        module: 'multi-task-and-meta-learning/_shared/in-context-regression',
        fn: 'inContextRun',
        input: () => ({ layers, sigma, steps, seed: 1 }),
      }),
    ],
    [layers, sigma, steps],
  )
  const job = useJob<InContextResult>({ stages, inputs: [stages] })
  const result = useLast(job.phase === 'done' ? job.result : undefined)
  const colours: Record<Learner, string> = {
    transformer: t.fg,
    'one-step': t.tab2,
    'least-squares': t.tab0,
    ridge: t.tab1,
  }

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'context lengths seen in training',
              x: [MIN_TRAINED, MAX],
              lower: [FLOOR, FLOOR],
              upper: [CEIL, CEIL],
              colour: t.muted,
              opacity: 0.12,
            },
          ]),
          lines(
            LEARNERS.map(({ id, label }) => ({
              name: label,
              x: result ? NS : [],
              y: result ? result.curves[id].map(clamp) : [],
              colour: colours[id],
              width: id === 'transformer' ? 3 : 2,
              ...(id === 'one-step' ? { dash: 'dashed' as const } : {}),
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'context examples $n$', limits: [1, MAX] },
          y: { label: 'query mean squared error', scale: 'log', limits: [FLOOR, CEIL] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning linear regression in context"
      caption="Each prompt is a fresh task: weights $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_3)$, inputs $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_3)$, targets $\mathbf{w}^\top \mathbf{x}$ plus noise of standard deviation $\sigma$. A stack of linear self-attention layers (ink) reads $n$ context pairs $(\mathbf{x}, y)$ and a query $\mathbf{x}$ and outputs a prediction; its weights were trained across thousands of such prompts with 4 to 20 examples (shaded grey) and are fixed when it is scored. It is compared with least squares (blue), ridge regression with $\lambda = \sigma^2$ (orange), and one gradient step from zero (dashed green), all fitted to the same context. One layer behaves like one gradient step; a second layer does better. Outside the trained lengths the learned rule breaks down. Least squares has its peak at $n = 3$, where it interpolates. Drag the line to read the errors at one $n$."
      controls={
        <>
          <NumberField
            label="attention layers"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={3}
            step={1}
            integer
          />
          <NumberField
            label="noise $\sigma$"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={4000}
            step={100}
            integer
            ladder={[500, 1000, 2000, 4000]}
          />
        </>
      }
      readouts={[
        ...LEARNERS.map(({ id, label }) => ({
          label: `MSE at n = ${n}, ${label}`,
          value: result ? formatNumber(result.curves[id][n - 1] ?? NaN) : job.phase === 'running' ? 'training…' : '—',
        })),
        {
          label: 'final training loss',
          value: result ? formatNumber(result.loss[result.loss.length - 1] ?? NaN) : '—',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={n}
            onChange={(v) => set({ n: Math.round(v) })}
            min={1}
            max={MAX}
            step={1}
            label="$n$"
          />
        }
      />
    </FigureFrame>
  )
}
