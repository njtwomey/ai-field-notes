import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { foldIn, Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import {
  CONTEXT_SIZES,
  MAX_CONTEXT,
  meanLogLikelihood,
  networks,
  NOISE,
  predictGp,
  predictNeuralProcess,
  sampleGpTask,
  type Task,
  X_RANGE,
} from '../_shared/neural-process'
import type { NpResult } from '../_shared/neural-process.stage'
import { fromPlain } from '../_shared/sine-meta'

const GRID = toFlat(linspace(X_RANGE[0], X_RANGE[1], 81))
const Y_LIMITS: [number, number] = [-3, 3]

/** The last defined value, kept on screen while the next one is computed. */
function useLast<R>(value: R | undefined): R | undefined {
  const [held, setHeld] = useState(value)
  useEffect(() => {
    if (value !== undefined) setHeld(value)
  }, [value])
  return value ?? held
}

/** A hidden function drawn from the GP prior on the grid, and MAX_CONTEXT noisy observations of it. */
function hiddenTask(draw: number): { truth: number[]; context: Task } {
  const key = keyFromPath(draw, 5)
  const [lo, hi] = X_RANGE
  const xs = toFlat(new Generator(foldIn(key, 1)).uniform([MAX_CONTEXT])).map((u) => lo + 0.1 + (hi - lo - 0.2) * u)
  const joint = sampleGpTask(foldIn(key, 2), 0, [...GRID, ...xs], 0)
  const e = toFlat(new Generator(foldIn(key, 3)).normal([MAX_CONTEXT]))
  return {
    truth: joint.y.slice(0, GRID.length),
    context: { x: xs, y: joint.y.slice(GRID.length).map((v, i) => v + NOISE * (e[i] ?? 0)) },
  }
}

/**
 * A conditional neural process meta-trained on functions drawn from a Gaussian process (in the worker,
 * neural-process.stage.ts) predicts a new function from a few context points in one forward pass, beside the exact
 * GP posterior, which is the Bayes-optimal answer for that task distribution.
 */
export function NeuralProcess() {
  const t = useTokens()
  const { values, set } = useParams({ n: 4, steps: 1000, draw: 1 })
  const { n, steps, draw } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, NpResult>({
        name: 'meta-training the neural process',
        module: 'multi-task-and-meta-learning/_shared/neural-process',
        fn: 'npRun',
        input: () => ({ steps, seed: 1 }),
      }),
    ],
    [steps],
  )
  const job = useJob<NpResult>({ stages, inputs: [stages] })
  const result = useLast(job.phase === 'done' ? job.result : undefined)
  const nets = useMemo(() => networks(1), [])
  const params = useMemo(
    () =>
      result ? { encoder: fromPlain(result.params.encoder), decoder: fromPlain(result.params.decoder) } : undefined,
    [result],
  )

  const task = useMemo(() => hiddenTask(draw), [draw])
  const initial = useMemo(
    () => task.context.x.slice(0, n).map((x, i) => [x, task.context.y[i] ?? 0] as [number, number]),
    [task, n],
  )
  const [context, setContext] = useState<[number, number][]>(initial)
  useEffect(() => setContext(initial), [initial])
  const ctx = useMemo(() => ({ x: context.map((p) => p[0]), y: context.map((p) => p[1]) }), [context])

  const gp = useMemo(() => predictGp(ctx, GRID), [ctx])
  const cnp = useMemo(() => (params ? predictNeuralProcess(nets, params, ctx, GRID) : undefined), [nets, params, ctx])
  const fit = {
    gp: meanLogLikelihood(gp, task.truth),
    cnp: cnp ? meanLogLikelihood(cnp, task.truth) : NaN,
  }

  const clip = (v: number) => Math.min(Y_LIMITS[1], Math.max(Y_LIMITS[0], v))
  const buildTask = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'GP posterior, ±2 sd',
              x: GRID,
              lower: gp.mean.map((m, i) => clip(m - 2 * (gp.sd[i] ?? 0))),
              upper: gp.mean.map((m, i) => clip(m + 2 * (gp.sd[i] ?? 0))),
              colour: t.tab1,
              opacity: 0.18,
            },
            ...(cnp
              ? [
                  {
                    name: 'neural process, ±2 sd',
                    x: GRID,
                    lower: cnp.mean.map((m, i) => clip(m - 2 * (cnp.sd[i] ?? 0))),
                    upper: cnp.mean.map((m, i) => clip(m + 2 * (cnp.sd[i] ?? 0))),
                    colour: t.tab0,
                    opacity: 0.18,
                  },
                ]
              : []),
          ]),
          lines([
            { name: 'hidden function', x: GRID, y: task.truth, colour: t.muted, width: 2, dash: 'dashed' as const },
            { name: 'GP posterior mean', x: GRID, y: gp.mean, colour: t.tab1, width: 2 },
            { name: 'neural process mean', x: cnp ? GRID : [], y: cnp ? cnp.mean : [], colour: t.tab0, width: 2 },
          ]),
          points([{ name: 'context points', x: ctx.x, y: ctx.y, colour: t.fg, size: 7 }]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: [X_RANGE[0], X_RANGE[1]] },
          y: { label: '$y$', limits: Y_LIMITS },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [gp, cnp, ctx, task, t],
  )

  const buildScore = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'prior (no context)',
              x: result ? [1, MAX_CONTEXT] : [],
              y: result ? [result.ll.prior, result.ll.prior] : [],
              colour: t.muted,
              width: 2,
              dash: 'dashed' as const,
            },
            {
              name: 'exact GP posterior',
              x: result ? CONTEXT_SIZES : [],
              y: result ? result.ll.gp : [],
              colour: t.tab1,
              width: 2,
            },
            {
              name: 'neural process',
              x: result ? CONTEXT_SIZES : [],
              y: result ? result.ll.cnp : [],
              colour: t.tab0,
              width: 2,
            },
          ]),
          ...(result
            ? [
                points([
                  { x: CONTEXT_SIZES, y: result.ll.gp, colour: t.tab1, size: 5 },
                  { x: CONTEXT_SIZES, y: result.ll.cnp, colour: t.tab0, size: 5 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'context points', limits: [1, MAX_CONTEXT] },
          y: { label: 'held-out log-likelihood per point', limits: [-1.6, 1.6] },
        },
      ),
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A neural process against the exact posterior"
      caption="Tasks are functions drawn from a Gaussian process (RBF kernel, length scale 1, noise standard deviation 0.05). A conditional neural process is meta-trained on thousands of them (in the worker, a few seconds): an encoder embeds each context point, the embeddings are averaged, and a decoder maps the average and a query $x$ to a predictive mean and standard deviation. Left: one new function (dashed grey) and its context points (green dots; drag them); the GP posterior (orange, mean and ±2 sd band) is the exact Bayesian answer under the true task prior, the neural process (blue) an amortised approximation computed in one forward pass. Right: log-likelihood of held-out points per point, averaged over 30 new tasks, against the number of context points, in the same colours, with the prior alone as a dashed grey line. The neural process uses its context but stays well short of the posterior; more meta-training closes part of the gap."
      controls={
        <>
          <NumberField
            label="context points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={MAX_CONTEXT}
            step={1}
            integer
          />
          <NumberField
            label="meta-training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={5000}
            step={100}
            integer
            ladder={[500, 1000, 3000]}
          />
          <NumberField
            label="task draw"
            value={draw}
            onChange={(v) => set({ draw: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'log-likelihood of the hidden function, GP', value: formatNumber(fit.gp) },
        {
          label: 'log-likelihood of the hidden function, neural process',
          value: cnp ? formatNumber(fit.cnp) : job.phase === 'running' ? 'training…' : '—',
        },
        {
          label: 'final training loss',
          value: result ? formatNumber(result.loss[result.loss.length - 1] ?? NaN) : '—',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          narrowAspect={1.2}
          build={buildTask}
          overlay={
            <DraggablePoints
              points={context}
              constrain={inBox([X_RANGE[0] + 0.05, X_RANGE[1] - 0.05], [Y_LIMITS[0] + 0.2, Y_LIMITS[1] - 0.2])}
              colour={t.tab2}
              labels={context.map((_, i) => `context point ${i + 1}`)}
              onChange={(pts) => setContext(pts.map((p) => [p[0], p[1]]))}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildScore} />
      </div>
    </FigureFrame>
  )
}
