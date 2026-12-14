import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figure'
import type { CharCurves } from '../_shared/char-model'
import type { StabilityInput, StabilityResult } from '../_shared/stability-runs'

const last = (v: readonly number[]) => v[v.length - 1] ?? Number.NaN
const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(v, { digits }) : 'diverged')

/** Attention-logit growth and output-logit drift in a toy transformer, with and without the usual remedies. */
export function LogitGrowth() {
  const t = useTokens()
  const { values, set } = useParams({
    steps: 150,
    learningRate: 0.1,
    weightDecay: 0.1,
    zLoss: 0.01,
    softCap: 0,
    seed: 1,
  })
  const input: StabilityInput = useMemo(() => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, StabilityResult>({
        name: 'training the plain and the treated model',
        module: 'training-and-analysis/_shared/stability-runs',
        fn: 'stability',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<StabilityResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const runs = useMemo(
    () =>
      result
        ? [
            { name: 'plain AdamW', curves: result.plain, colour: t.tab3 },
            { name: 'with the remedies', curves: result.treated, colour: t.tab0 },
          ]
        : [],
    [result, t],
  )

  const panel = useCallback(
    (key: 'attentionLogit' | 'logZ' | 'loss', label: string, title: string, log: boolean, limits?: [number, number]) =>
      (fig: Figure) => {
        const ends: PointSet[] = runs
          .filter((r) => r.curves.diverged !== undefined && r.curves.steps.length > 0)
          .map((r): PointSet => ({
            name: 'diverged',
            x: [last(r.curves.steps)],
            y: [last(r.curves[key])],
            colour: t.fg,
            symbol: 'diamond',
            size: 10,
          }))
        const end = Math.max(values.steps, ...runs.map((r) => last(r.curves.steps)).filter(Number.isFinite))
        return cartesian(
          [
            lines(
              runs.map((r) => ({
                name: r.name,
                x: r.curves.steps,
                y: log ? r.curves[key].map((v) => Math.max(v, 0.1)) : r.curves[key],
                colour: r.colour,
                width: 2,
                opacity: stale ? 0.4 : 1,
              })),
            ),
            ...(ends.length > 0 ? [points(ends)] : []),
          ],
          {
            figure: fig,
            title,
            legend: key === 'attentionLogit',
            x: { label: 'step', limits: [0, end] },
            y: { label, ...(log ? { scale: 'log' as const } : {}), ...(limits ? { limits } : {}) },
          },
        )
      },
    [runs, stale, values.steps, t],
  )
  const buildLogits = useMemo(
    () =>
      panel(
        'attentionLogit',
        'largest $|\\mathbf{q} \\cdot \\mathbf{k}| / \\sqrt{d_h}$',
        'attention logits',
        true,
        [1, 1e4],
      ),
    [panel],
  )
  const buildLogZ = useMemo(() => panel('logZ', 'mean $\\log Z$', 'output log normaliser', false, [0, 8]), [panel])
  const buildLoss = useMemo(() => panel('loss', 'nats per character', 'held-out loss', false, [2, 4]), [panel])

  const readout = (c: CharCurves | undefined, key: 'attentionLogit' | 'logZ' | 'loss') =>
    c === undefined ? '…' : c.diverged !== undefined ? `diverged at step ${c.diverged}` : fmt(last(c[key]))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Attention logits grow and log Z drifts; weight decay and z-loss hold them"
      purpose="Raise the learning rate to make the plain run's attention logits grow, and set the remedies of the second run to see which quantity each one holds."
      caption={`The toy model of the schedules figure (one block of width 16, two heads, next-character prediction on nursery rhymes) trained twice in the worker at the same learning rate, after a 10-step warmup, with batches of 8 windows. The plain run uses AdamW ($\\beta_2 = 0.95$) with no weight decay; the second adds decoupled weight decay, a z-loss on the output logits and, if set, a soft cap $c \\tanh(s/c)$ on the attention logits. First panel: the largest attention logit on 32 fixed windows, on a log scale. In the plain run at a high rate it grows by two orders of magnitude, the softmax saturates and the loss stalls; a diamond marks a run whose loss stopped being finite. Weight decay keeps the query and key weights, and with them the logits, bounded. Second panel: the mean log normaliser of the output softmax. The cross-entropy does not constrain it, so in the plain run it settles near 5 and stays there; the z-loss pulls it towards 0. The z-loss coefficient here is 100 times PaLM's $10^{-4}$, because the run is 150 steps rather than hundreds of thousands. Third panel: the held-out loss.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.5}
            log
            ladder={[0.01, 0.03, 0.1, 0.3]}
          />
          <NumberField
            label="steps"
            value={values.steps}
            onChange={(v) => set({ steps: Math.max(20, Math.round(v)) })}
            min={20}
            max={600}
            step={10}
            integer
            ladder={[60, 150, 300]}
          />
          <NumberField
            label="weight decay $\lambda$ (remedies)"
            value={values.weightDecay}
            onChange={(v) => set({ weightDecay: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0, 0.1, 0.3]}
          />
          <NumberField
            label="z-loss coefficient (remedies)"
            value={values.zLoss}
            onChange={(v) => set({ zLoss: v })}
            min={0}
            max={0.1}
            step={0.001}
            ladder={[0, 1e-4, 1e-3, 1e-2]}
          />
          <NumberField
            label="attention soft cap $c$, 0 for none (remedies)"
            value={values.softCap}
            onChange={(v) => set({ softCap: Math.max(0, v) })}
            min={0}
            max={100}
            step={5}
            ladder={[0, 20, 50]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'largest attention logit, plain', value: readout(result?.plain, 'attentionLogit') },
        { label: 'largest attention logit, remedies', value: readout(result?.treated, 'attentionLogit') },
        { label: 'mean log Z, plain', value: readout(result?.plain, 'logZ') },
        { label: 'mean log Z, remedies', value: readout(result?.treated, 'logZ') },
        { label: 'held-out loss, plain', value: readout(result?.plain, 'loss') },
        { label: 'held-out loss, remedies', value: readout(result?.treated, 'loss') },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildLogits} />
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildLogZ} />
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
