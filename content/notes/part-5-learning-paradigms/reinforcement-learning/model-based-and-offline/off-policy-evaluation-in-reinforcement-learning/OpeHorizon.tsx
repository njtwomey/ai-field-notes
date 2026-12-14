import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  SeedInput,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure-hooks'
import type { DrModel, Estimator, OpeHorizonInput, OpeHorizonResult } from '../_shared/ope-horizon.stage'

const HORIZON = 30
const NAMES: Record<Estimator, string> = {
  is: 'trajectory IS',
  pdis: 'per-decision IS',
  wis: 'per-decision weighted IS',
  dr: 'doubly robust',
  fqe: 'fitted Q evaluation',
}
const ORDER: readonly Estimator[] = ['is', 'pdis', 'wis', 'dr', 'fqe']

/**
 * The error of off-policy estimators against the horizon on a five-state chain: root mean squared error over many
 * logged datasets for trajectory, per-decision and weighted importance sampling, the doubly robust estimator and fitted
 * Q evaluation, with a draggable horizon for the readouts.
 */
export function OpeHorizon() {
  const t = useTokens()
  const { values, set } = useParams({ p: 0.8, n: 50, repeats: 200, model: 'fitted' as DrModel, seed: 1, T: 20 })
  const { p, n, repeats, model, seed, T } = values
  const job = useJob<OpeHorizonResult>({
    inputs: [p, n, repeats, model, seed],
    stages: [
      contentStage<undefined, OpeHorizonResult>({
        name: 'simulating logged datasets',
        module: 'model-based-and-offline/_shared/ope-horizon',
        fn: 'opeHorizonStudy',
        input: (): OpeHorizonInput => ({ p, n, repeats, model, seed }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const colours: Record<Estimator, string> = { is: t.tab0, pdis: t.tab1, wis: t.tab2, dr: t.tab3, fqe: t.tab4 }
  // Fitted Q evaluation with the exact action values is the truth itself: no error to draw.
  const shown = useMemo(
    () => (result && result.input.model === 'exact' ? ORDER.filter((e) => e !== 'fqe') : ORDER),
    [result],
  )
  const limits = useMemo((): [number, number] => {
    if (!result) return [1e-3, 100]
    const all = [...shown.flatMap((e) => result.rmse[e]), ...result.truth].filter((v) => v > 0)
    return [Math.min(...all) / 1.5, Math.max(...all) * 1.5]
  }, [result, shown])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines(
                shown.map((e) => {
                  const keep = result.T.map((_, i) => i).filter((i) => (result.rmse[e][i] ?? 0) > 0)
                  return {
                    name: NAMES[e],
                    x: keep.map((i) => result.T[i] ?? 0),
                    y: keep.map((i) => result.rmse[e][i] ?? 0),
                    colour: colours[e],
                    width: 1.8,
                  }
                }),
              ),
              lines([
                {
                  name: 'true value',
                  x: result.T,
                  y: result.truth,
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'error of each estimator over the logged datasets',
          x: { label: 'horizon $T$ (steps)', limits: [1, HORIZON] },
          y: { label: 'root mean squared error', scale: 'log', limits },
        },
      ),
    [result, shown, colours, limits, t],
  )

  const at = Math.min(HORIZON, Math.max(1, T)) - 1
  const status =
    job.phase === 'running'
      ? `simulating… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `failed: ${String(job.error)}`
        : 'ready'
  const second = 2 * (p * p + (1 - p) * (1 - p))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Off-policy estimators against the horizon"
      caption="A five-state chain: from the middle-right state 3, action 1 moves right and action 0 moves left, each slipping the other way with probability 0.2, and every arrival at the right end (state 4) pays 1. The behaviour policy logs trajectories of 30 steps, choosing each action with probability 0.5. The evaluation policy chooses action 1 with probability $p$. For every horizon $T$, each estimator uses the first $T$ steps of each of the $n$ logged trajectories, and its root mean squared error is measured against the exact value over many independent datasets (log scale). Trajectory importance sampling weights the whole return by the product of $T$ ratios. The per-decision estimator weights each reward only by the ratios before it, and its weighted form divides by the sum of those weights. The doubly robust estimator subtracts an action-value model fitted by fitted Q evaluation on the same data, or uses the exact action values. The dashed line is the true value, for scale. Drag the vertical line to read the errors at another horizon. With $p = 0.8$ each ratio has second moment 1.36, so the variance of the trajectory weight grows like $1.36^T$."
      controls={
        <>
          <NumberField
            label="evaluation policy: P(action 1) = $p$"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0.5}
            max={0.95}
            step={0.01}
            ladder={[0.6, 0.8, 0.95]}
          />
          <NumberField
            label="trajectories per dataset $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={500}
            step={1}
            integer
            ladder={[20, 50, 200]}
          />
          <NumberField
            label="datasets"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={20}
            max={1000}
            step={1}
            integer
            ladder={[50, 200, 500]}
          />
          <Select
            label="doubly robust model"
            value={model}
            options={[
              { value: 'fitted', label: 'fitted Q evaluation' },
              { value: 'exact', label: 'exact action values' },
            ]}
            onChange={(v) => set({ model: v as DrModel })}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'second moment of one ratio', value: formatNumber(second) },
        { label: `true value at $T = ${at + 1}$`, value: result ? formatNumber(result.truth[at] ?? 0) : '…' },
        ...shown.map((e) => ({
          label: `${NAMES[e]}: error, bias at $T = ${at + 1}$`,
          value: result ? `${formatNumber(result.rmse[e][at] ?? 0)}, ${formatNumber(result.bias[e][at] ?? 0)}` : '…',
        })),
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab5}
            axis="x"
            value={at + 1}
            onChange={(x) => set({ T: Math.min(HORIZON, Math.max(1, Math.round(x))) })}
            min={1}
            max={HORIZON}
            step={1}
            label="horizon for the readouts"
          />
        }
      />
    </FigureFrame>
  )
}
