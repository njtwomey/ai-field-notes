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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure-hooks'
import type { WorldModelInput, WorldModelResult } from '../_shared/world-model.stage'

const MAX_HORIZON = 60
const DT = 0.05

/**
 * A learned one-step pendulum model rolled out on its own predictions: one imagined trajectory per ensemble member
 * beside the true one, and the angle error against the number of imagined steps.
 */
export function ImaginedRollouts() {
  const t = useTokens()
  const { values, set } = useParams({ transitions: 1000, steps: 1000, members: 3, seed: 1, horizon: 15 })
  const { transitions, steps, members, seed, horizon } = values
  const job = useJob<WorldModelResult>({
    inputs: [transitions, steps, members, seed],
    stages: [
      contentStage<undefined, WorldModelResult>({
        name: 'training the models',
        module: 'model-based-and-offline/_shared/world-model',
        fn: 'worldModelStudy',
        input: (): WorldModelInput => ({ transitions, steps, members, seed }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const time = useMemo(() => (result ? result.k.map((k) => k * DT) : []), [result])
  const colours = [t.tab1, t.tab2, t.tab3, t.tab4, t.tab5]
  const range = useMemo((): [number, number] => {
    if (!result) return [-4, 4]
    const lo = Math.min(...result.truth)
    const hi = Math.max(...result.truth)
    return [Math.floor(lo - 1.5), Math.ceil(hi + 1.5)]
  }, [result])

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                { name: 'true pendulum', x: time, y: result.truth, colour: t.fg, width: 2 },
                ...result.imagined.map((path, m) => ({
                  name: `imagined, model ${m + 1}`,
                  x: time,
                  y: path,
                  colour: colours[m % colours.length]!,
                  width: 1,
                })),
                {
                  name: 'horizon $H$',
                  x: [horizon * DT, horizon * DT],
                  y: range,
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'one held-out rollout under random torques',
          x: { label: 'time (s)', limits: [0, MAX_HORIZON * DT] },
          y: { label: 'angle $\\theta$ (rad)', limits: range },
        },
      ),
    [result, time, horizon, range, colours, t],
  )

  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines(
                result.error.map((e, m) => ({
                  name: `model ${m + 1}`,
                  x: result.k.slice(1),
                  y: e.slice(1),
                  colour: colours[m % colours.length]!,
                  width: 1.5,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'mean angle error over held-out rollouts',
          x: { label: 'imagined steps $k$', limits: [1, MAX_HORIZON] },
          y: { label: '$|\\hat{\\theta} - \\theta|$ (rad)', scale: 'log', limits: [1e-4, 4] },
        },
      ),
    [result, colours],
  )

  const errAt = (k: number) =>
    result ? formatNumber(result.error.reduce((acc, e) => acc + (e[k] ?? 0), 0) / result.error.length) : '…'
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `failed: ${String(job.error)}`
        : 'ready'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Imagined rollouts of a learned pendulum model"
      caption="A one-step dynamics model of the pendulum (gymnasium's Pendulum: angle $\theta$, angular velocity $\omega$, torque in [−2, 2], 0.05 s per step) is a tanh network with two hidden layers of 32 units. It maps $(\cos\theta, \sin\theta, \omega)$ and the torque to the change in $(\theta, \omega)$ and is fitted with Adam to transitions collected under random torques from random starts. Each ensemble member has its own initialisation and minibatch order. Each model is then rolled out on its own predictions from 12 held-out starts under held-out random torques, as an agent imagines. Left: one such rollout, the true angle and each model's imagined angle. Right: the mean absolute angle error against the number of imagined steps, on a log scale. The one-step error is small; it compounds with every step, and the members disagree more the further they imagine. Drag the vertical line on the right to set the imagination horizon $H$; Dreamer imagines 15 steps ahead."
      controls={
        <>
          <NumberField
            label="training transitions"
            value={transitions}
            onChange={(v) => set({ transitions: v })}
            min={100}
            max={5000}
            step={1}
            integer
            ladder={[200, 1000, 3000]}
          />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={3000}
            step={1}
            integer
            ladder={[300, 1000, 2000]}
          />
          <NumberField
            label="ensemble members"
            value={members}
            onChange={(v) => set({ members: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'mean angle error after 1 step', value: errAt(1) },
        { label: `mean angle error after $H = ${horizon}$ steps`, value: errAt(horizon) },
        { label: `mean angle error after ${MAX_HORIZON} steps`, value: errAt(MAX_HORIZON) },
        {
          label: 'final one-step training loss',
          value: result ? result.loss.map((l) => formatNumber(l)).join(', ') : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildPaths} />
        <ResponsiveChart
          aspect={1.2}
          build={buildError}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="x"
              value={horizon}
              onChange={(x) => set({ horizon: Math.min(MAX_HORIZON, Math.max(1, Math.round(x))) })}
              min={1}
              max={MAX_HORIZON}
              step={1}
              label="imagination horizon $H$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
