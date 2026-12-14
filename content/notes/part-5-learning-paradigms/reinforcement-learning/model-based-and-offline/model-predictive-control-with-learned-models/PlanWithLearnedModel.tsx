import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SeedInput,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure-hooks'
import type { DataStart, LearnedMpcInput, LearnedMpcResult } from '../_shared/learned-mpc.stage'

const STEPS = 100
const DT = 0.05
const abs = (xs: readonly number[]) => xs.map((v) => Math.abs(v))
/** The first step from which the pendulum stays within 0.3 rad of upright, or -1. */
const settled = (angles: readonly number[]) => {
  let first = -1
  angles.forEach((a, i) => {
    if (Math.abs(a) >= 0.3) first = -1
    else if (first < 0) first = i
  })
  return first
}

/**
 * Pendulum swing-up by model-predictive control with the cross-entropy method, planning in the exact model and in a
 * learned one; a player steps through the learned controller's decisions, each with its plan as the learned model
 * predicts it and as it would happen on the true pendulum.
 */
export function PlanWithLearnedModel() {
  const t = useTokens()
  const { values, set } = useParams({
    transitions: 300,
    start: 'hanging' as DataStart,
    steps: 400,
    members: 2,
    horizon: 15,
    seed: 1,
  })
  const { transitions, start, steps, members, horizon, seed } = values
  const job = useJob<LearnedMpcResult>({
    inputs: [transitions, start, steps, members, horizon, seed],
    stages: [
      contentStage<undefined, LearnedMpcResult>({
        name: 'learning the model and planning',
        module: 'model-based-and-offline/_shared/learned-mpc',
        fn: 'learnedMpcStudy',
        input: (): LearnedMpcInput => ({ transitions, steps, members, horizon, start, seed }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const walk = usePlayback(STEPS, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const k = Math.min(walk.frame, STEPS - 1)
  const time = useMemo(() => Array.from({ length: STEPS + 1 }, (_, i) => i * DT), [])

  const buildRun = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                { name: 'MPC in the exact model', x: time, y: abs(result.exact), colour: t.fg, width: 1.5 },
                { name: 'MPC in the learned model', x: time, y: abs(result.learned), colour: t.tab0, width: 2 },
                {
                  name: 'current decision',
                  x: [k * DT, k * DT],
                  y: [0, Math.PI],
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'swing-up from hanging',
          x: { label: 'time (s)', limits: [0, STEPS * DT] },
          y: { label: 'distance from upright $|\\theta|$ (rad)', limits: [0, Math.PI] },
        },
      ),
    [result, time, k, t],
  )

  const buildPlan = useCallback(
    (fig: Figure) => {
      const imagined = result?.imagined[k] ?? []
      const actual = result?.actual[k] ?? []
      const x = imagined.map((_, j) => (k + j) * DT)
      return cartesian(
        result && imagined.length > 0
          ? [
              lines([
                { name: 'the plan on the true pendulum', x, y: abs(actual), colour: t.fg, width: 1.5 },
                {
                  name: 'the plan as the learned model predicts it',
                  x,
                  y: abs(imagined),
                  colour: t.tab0,
                  dash: 'dashed',
                  width: 2,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: `plan made at t = ${formatNumber(k * DT)} s`,
          x: { label: 'time (s)', limits: [k * DT, (k + (result?.input.horizon ?? 15)) * DT] },
          y: { label: 'distance from upright $|\\theta|$ (rad)', limits: [0, Math.PI] },
        },
      )
    },
    [result, k, t],
  )

  const status =
    job.phase === 'running'
      ? `working… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `failed: ${String(job.error)}`
        : 'ready'
  const upright = (angles: readonly number[] | undefined) => {
    if (!angles) return '…'
    const i = settled(angles)
    return i < 0 ? 'never' : `${formatNumber(i * DT)} s`
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Model-predictive control with a learned pendulum model"
      caption="Gymnasium's pendulum (angle $\theta$ with 0 upright, angular velocity $\omega$, torque in [−2, 2], 0.05 s per step) starts hanging at rest and must swing up within 5 s; the torque is too weak to lift it directly. At every step, the cross-entropy method (omai mpcAgent: 32 candidate torque sequences per iteration, 3 iterations, the best 3 refit as the new Gaussian) plans over the horizon, the first torque is applied and the rest of the plan warm-starts the next step. The cost is the pendulum's own, $\theta^2 + 0.1\omega^2 + 0.001u^2$ per step, with $u$ the torque. The learned model is an ensemble of tanh networks, each mapping $(\cos\theta, \sin\theta, \omega)$ and the torque to the change of $(\theta, \omega)$, fitted with Adam to transitions under random torques; the planner uses the mean of the members' predictions. Its data start either anywhere on the circle or within 0.4 rad of hanging, where random torques never reach the top. Left: the swing-up with the exact model and with the learned one. Right: at the decision the player has reached, the learned controller's plan as its model predicts it (dashed) and as the same torques would actually move the pendulum. Even when the prediction drifts by most of a radian, replanning at every step corrects it; with too few transitions it does not, and the pendulum never settles upright."
      controls={
        <>
          <NumberField
            label="training transitions"
            value={transitions}
            onChange={(v) => set({ transitions: v })}
            min={10}
            max={3000}
            step={1}
            integer
            ladder={[30, 300, 1000]}
          />
          <Select
            label="data episodes start"
            value={start}
            options={[
              { value: 'hanging', label: 'near hanging' },
              { value: 'anywhere', label: 'anywhere' },
            ]}
            onChange={(v) => set({ start: v as DataStart })}
          />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={2000}
            step={1}
            integer
            ladder={[200, 400, 1000]}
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
          <NumberField
            label="planning horizon (steps)"
            value={horizon}
            onChange={(v) => set({ horizon: v })}
            min={3}
            max={30}
            step={1}
            integer
            ladder={[8, 15, 25]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `decision ${i}, t = ${formatNumber(i * DT)} s`} />
          </div>
        </>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'return with the exact model', value: result ? formatNumber(result.exactReturn) : '…' },
        { label: 'return with the learned model', value: result ? formatNumber(result.learnedReturn) : '…' },
        { label: 'upright from (exact, learned)', value: `${upright(result?.exact)}, ${upright(result?.learned)}` },
        {
          label: 'this plan: return predicted, obtained',
          value: result
            ? `${formatNumber(result.predictedReturn[k] ?? 0)}, ${formatNumber(result.actualReturn[k] ?? 0)}`
            : '…',
        },
        {
          label: 'final one-step training loss',
          value: result ? result.loss.map((l) => formatNumber(l)).join(', ') : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildRun} />
        <ResponsiveChart aspect={1.2} build={buildPlan} />
      </div>
    </FigureFrame>
  )
}
