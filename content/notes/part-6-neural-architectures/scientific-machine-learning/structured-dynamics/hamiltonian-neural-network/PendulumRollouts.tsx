import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  SeedInput,
  useJob,
  useParams,
  useTokens,
  useSettled,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { clamp, snap, useLastResult } from '../_shared/figure-helpers'
import { pendulumEnergy } from '../_shared/mechanics'
import type {
  PendulumModels,
  PendulumRollout,
  PendulumRolloutInput,
  PendulumSolver,
  PendulumTrainInput,
} from './hamiltonian.stage'

const SOLVERS: { value: PendulumSolver; label: string }[] = [
  { value: 'Euler', label: 'explicit Euler (order 1)' },
  { value: 'RK4', label: 'Runge-Kutta 4 (order 4)' },
  { value: 'ImplicitMidpoint', label: 'implicit midpoint (symplectic)' },
]
const Q_BOX: [number, number] = [-2, 2]
const P_BOX: [number, number] = [-1.6, 1.6]

/**
 * A plain neural ODE and a Hamiltonian neural network fitted to the same noisy pendulum observations, rolled out
 * from a draggable start with a chosen fixed-step solver, against the true pendulum: the phase portrait and the true
 * energy along each trajectory.
 */
export function PendulumRollouts() {
  const t = useTokens()
  const { values, set } = useParams({
    noise: 0.1,
    steps: 300,
    rate: 0.01,
    seed: 1,
    solver: 'RK4' as PendulumSolver,
    dt: 0.1,
    horizon: 40,
    q0: 1.2,
    p0: 0,
  })
  const { noise, steps, rate, seed, solver, dt, horizon, q0, p0 } = values

  const train = useJob<PendulumModels>({
    inputs: [noise, steps, rate, seed],
    stages: [
      contentStage<undefined, PendulumModels>({
        name: 'training both models',
        module: 'hamiltonian-neural-network/hamiltonian',
        fn: 'trainPendulumModels',
        input: (): PendulumTrainInput => ({ noise, steps, rate, seed }),
      }),
    ],
  })
  const models = useLastResult(train.phase === 'done' ? train.result : undefined)

  const start = useSettled<[number, number]>(useMemo(() => [q0, p0], [q0, p0]))
  const roll = useJob<PendulumRollout>({
    inputs: [models, start, solver, dt, horizon],
    stages: models
      ? [
          contentStage<undefined, PendulumRollout>({
            name: 'rolling out',
            module: 'hamiltonian-neural-network/hamiltonian',
            fn: 'rolloutPendulum',
            input: (): PendulumRolloutInput => ({
              seed: models.input.seed,
              baseline: models.baseline,
              hnn: models.hnn,
              start,
              solver,
              dt,
              horizon,
            }),
          }),
        ]
      : [],
  })
  const rollout = useLastResult(roll.phase === 'done' ? roll.result : undefined)
  const stale =
    rollout === undefined ||
    train.phase === 'running' ||
    rollout.input.start[0] !== q0 ||
    rollout.input.start[1] !== p0 ||
    rollout.input.solver !== solver ||
    rollout.input.dt !== dt ||
    rollout.input.horizon !== horizon
  const fade = stale ? 0.35 : 1

  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(models
            ? [points([{ name: 'training states', x: models.q, y: models.p, colour: t.muted, size: 3, opacity: 0.7 }])]
            : []),
          ...(rollout
            ? [
                lines([
                  {
                    name: 'true pendulum',
                    x: rollout.truth.q,
                    y: rollout.truth.p,
                    colour: t.fg,
                    dash: 'dashed',
                    width: 1.5,
                  },
                  {
                    name: 'neural ODE',
                    x: rollout.baseline.q,
                    y: rollout.baseline.p,
                    colour: t.tab1,
                    width: 1.2,
                    opacity: fade,
                  },
                  {
                    name: 'Hamiltonian network',
                    x: rollout.hnn.q,
                    y: rollout.hnn.p,
                    colour: t.tab0,
                    width: 1.2,
                    opacity: fade,
                  },
                ]),
              ]
            : []),
          points([{ x: [q0], y: [p0], colour: t.fg, symbol: 'none', labels: ['start'], labelOffset: [8, -12] }]),
        ],
        {
          figure: fig,
          title: 'phase portrait',
          x: { label: 'angle $q$', limits: [-3.2, 3.2] },
          y: { label: 'momentum $p$', limits: [-2.6, 2.6] },
        },
      ),
    [models, rollout, q0, p0, fade, t],
  )

  const buildEnergy = useCallback(
    (fig: Figure) =>
      cartesian(
        rollout
          ? [
              lines([
                {
                  name: 'true pendulum',
                  x: rollout.times,
                  y: rollout.truth.energy,
                  colour: t.fg,
                  dash: 'dashed',
                  width: 1.5,
                },
                { name: 'neural ODE', x: rollout.times, y: rollout.baseline.energy, colour: t.tab1, opacity: fade },
                { name: 'Hamiltonian network', x: rollout.times, y: rollout.hnn.energy, colour: t.tab0, opacity: fade },
                {
                  name: 'learned energy $H_\\theta$ (shifted)',
                  x: rollout.times,
                  y: rollout.learnedEnergy,
                  colour: t.tab0,
                  dash: 'dotted',
                  opacity: fade,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'true energy $H(q, p)$ along each trajectory',
          x: { label: 'time $t$', limits: [0, horizon] },
          y: { label: 'energy', limits: [0, 3.5] },
        },
      ),
    [rollout, horizon, fade, t],
  )

  const last = (xs: readonly number[] | undefined) => {
    const v = xs?.[xs.length - 1]
    return v === undefined || !Number.isFinite(v) ? 'left the plot' : formatNumber(v)
  }
  const status =
    train.phase === 'running'
      ? `training… ${Math.round(100 * train.progress)}%`
      : train.phase === 'error'
        ? `failed: ${String(train.error)}`
        : roll.phase === 'running'
          ? 'rolling out…'
          : 'ready'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Energy drift: a neural ODE against a Hamiltonian network"
      caption={`Both models are trained with Adam on the same 200 noisy observations of the pendulum $H(q, p) = p^2/2 + 1 - \\cos q$ (grey dots): 20 swings started at the bottom with energies between 0.2 and 1.4, each seen 10 times 0.6 apart, with Gaussian noise of standard deviation $\\sigma$ on every state and time derivative. The neural ODE is a tanh network with two hidden layers of 32 units mapping $(q, p)$ to $(dq/dt, dp/dt)$; the Hamiltonian network is the same network with one output, $H_\\theta(q, p)$, whose field is $(\\partial H_\\theta/\\partial p, -\\partial H_\\theta/\\partial q)$. Each is rolled out from the start point with the chosen fixed-step solver and step $h$; the true pendulum (dashed) is solved to 10 digits. Right: the true energy along each rollout, and the network's own energy $H_\\theta$ along its rollout (dotted, shifted to agree at $t = 0$). Drag the start point in the phase portrait; a start outside the band of training energies asks both models to extrapolate.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="observation noise $\sigma$"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.3}
              step={0.01}
            />
            <NumberField
              label="Adam steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={2000}
              step={1}
              integer
              ladder={[100, 300, 1000]}
            />
            <NumberField
              label="learning rate"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={0.0005}
              max={0.1}
              ladder={[0.003, 0.01, 0.03]}
            />
            <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <Select label="solver" value={solver} options={SOLVERS} onChange={(v) => set({ solver: v })} />
            <NumberField
              label="step $h$"
              value={dt}
              onChange={(v) => set({ dt: v })}
              min={0.02}
              max={0.5}
              step={0.01}
              ladder={[0.05, 0.1, 0.2]}
            />
            <NumberField
              label="horizon $T$"
              value={horizon}
              onChange={(v) => set({ horizon: v })}
              min={5}
              max={100}
              step={1}
              ladder={[20, 40, 80]}
            />
          </div>
        </div>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'start energy $H(q_0, p_0)$', value: formatNumber(pendulumEnergy(q0, p0)) },
        { label: 'neural ODE energy at $T$', value: stale ? '…' : last(rollout?.baseline.energy) },
        { label: 'Hamiltonian network energy at $T$', value: stale ? '…' : last(rollout?.hnn.energy) },
        {
          label: 'training MSE (ODE / HNN)',
          value: models ? `${formatNumber(models.baselineLoss)} / ${formatNumber(models.hnnLoss)}` : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.15}
          build={buildPhase}
          overlay={
            <DraggablePoints
              points={[[q0, p0]]}
              labels={['start (q₀, p₀)']}
              constrain={inBox(Q_BOX, P_BOX)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ q0: snap(clamp(p[0], ...Q_BOX), 0.05), p0: snap(clamp(p[1], ...P_BOX), 0.05) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.15} build={buildEnergy} />
      </div>
    </FigureFrame>
  )
}
