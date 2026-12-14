import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  SeedInput,
  useJob,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { clamp, pathTo, snap, useLastResult, useTracePlayback } from '../_shared/figure-helpers'
import { beadEnergy } from '../_shared/mechanics'
import type { BeadModels, BeadRollout, BeadRolloutInput, BeadTrainInput } from './lagrangian.stage'

/** A dot at the current position (sample k, a fraction f of the way to the next) of each path still finite there. */
const heads = (
  paths: { x: readonly number[]; v: readonly number[]; colour: string }[],
  k: number,
  f: number,
  opacity: number,
) =>
  paths
    .map((path) => ({ x: pathTo(path.x, k, f).slice(-1), y: pathTo(path.v, k, f).slice(-1), colour: path.colour }))
    .filter((h) => Number.isFinite(h.x[0]) && Number.isFinite(h.y[0]))
    .map((h) => ({ ...h, size: 9, opacity }))

const X_BOX: [number, number] = [-1.6, 1.6]
const V_BOX: [number, number] = [-1.6, 1.6]

/**
 * A Lagrangian neural network and a Hamiltonian neural network that takes the velocity for the momentum, fitted to the
 * same noisy observations of a bead on the wire y = x²/2, rolled out with RK4 from a draggable start against the true
 * bead: the (x, v) portrait and the true energy along each trajectory.
 */
export function BeadRollouts() {
  const t = useTokens()
  const { values, set } = useParams({
    noise: 0.02,
    steps: 100,
    lbfgs: 150,
    rate: 0.03,
    seed: 1,
    dt: 0.1,
    horizon: 30,
    x0: 0,
    v0: 1.2,
  })
  const { noise, steps, lbfgs, rate, seed, dt, horizon, x0, v0 } = values

  const train = useJob<BeadModels>({
    inputs: [noise, steps, lbfgs, rate, seed],
    stages: [
      contentStage<undefined, BeadModels>({
        name: 'training both models',
        module: 'lagrangian-neural-network/lagrangian',
        fn: 'trainBeadModels',
        input: (): BeadTrainInput => ({ noise, steps, lbfgs, rate, seed }),
      }),
    ],
  })
  const models = useLastResult(train.phase === 'done' ? train.result : undefined)

  const start = useSettled<[number, number]>(useMemo(() => [x0, v0], [x0, v0]))
  const roll = useJob<BeadRollout>({
    inputs: [models, start, dt, horizon],
    stages: models
      ? [
          contentStage<undefined, BeadRollout>({
            name: 'rolling out',
            module: 'lagrangian-neural-network/lagrangian',
            fn: 'rolloutBead',
            input: (): BeadRolloutInput => ({
              seed: models.input.seed,
              lnn: models.lnn,
              hnn: models.hnn,
              start,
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
    rollout.input.start[0] !== x0 ||
    rollout.input.start[1] !== v0 ||
    rollout.input.dt !== dt ||
    rollout.input.horizon !== horizon
  const fade = stale ? 0.35 : 1
  // Play the rollouts along time: each path grows up to the time shown, over its full path drawn faint.
  const { playback, index: k, frac, sampleAt } = useTracePlayback(rollout?.times.length ?? 0, rollout)

  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(models
            ? [points([{ name: 'training states', x: models.x, y: models.v, colour: t.muted, size: 3, opacity: 0.7 }])]
            : []),
          ...(rollout
            ? [
                lines([
                  { x: rollout.truth.x, y: rollout.truth.v, colour: t.fg, width: 1, opacity: 0.2 },
                  { x: rollout.lnn.x, y: rollout.lnn.v, colour: t.tab0, width: 1, opacity: 0.2 * fade },
                  { x: rollout.hnn.x, y: rollout.hnn.v, colour: t.tab1, width: 1, opacity: 0.2 * fade },
                  {
                    name: 'true bead',
                    x: pathTo(rollout.truth.x, k, frac),
                    y: pathTo(rollout.truth.v, k, frac),
                    colour: t.fg,
                    dash: 'dashed',
                    width: 1.5,
                  },
                  {
                    name: 'Lagrangian network',
                    x: pathTo(rollout.lnn.x, k, frac),
                    y: pathTo(rollout.lnn.v, k, frac),
                    colour: t.tab0,
                    width: 1.2,
                    opacity: fade,
                  },
                  {
                    name: 'Hamiltonian network on $(x, v)$',
                    x: pathTo(rollout.hnn.x, k, frac),
                    y: pathTo(rollout.hnn.v, k, frac),
                    colour: t.tab1,
                    width: 1.2,
                    opacity: fade,
                  },
                ]),
                points(
                  heads(
                    [
                      { ...rollout.truth, colour: t.fg },
                      { ...rollout.lnn, colour: t.tab0 },
                      { ...rollout.hnn, colour: t.tab1 },
                    ],
                    k,
                    frac,
                    fade,
                  ),
                ),
              ]
            : []),
          points([{ x: [x0], y: [v0], colour: t.fg, symbol: 'none', labels: ['start'], labelOffset: [8, -12] }]),
        ],
        {
          figure: fig,
          title: 'state portrait $(x, v)$',
          x: { label: 'position $x$', limits: [-2.5, 2.5] },
          y: { label: 'velocity $v$', limits: [-2.5, 2.5] },
        },
      ),
    [models, rollout, x0, v0, fade, k, frac, t],
  )

  const buildEnergy = useCallback(
    (fig: Figure) =>
      cartesian(
        rollout
          ? [
              lines([
                {
                  name: 'true bead',
                  x: pathTo(rollout.times, k, frac),
                  y: pathTo(rollout.truth.energy, k, frac),
                  colour: t.fg,
                  dash: 'dashed',
                  width: 1.5,
                },
                {
                  name: 'Lagrangian network',
                  x: pathTo(rollout.times, k, frac),
                  y: pathTo(rollout.lnn.energy, k, frac),
                  colour: t.tab0,
                  opacity: fade,
                },
                {
                  name: 'Hamiltonian network on $(x, v)$',
                  x: pathTo(rollout.times, k, frac),
                  y: pathTo(rollout.hnn.energy, k, frac),
                  colour: t.tab1,
                  opacity: fade,
                },
                {
                  name: 'learned energy $E_\\theta$ (shifted)',
                  x: pathTo(rollout.times, k, frac),
                  y: pathTo(rollout.learnedEnergy, k, frac),
                  colour: t.tab0,
                  dash: 'dotted',
                  opacity: fade,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'true energy $E(x, v)$ along each trajectory',
          x: { label: 'time $t$', limits: [0, horizon] },
          y: { label: 'energy', limits: [0, 3] },
        },
      ),
    [rollout, horizon, fade, k, frac, t],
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
      title="A bead on a curved wire: Lagrangian against Hamiltonian network"
      caption={`A bead slides without friction on the wire $y = x^2/2$ under unit gravity, with Lagrangian $L(x, v) = \\tfrac{1}{2}(1 + x^2)v^2 - x^2/2$ and energy $E = \\tfrac{1}{2}(1 + x^2)v^2 + x^2/2$. The training set (grey dots) is 128 noisy observations of the state $(x, v)$ and the acceleration: 16 slides started at the bottom with energies between 0.1 and 1, each seen 8 times 0.7 apart, with Gaussian noise of standard deviation $\\sigma$. The Lagrangian network is a softplus network with two hidden layers of 16 units for $L_\\theta(x, v)$, whose Euler–Lagrange acceleration is fitted to the observed one. The Hamiltonian network (tanh, same size) takes $v$ for the momentum and fits $(dx/dt, dv/dt) = (v, a)$. Both are trained with Adam and then L-BFGS, and rolled out with RK4 at step $h$; the true bead (dashed) is solved to 10 digits. Right: the true energy along each rollout, and the Lagrangian network's own energy $E_\\theta = v\\, \\partial L_\\theta/\\partial v - L_\\theta$ (dotted, shifted to agree at $t = 0$). Play to watch the trajectories unfold in time (the full paths are faint). Drag the start point in the portrait.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="observation noise $\sigma$"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.2}
              step={0.01}
            />
            <NumberField
              label="Adam steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={0}
              max={1000}
              step={1}
              integer
              ladder={[50, 100, 300]}
            />
            <NumberField
              label="learning rate"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={0.001}
              max={0.1}
              ladder={[0.01, 0.03, 0.05]}
            />
            <NumberField
              label="L-BFGS steps"
              value={lbfgs}
              onChange={(v) => set({ lbfgs: v })}
              min={0}
              max={1000}
              step={1}
              integer
              ladder={[50, 150, 300]}
            />
            <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="RK4 step $h$"
              value={dt}
              onChange={(v) => set({ dt: v })}
              min={0.02}
              max={0.4}
              step={0.01}
              ladder={[0.05, 0.1, 0.2]}
            />
            <NumberField
              label="horizon $T$"
              value={horizon}
              onChange={(v) => set({ horizon: v })}
              min={5}
              max={80}
              step={1}
              ladder={[15, 30, 60]}
            />
          </div>
          <Player
            controller={playback}
            stamp={(f) => `$t$ = ${formatNumber((rollout?.times[1] ?? 0) * sampleAt(f))}`}
          />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'status', value: status },
        { label: 'start energy $E(x_0, v_0)$', value: formatNumber(beadEnergy(x0, v0)) },
        { label: 'Lagrangian network energy at $T$', value: stale ? '…' : last(rollout?.lnn.energy) },
        { label: 'Hamiltonian network energy at $T$', value: stale ? '…' : last(rollout?.hnn.energy) },
        {
          label: 'training MSE (LNN / HNN)',
          value: models ? `${formatNumber(models.lnnLoss)} / ${formatNumber(models.hnnLoss)}` : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.15}
          build={buildPhase}
          overlay={
            <DraggablePoints
              colour={t.tab2}
              points={[[x0, v0]]}
              labels={['start (x₀, v₀)']}
              constrain={inBox(X_BOX, V_BOX)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ x0: snap(clamp(p[0], ...X_BOX), 0.05), v0: snap(clamp(p[1], ...V_BOX), 0.05) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.15} build={buildEnergy} />
      </div>
    </FigureFrame>
  )
}
