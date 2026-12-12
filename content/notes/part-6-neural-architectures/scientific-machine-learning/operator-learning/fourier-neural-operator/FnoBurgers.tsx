import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import type { Params } from 'omai-engine/nn'
import { FNO } from 'omai-engine/nn/blocks'
import { norm } from 'omai-engine/numerics/linalg'
import { adam, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, item, mean, reshape, square, sub, toFlat, type Tensor, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { closePeriodic, useRunPlayback, useSlicedRun } from '../_shared/figure-helpers'
import { BURGERS_GRID, burgersInputs, burgersOutputs } from './burgersPairs'

/** Viscosity and output time of u_t + (u²/2)_x = ν u_xx on the periodic interval [0, 1). */
const NU = 0.05
const T = 0.5
/** Training grid, and the solver's finer grid (64 points) on which the trained model is also evaluated. */
const COARSE = 32
const FINE = BURGERS_GRID
const TRAIN = 16
const TEST = 8
const EVERY = 10
const PANEL = 240
/** The relative L2 error ‖prediction − truth‖ / ‖truth‖ over every value of a batch together. */
const relativeL2Error = (truth: Value, prediction: Value) =>
  item(norm(reshape(sub(prediction, truth), [-1]))) / item(norm(reshape(truth, [-1])))

/** The precomputed pairs (burgersPairs.ts): 64-point rows, and every second point for the 32-point training grid. */
const fineX = Array.from({ length: FINE }, (_, j) => j / FINE)
const coarseX = Array.from({ length: COARSE }, (_, j) => j / COARSE)
const fineA = Float64Array.from(burgersInputs.flat())
const fineU = Float64Array.from(burgersOutputs.flat())
const stride = BURGERS_GRID / COARSE
const coarsen = (v: Float64Array) => v.filter((_, k) => k % stride === 0)
/** Rows from..from+count of n-point profiles as FNO inputs [count, 2, n]: the profile, then the coordinate x_j = j/n. */
const profiles = (v: ArrayLike<number>, n: number, from: number, count: number) => {
  const out = new Float64Array(count * 2 * n)
  for (let i = 0; i < count; i++) {
    for (let j = 0; j < n; j++) {
      out[i * 2 * n + j] = v[(from + i) * n + j]
      out[i * 2 * n + n + j] = j / n
    }
  }
  return fromStorage(out, [count, 2, n], 'float64')
}
/** Rows from..from+count of n-point solutions as FNO targets [count, 1, n]. */
const solutions = (v: Float64Array, n: number, from: number, count: number) =>
  fromStorage(v.slice(from * n, (from + count) * n), [count, 1, n], 'float64')
const pairs = {
  train: { a: profiles(coarsen(fineA), COARSE, 0, TRAIN), u: solutions(coarsen(fineU), COARSE, 0, TRAIN) },
  test: { a: profiles(coarsen(fineA), COARSE, TRAIN, TEST), u: solutions(coarsen(fineU), COARSE, TRAIN, TEST) },
  testFine: { a: profiles(fineA, FINE, TRAIN, TEST), u: solutions(fineU, FINE, TRAIN, TEST) },
}

type Setup = { modes: number; width: number; layers: number; adamSteps: number; rate: number; seed: number }
type Checkpoint = {
  step: number
  params: Params
  trainError: number
  testCoarse: number
  testFine: number
}

/** The FNO on (a(x), x): a pointwise lift, the Fourier layers (GELU between them) and a two-layer projection. */
const model = (s: Pick<Setup, 'modes' | 'width' | 'layers' | 'seed'>) =>
  new FNO(1, 2, 1, {
    width: s.width,
    modes: [s.modes],
    layers: s.layers,
    projection: 16,
    key: keyFromPath(0, 'fno/init', s.seed),
  })

/**
 * Adam on the mean squared error at the 32-point grid, with the test error at 32 and at 64 points. The first checkpoint
 * (the untrained model) comes before any optimiser step; every loop is bounded by `adamSteps`.
 */
function* training(s: Setup): Generator<Checkpoint> {
  const p = pairs
  const net = model(s)
  const loss = (q: Params, b: { a: Tensor; u: Tensor }) => mean(square(sub(net.apply(q, b.a), b.u)))
  let params = net.params
  const checkpoint = (step: number): Checkpoint => ({
    step,
    params,
    trainError: relativeL2Error(p.train.u, net.apply(params, p.train.a)),
    testCoarse: relativeL2Error(p.test.u, net.apply(params, p.test.a)),
    testFine: relativeL2Error(p.testFine.u, net.apply(params, p.testFine.a)),
  })
  yield checkpoint(0)
  if (s.adamSteps === 0) return
  // Full-batch Adam; step 0 (the start) was yielded above.
  const adamRun = minimizer((q) => loss(q as Params, p.train), params, adam({ learningRate: s.rate }))
  for (const { t, state, status } of iterate(adamRun, { maxSteps: s.adamSteps })) {
    if (t === 0) continue
    const diverged = status === 'diverged' || !Number.isFinite(state.value)
    if (!diverged) params = state.params as Params
    if (t % EVERY === 0 || t === s.adamSteps || diverged) yield checkpoint(t)
    if (diverged) break
  }
}

/** A Fourier neural operator trained on 32-point Burgers data, evaluated at 32 and at 64 points. */
export function FnoBurgers() {
  const { values, set } = useParams({ modes: 4, width: 4, layers: 2, adamSteps: 200, rate: 0.02, seed: 1, instance: 1 })
  const { modes, width, layers, adamSteps, rate, seed, instance } = values
  const t = useTokens()
  const setup = useMemo<Setup>(
    () => ({ modes, width, layers, adamSteps, rate, seed }),
    [modes, width, layers, adamSteps, rate, seed],
  )
  const run = useSlicedRun(setup, training)
  const count = run.checkpoints.length
  const playback = useRunPlayback(setup, count)
  const at = Math.min(playback.frame, Math.max(0, count - 1))
  const cp = run.checkpoints[at]

  const view = useMemo(() => {
    const i = TRAIN + instance - 1
    const a = Array.from(fineA.subarray(i * FINE, (i + 1) * FINE))
    const u = Array.from(fineU.subarray(i * FINE, (i + 1) * FINE))
    let coarse: number[] | null = null
    let fine: { x: number[]; y: number[] } | null = null
    if (cp) {
      const net = model(setup)
      const aCoarse = Float64Array.from(coarseX, (_, j) => a[j * stride])
      coarse = Array.from(toFlat(net.apply(cp.params, profiles(aCoarse, COARSE, 0, 1))))
      fine = closePeriodic(fineX, Array.from(toFlat(net.apply(cp.params, profiles(a, FINE, 0, 1)))))
    }
    return { a: closePeriodic(fineX, a), u: closePeriodic(fineX, u), coarse, fine }
  }, [cp, instance, setup])

  const history = useMemo(() => {
    const kept = run.checkpoints.slice(0, at + 1)
    const clamp = (e: number) => Math.min(Math.max(e, 1e-3), 2)
    return {
      steps: kept.map((c) => c.step),
      train: kept.map((c) => clamp(c.trainError)),
      coarse: kept.map((c) => clamp(c.testCoarse)),
      fine: kept.map((c) => clamp(c.testFine)),
    }
  }, [run.checkpoints, at])
  const percent = (e?: number) => (e === undefined ? '…' : `${(100 * e).toFixed(1)}%`)

  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'u(x, 0)', ...view.a, colour: t.muted }])], {
        figure: fig,
        title: 'input: initial profile',
        x: { label: 'x', limits: [0, 1] },
        y: { label: 'u(x, 0)', limits: [-2, 2] },
      }),
    [view, t],
  )
  const buildOutput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true solution', ...view.u, colour: t.fg, dash: 'dashed', width: 2.5 },
            ...(view.fine ? [{ name: `FNO on ${FINE} points`, ...view.fine, colour: t.tab0 }] : []),
          ]),
          ...(view.coarse
            ? [points([{ name: `FNO on ${COARSE} points`, x: coarseX, y: view.coarse, colour: t.tab1, size: 6 }])]
            : []),
        ],
        {
          figure: fig,
          title: `output: solution at t = ${T}`,
          x: { label: 'x', limits: [0, 1] },
          y: { label: `u(x, ${T})`, limits: [-1.2, 1.2] },
        },
      ),
    [view, t],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        history.steps.length > 0
          ? [
              lines([
                { name: 'training pairs', x: history.steps, y: history.train, colour: t.tab2 },
                { name: `test, ${COARSE} points`, x: history.steps, y: history.coarse, colour: t.tab1 },
                { name: `test, ${FINE} points`, x: history.steps, y: history.fine, colour: t.tab0 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'error during training',
          x: { label: 'step', limits: [0, Math.max(10, adamSteps)] },
          y: { label: 'relative error', scale: 'log', limits: [1e-3, 2] },
        },
      ),
    [history, adamSteps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One operator, two resolutions"
      playback={playback}
      caption={`A Fourier neural operator learns the solution operator of Burgers' equation u_t + (u²/2)_x = ${NU} u_xx on the periodic interval [0, 1), from the initial profile to the solution at t = ${T}. The ${TRAIN} training pairs were solved in advance on ${FINE} points by a pseudo-spectral method and are subsampled to ${COARSE} points; the model sees only the ${COARSE}-point data. Each Fourier layer keeps the lowest k_max frequencies. Training is Adam on the mean squared error; the run fills in as it trains, and the player scrubs its checkpoints. Top left: one test initial profile. Top right: its solution (dashed), the model's output at the ${COARSE} training points (dots), and the same model, with the same weights, evaluated on the ${FINE}-point grid (line). Bottom: relative L2 errors during training on the training pairs, and on ${TEST} test pairs at ${COARSE} and at ${FINE} points. With the defaults the whole run takes about a second; more channels, modes, layers or steps take proportionally longer.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="Fourier modes k_max"
              value={modes}
              onChange={(v) => set({ modes: v })}
              min={1}
              max={16}
              step={1}
              integer
              ladder={[1, 2, 4, 8, 16]}
            />
            <NumberField
              label="channels"
              value={width}
              onChange={(v) => set({ width: v })}
              min={2}
              max={32}
              step={1}
              integer
              ladder={[4, 8, 16]}
            />
            <NumberField
              label="Fourier layers"
              value={layers}
              onChange={(v) => set({ layers: v })}
              min={1}
              max={4}
              step={1}
              integer
              ladder={[1, 2, 4]}
            />
            <NumberField
              label="Adam steps"
              value={adamSteps}
              onChange={(v) => set({ adamSteps: v })}
              min={0}
              max={3000}
              step={1}
              integer
              ladder={[100, 200, 1000]}
            />
            <NumberField
              label="Adam learning rate"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={1e-4}
              max={0.1}
              ladder={[0.005, 0.02, 0.05]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              step={1}
              integer
            />
            <NumberField
              label="test function"
              value={instance}
              onChange={(v) => set({ instance: v })}
              min={1}
              max={TEST}
              step={1}
              integer
            />
          </div>
          <Player controller={playback} stamp={(a) => `step ${run.checkpoints[a]?.step ?? 0}`} />
        </div>
      }
      readouts={[
        {
          label: 'step',
          value: run.error ? `stopped: ${run.error}` : cp ? `${cp.step}${run.done ? '' : ', training…'}` : '…',
        },
        { label: `test error at ${COARSE} points`, value: percent(cp?.testCoarse) },
        { label: `test error at ${FINE} points`, value: percent(cp?.testFine) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={352 / PANEL} narrowAspect={350 / PANEL} build={buildInput} />
        <ResponsiveChart className="min-w-0" aspect={352 / PANEL} narrowAspect={350 / PANEL} build={buildOutput} />
        <div className="min-w-0 md:col-span-2">
          <ResponsiveChart aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildError} />
        </div>
      </div>
    </FigureFrame>
  )
}
