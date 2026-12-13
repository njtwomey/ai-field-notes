import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { generate } from 'omai-engine/data'
import { antiderivativeOperator } from 'omai-engine/datasets'
import type { Params } from 'omai-engine/nn'
import { DeepONet } from 'omai-engine/nn/blocks'
import { norm } from 'omai-engine/numerics/linalg'
import { adam, lbfgsAlgorithm, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  fromStorage,
  item,
  mean,
  ravel,
  reshape,
  square,
  sub,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { useRunPlayback, useSlicedRun } from '../_shared/figure-helpers'

/** Sensors m on [0, 1]; the training queries are the sensor points. */
const M = 25
const TRAIN = 100
/** Hidden width of both networks. */
const HIDDEN = 20
const TEST = 50
/** Optimiser steps between kept checkpoints. */
const EVERY = 20
const PANEL = 230
const SHOWN_BASIS = 8
/** Grid points per gap between sensors: the plots use a grid four times finer than the sensors. */
const REFINE = 4
/** The relative L2 error ‖prediction − truth‖ / ‖truth‖ over every value of a batch together. */
const relativeL2Error = (truth: Value, prediction: Value) =>
  item(norm(reshape(sub(prediction, truth), [-1]))) / item(norm(reshape(truth, [-1])))

/**
 * The functions, drawn once from a Gaussian process with length scale 0.2 on a grid of F = 97 points, and their
 * antiderivatives; the sensors are every fourth grid point.
 */
const pairs = (() => {
  const F = (M - 1) * REFINE + 1
  const d = generate(antiderivativeOperator, {
    knobs: { n: TRAIN + TEST, points: F, lengthScale: 0.2 },
    key: keyFromPath(0, 'deeponet/antiderivative'),
  })
  const x = Array.from({ length: F }, (_, j) => j / (F - 1))
  const u = Float64Array.from(toFlat(d.data.x))
  const G = Float64Array.from(toFlat(d.data.y))
  const sensorIndex = Array.from({ length: M }, (_, k) => k * REFINE)
  const atSensors = (v: Float64Array, from: number, count: number) =>
    fromStorage(
      Float64Array.from({ length: count * M }, (_, k) => v[(from + Math.floor(k / M)) * F + sensorIndex[k % M]]),
      [count, M],
      'float64',
    )
  const at = (from: number, count: number) => ({ u: atSensors(u, from, count), G: atSensors(G, from, count) })
  return {
    x,
    F,
    sensorX: sensorIndex.map((j) => x[j]),
    u,
    G,
    train: at(0, TRAIN),
    test: at(TRAIN, TEST),
  }
})()
/** Query points scaled to [−1, 1] for the trunk: the sensors (training) and the fine grid (plots). */
const scaled = (xs: readonly number[]) =>
  fromStorage(
    Float64Array.from(xs, (x) => 2 * x - 1),
    [xs.length, 1],
    'float64',
  )
const Y = scaled(pairs.sensorX)
const FINE = scaled(pairs.x)

/** The network for a latent width p: tanh branch and trunk, the trunk's last layer activated too, and a bias. */
const model = (latent: number, seed: number) =>
  new DeepONet(M, 1, latent, {
    branchHidden: [HIDDEN],
    trunkHidden: [HIDDEN, HIDDEN],
    key: keyFromPath(0, 'deeponet/init', seed),
  })

type Setup = { latent: number; adamSteps: number; rate: number; lbfgsSteps: number; seed: number }
type Checkpoint = {
  step: number
  phase: 'Adam' | 'L-BFGS'
  params: Params
  trainError: number
  testError: number
}

/** Adam, then full-batch L-BFGS, on the mean squared error over the training functions and the sensor queries. */
function* training(s: Setup): Generator<Checkpoint> {
  const net = model(s.latent, s.seed)
  const predict = (q: Params, u: Tensor) => net.apply(q, { u, y: Y })
  const loss = (q: unknown) => mean(square(sub(predict(q as Params, pairs.train.u), pairs.train.G)))
  let params = net.params
  const checkpoint = (step: number, phase: Checkpoint['phase']): Checkpoint => ({
    step,
    phase,
    params,
    trainError: relativeL2Error(pairs.train.G, predict(params, pairs.train.u)),
    testError: relativeL2Error(pairs.test.G, predict(params, pairs.test.u)),
  })
  yield checkpoint(0, 'Adam')
  let step = 0
  // Full-batch Adam, then full-batch L-BFGS from where Adam stopped; each phase's step 0 is its start.
  if (s.adamSteps > 0) {
    const adamRun = minimizer(loss, params, adam({ learningRate: s.rate }))
    for (const { t, state, status } of iterate(adamRun, { maxSteps: s.adamSteps })) {
      if (t === 0) continue
      const diverged = status === 'diverged' || !Number.isFinite(state.value)
      if (!diverged) params = state.params as Params
      step++
      if (t % EVERY === 0 || t === s.adamSteps || diverged) yield checkpoint(step, 'Adam')
      if (diverged) break
    }
  }
  if (s.lbfgsSteps > 0) {
    const { unravel } = ravel(params)
    for (const { t, state, status } of iterate(lbfgsAlgorithm(loss, params), { maxSteps: s.lbfgsSteps })) {
      if (t === 0) continue
      // Converged, failed (a line search that cannot progress) or at the step cap: the run ends here.
      const stopped = status !== undefined
      if (Number.isFinite(state.value)) params = unravel(state.x)
      step++
      if (t % EVERY === 0 || t === s.lbfgsSteps || stopped) yield checkpoint(step, 'L-BFGS')
      if (stopped) break
    }
  }
}

/**
 * A DeepONet learning the antiderivative operator G(u)(y) = ∫₀ʸ u(s) ds from functions observed at 50 sensors, with
 * its trunk basis functions.
 */
export function DeepOnetAntiderivative() {
  const { values, set } = useParams({ latent: 10, adamSteps: 100, rate: 0.01, lbfgsSteps: 400, seed: 1, instance: 1 })
  const { latent, adamSteps, rate, lbfgsSteps, seed, instance } = values
  const t = useTokens()
  const setup = useMemo<Setup>(
    () => ({ latent, adamSteps, rate, lbfgsSteps, seed }),
    [latent, adamSteps, rate, lbfgsSteps, seed],
  )
  const run = useSlicedRun(setup, training)
  const count = run.checkpoints.length
  const playback = useRunPlayback(setup, count)
  const at = Math.min(playback.frame, Math.max(0, count - 1))
  const cp = run.checkpoints[at]

  const view = useMemo(() => {
    const i = TRAIN + instance - 1
    const u = Array.from(pairs.u.subarray(i * pairs.F, (i + 1) * pairs.F))
    const G = Array.from(pairs.G.subarray(i * pairs.F, (i + 1) * pairs.F))
    const sensors = Array.from(toFlat(pairs.test.u).slice((instance - 1) * M, instance * M))
    if (!cp) return { u, G, sensors, prediction: null, basis: [] as number[][] }
    const net = model(latent, seed)
    const branch = fromStorage(Float64Array.from(sensors), [1, M], 'float64')
    const prediction = Array.from(toFlat(net.apply(cp.params, { u: branch, y: FINE })))
    // The trunk's outputs t_k(y) on the fine grid, [F, p].
    const B = toFlat(net.part('trunk').apply(cp.params['trunk'] as Params, FINE))
    const basis = Array.from({ length: Math.min(latent, SHOWN_BASIS) }, (_, k) =>
      Array.from({ length: pairs.F }, (_, j) => B[j * latent + k]),
    )
    return { u, G, sensors, prediction, basis }
  }, [cp, instance, latent, seed])

  const history = useMemo(() => {
    const kept = run.checkpoints.slice(0, at + 1)
    const clamp = (e: number) => Math.min(Math.max(e, 1e-3), 2)
    return {
      steps: kept.map((c) => c.step),
      train: kept.map((c) => clamp(c.trainError)),
      test: kept.map((c) => clamp(c.testError)),
    }
  }, [run.checkpoints, at])
  const percent = (e?: number) => (e === undefined ? '…' : `${(100 * e).toFixed(1)}%`)

  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$u$', x: pairs.x, y: view.u, colour: t.muted }]),
          points([{ name: 'sensor values', x: pairs.sensorX, y: view.sensors, colour: t.tab2, size: 5 }]),
        ],
        {
          figure: fig,
          title: 'input function $u$',
          x: { label: '$x$', limits: [0, 1] },
          y: { label: '$u(x)$', limits: [-3, 3] },
        },
      ),
    [view, t],
  )
  const buildOutput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true antiderivative', x: pairs.x, y: view.G, colour: t.fg, dash: 'dashed', width: 2.5 },
            ...(view.prediction ? [{ name: 'DeepONet', x: pairs.x, y: view.prediction, colour: t.tab0 }] : []),
          ]),
        ],
        {
          figure: fig,
          title: 'output function $G(u)$',
          x: { label: '$y$', limits: [0, 1] },
          y: { label: '$G(u)(y)$', limits: [-1.5, 1.5] },
        },
      ),
    [view, t],
  )
  const buildBasis = useCallback(
    (fig: Figure) =>
      cartesian(
        view.basis.length > 0 ? [lines(view.basis.map((b) => ({ x: pairs.x, y: b, colour: t.tab0, width: 1 })))] : [],
        {
          figure: fig,
          title: 'trunk basis functions',
          legend: false,
          x: { label: '$y$', limits: [0, 1] },
          y: { label: 'trunk output $t_k(y)$', limits: [-1.1, 1.1] },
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
                { name: 'training functions', x: history.steps, y: history.train, colour: t.tab1 },
                { name: 'test functions', x: history.steps, y: history.test, colour: t.tab0 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'error during training',
          x: { label: 'step', limits: [0, Math.max(10, adamSteps + lbfgsSteps)] },
          y: { label: 'relative error', scale: 'log', limits: [1e-3, 2] },
        },
      ),
    [history, adamSteps, lbfgsSteps, t],
  )
  const panel = { className: 'min-w-0', aspect: 352 / PANEL, narrowAspect: 350 / PANEL }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A DeepONet learns to integrate"
      playback={playback}
      caption={`A DeepONet trained on ${TRAIN} functions drawn from a Gaussian process with an RBF kernel of length scale 0.2 on [0, 1]. The branch network (one hidden layer of ${HIDDEN} tanh units) reads each function at ${M} evenly spaced sensors and returns $p$ coefficients; the trunk network (two hidden layers of ${HIDDEN} tanh units) reads a query point $y$ and returns $p$ basis values; the prediction is their dot product plus a bias. The targets are the antiderivatives $G(u)(y) = \\int_0^y u(s)\\, ds$ at the sensor points. Training is Adam, then full-batch L-BFGS; the run fills in as it trains, and the player scrubs its checkpoints. Top left: one test function, never seen in training, with its sensor values (dots). Top right: its true antiderivative (dashed) and the DeepONet's prediction on a grid four times finer than the sensors. Bottom left: up to ${SHOWN_BASIS} of the $p$ trunk basis functions. Bottom right: the relative $L_2$ error on the training and test functions. With $p = 1$ every prediction is a multiple of one function of $y$.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="latent width $p$"
              value={latent}
              onChange={(v) => set({ latent: v })}
              min={1}
              max={60}
              step={1}
              integer
              ladder={[1, 2, 5, 10, 40]}
            />
            <NumberField
              label="Adam steps"
              value={adamSteps}
              onChange={(v) => set({ adamSteps: v })}
              min={0}
              max={5000}
              step={1}
              integer
              ladder={[0, 100, 1000]}
            />
            <NumberField
              label="Adam learning rate"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={1e-4}
              max={0.1}
              ladder={[0.001, 0.003, 0.01]}
            />
            <NumberField
              label="L-BFGS steps"
              value={lbfgsSteps}
              onChange={(v) => set({ lbfgsSteps: v })}
              min={0}
              max={3000}
              step={1}
              integer
              ladder={[0, 400, 1000]}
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
          <Player
            controller={playback}
            stamp={(a) => {
              const c = run.checkpoints[a]
              return c ? `step ${c.step} (${c.phase})` : 'step 0'
            }}
          />
        </div>
      }
      readouts={[
        { label: 'step', value: cp ? `${cp.step} (${cp.phase})${run.done ? '' : ', training…'}` : '…' },
        { label: 'training error', value: percent(cp?.trainError) },
        { label: 'test error', value: percent(cp?.testError) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart {...panel} build={buildInput} />
        <ResponsiveChart {...panel} build={buildOutput} />
        <ResponsiveChart {...panel} build={buildBasis} />
        <ResponsiveChart {...panel} build={buildError} />
      </div>
    </FigureFrame>
  )
}
