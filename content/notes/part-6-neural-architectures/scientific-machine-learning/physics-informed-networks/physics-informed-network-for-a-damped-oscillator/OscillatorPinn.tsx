import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { partialDerivative } from 'omai-engine/dynamics/pde'
import { Lambda, ReLU, Softplus, Tanh, type Module, type Params } from 'omai-engine/nn'
import { adam, flatObjective, lbfgsAlgorithm, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { add, fromStorage, item, mean, mul, sin, square, sub, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { xavierMlp } from '../_shared/network'

/** The natural frequency ω₀: about two and a half swings on [0, 1]. */
const OMEGA = 15
/** Observations, evenly spaced from t = 0 to the end of the data window. */
const OBSERVED = 10
/** Optimiser steps between kept checkpoints. */
const EVERY = 10
/** Milliseconds of training per slice, so the page stays responsive while the run fills in. */
const SLICE = 25
const PANEL = 260
const ts = Array.from({ length: 151 }, (_, i) => i / 150)
const column = (v: readonly number[]) => fromStorage(Float64Array.from(v), [v.length, 1], 'float64')
const T = column(ts)

type ActivationKey = 'tanh' | 'sine' | 'softplus' | 'relu'
const ACTIVATIONS: { value: ActivationKey; label: string }[] = [
  { value: 'tanh', label: 'tanh' },
  { value: 'sine', label: 'sine' },
  { value: 'softplus', label: 'softplus' },
  { value: 'relu', label: 'ReLU' },
]
/** The hidden activation of each choice. */
const MODULES: Record<ActivationKey, () => Module> = {
  tanh: () => new Tanh(),
  sine: () => new Lambda((x: Value) => sin(x)),
  softplus: () => new Softplus(),
  relu: () => new ReLU(),
}

/** The underdamped oscillator released at rest from x = 1: x(t) = e^{−ζω₀t}(cos ω_d t + (ζω₀/ω_d) sin ω_d t). */
const exact = (zeta: number) => {
  const wd = OMEGA * Math.sqrt(1 - zeta * zeta)
  return (t: number) => Math.exp(-zeta * OMEGA * t) * (Math.cos(wd * t) + ((zeta * OMEGA) / wd) * Math.sin(wd * t))
}

type Setup = {
  zeta: number
  until: number
  collocation: number
  weight: number
  activation: ActivationKey
  adamSteps: number
  rate: number
  lbfgsSteps: number
  seed: number
}

type Checkpoint = {
  step: number
  phase: 'Adam' | 'L-BFGS'
  /** Each network on the grid: data only, then with the equation. */
  curves: [number[], number[]]
  /** Each network's residual on the grid, in the same order. */
  residuals: [number[], number[]]
  /** Each network's relative L2 error against the exact motion. */
  errors: [number, number]
  /** The physics-informed network's mean squared residual at the collocation points. */
  residualLoss: number
}

/** A step of an optimiser: the parameters after it, and whether the optimiser has stopped. */
type Step = { params: Params; stopped: boolean }

/**
 * The steps of one optimiser phase from `start`, taken by the engine's minimisers: Adam (`minimizer` over `adam`), or
 * full-batch L-BFGS stopping on the gradient alone (`ftol` off). A step whose loss is not finite stops the phase and
 * keeps the parameters before it.
 */
function* optimise(
  loss: (p: Params) => Value,
  start: Params,
  phase: Checkpoint['phase'],
  steps: number,
  rate: number,
): Generator<Step> {
  let last = start
  if (phase === 'Adam') {
    const run = iterate(
      minimizer((p) => loss(p as Params), start, adam({ learningRate: rate })),
      { seed: 0, maxSteps: steps },
    )
    run.next() // the starting state
    for (const { state, status } of run) {
      if (!Number.isFinite(state.value)) {
        yield { params: last, stopped: true }
        return
      }
      last = state.params as Params
      yield { params: last, stopped: status !== undefined && status !== 'completed' }
    }
  } else {
    const { unravel } = flatObjective(loss, start)
    const algorithm = lbfgsAlgorithm(loss, start, { maxIterations: steps, gradTol: 1e-6, ftol: 0 })
    const run = iterate(algorithm, { seed: 0, maxSteps: steps })
    run.next() // the starting state
    for (const { state, status } of run) {
      if (!Number.isFinite(state.value)) {
        yield { params: last, stopped: true }
        return
      }
      last = unravel(state.x) as Params
      yield { params: last, stopped: state.stop !== undefined || (status !== undefined && status !== 'completed') }
    }
  }
}

/**
 * Trains the two networks side by side and yields a checkpoint every few steps. Both start from the same weights and see
 * the same observations; the second is also penalised for breaking the equation at the collocation points. The
 * optimisers are the engine's: Adam, then full-batch L-BFGS.
 */
function* training(s: Setup): Generator<Checkpoint> {
  const net = xavierMlp([1, 32, 32, 1], MODULES[s.activation], keyFromPath(0, 'physics-informed-oscillator', s.seed))
  // The network on [0, 1], its input scaled to [−1, 1].
  const u = (p: Params, t: Value) => net.apply(p, sub(mul(t, 2), 1))
  const x = exact(s.zeta)
  const td = Array.from({ length: OBSERVED }, (_, i) => (s.until * i) / (OBSERVED - 1))
  const data = { t: column(td), y: column(td.map(x)) }
  const C = column(Array.from({ length: s.collocation }, (_, i) => i / (s.collocation - 1)))
  const truth = ts.map(x)
  const norm = Math.hypot(...truth)
  // The residual divided by ω₀², so that its three terms are of the size of x.
  const residual = (p: Params, at: Value) => {
    const field = (t: Value) => u(p, t)
    const vt = partialDerivative(field, 0, 1)(at)
    const vtt = partialDerivative(field, 0, 2)(at)
    return add(add(mul(1 / OMEGA ** 2, vtt), mul((2 * s.zeta) / OMEGA, vt)), field(at))
  }
  const misfit = (p: Params) => mean(square(sub(u(p, data.t), data.y)))
  const losses = [misfit, (p: Params) => add(misfit(p), mul(s.weight, mean(square(residual(p, C)))))]

  let params: Params[] = [net.params, net.params]
  const checkpoint = (step: number, phase: Checkpoint['phase']): Checkpoint => {
    const curves = params.map((p) => toFlat(u(p, T))) as [number[], number[]]
    return {
      step,
      phase,
      curves,
      residuals: params.map((p) => toFlat(residual(p, T))) as [number[], number[]],
      errors: curves.map((c) => Math.hypot(...c.map((v, i) => v - truth[i])) / norm) as [number, number],
      residualLoss: item(mean(square(residual(params[1], C)))),
    }
  }
  yield checkpoint(0, 'Adam')

  const phases = [
    { phase: 'Adam' as const, steps: s.adamSteps },
    { phase: 'L-BFGS' as const, steps: s.lbfgsSteps },
  ]
  let step = 0
  for (const { phase, steps } of phases) {
    if (steps === 0) continue
    const runs = params.map((p, i) => optimise(losses[i], p, phase, steps, s.rate))
    const stopped = [false, false]
    for (let k = 1; k <= steps; k++) {
      params = params.map((p, i) => {
        if (stopped[i]) return p
        const next = runs[i].next()
        if (next.done || next.value.stopped) stopped[i] = true
        return next.done ? p : next.value.params
      })
      step++
      if (k % EVERY === 0 || k === steps) yield checkpoint(step, phase)
      if (stopped.every(Boolean)) {
        if (k % EVERY !== 0) yield checkpoint(step, phase)
        break
      }
    }
  }
}

/** Runs `training` in short slices between frames and returns the checkpoints so far, keyed to the setup. */
function useTraining(setup: Setup) {
  const [run, setRun] = useState<{ setup: Setup; checkpoints: Checkpoint[]; done: boolean }>({
    setup,
    checkpoints: [],
    done: false,
  })
  useEffect(() => {
    const it = training(setup)
    const checkpoints: Checkpoint[] = []
    let timer = 0
    const slice = () => {
      const start = performance.now()
      let done = false
      while (performance.now() - start < SLICE) {
        const next = it.next()
        if (next.done) {
          done = true
          break
        }
        checkpoints.push(next.value)
      }
      setRun({ setup, checkpoints: [...checkpoints], done })
      if (!done) timer = window.setTimeout(slice, 0)
    }
    timer = window.setTimeout(slice, 0)
    return () => window.clearTimeout(timer)
  }, [setup])
  return run.setup === setup ? run : { setup, checkpoints: [], done: false }
}

/**
 * A network trained on a few early observations of a damped oscillator, against the same network also trained to obey
 * the oscillator's equation x″ + 2ζω₀x′ + ω₀²x = 0 at collocation points across the whole interval.
 */
export function OscillatorPinn() {
  const { values, set } = useParams({
    zeta: 0.2,
    until: 0.24,
    collocation: 40,
    weight: 1,
    activation: 'tanh' as ActivationKey,
    adamSteps: 200,
    rate: 0.03,
    lbfgsSteps: 1000,
    seed: 1,
  })
  const { zeta, until, collocation, weight, activation, adamSteps, rate, lbfgsSteps, seed } = values
  const t = useTokens()
  const setup = useMemo<Setup>(
    () => ({ zeta, until, collocation, weight, activation, adamSteps, rate, lbfgsSteps, seed }),
    [zeta, until, collocation, weight, activation, adamSteps, rate, lbfgsSteps, seed],
  )
  const run = useTraining(setup)
  // The end of the data window follows the pointer while dragged and restarts training once the drag rests.
  const [draft, setDraft] = useState<number | null>(null)
  const end = draft ?? until
  useEffect(() => {
    if (draft === null) return
    const timer = window.setTimeout(() => {
      set({ until: draft })
      setDraft(null)
    }, 250)
    return () => window.clearTimeout(timer)
  }, [draft, set])

  // One walk-through over the checkpoints, back at the start for every new setup.
  const count = run.checkpoints.length
  const playback = usePlayback(Math.max(1, count), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [setup, pause, seek])
  const at = Math.min(playback.frame, Math.max(0, count - 1))
  const cp = run.checkpoints[at]

  const view = useMemo(() => {
    const x = exact(zeta)
    const td = Array.from({ length: OBSERVED }, (_, i) => (end * i) / (OBSERVED - 1))
    const tc = Array.from({ length: collocation }, (_, i) => i / (collocation - 1))
    return { truth: ts.map(x), td, yd: td.map(x), tc }
  }, [zeta, end, collocation])
  const history = useMemo(() => {
    const kept = run.checkpoints.slice(0, at + 1)
    return {
      steps: kept.map((c) => c.step),
      data: kept.map((c) => Math.min(Math.max(c.errors[0], 1e-4), 10)),
      pinn: kept.map((c) => Math.min(Math.max(c.errors[1], 1e-4), 10)),
    }
  }, [run.checkpoints, at])
  const percent = (e?: number) => (e === undefined ? '…' : `${(100 * e).toFixed(1)}%`)

  const buildMotion = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true motion', x: ts, y: view.truth, colour: t.muted, dash: 'dashed' },
            ...(cp
              ? [
                  { name: 'data only', x: ts, y: cp.curves[0], colour: t.tab1 },
                  { name: 'with the equation', x: ts, y: cp.curves[1], colour: t.tab0, width: 2.5 },
                ]
              : []),
          ]),
          points([
            { name: 'observations', x: view.td, y: view.yd, colour: t.tab2, size: 8 },
            { name: 'collocation points', x: view.tc, y: view.tc.map(() => -1.3), colour: t.muted, size: 3 },
          ]),
        ],
        { figure: fig, x: { label: '$t$', limits: [0, 1] }, y: { label: '$x$', limits: [-1.4, 1.4] } },
      ),
    [view, cp, t],
  )
  const buildResidual = useCallback(
    (fig: Figure) =>
      cartesian(
        cp
          ? [
              lines([
                { name: 'data only', x: ts, y: cp.residuals[0], colour: t.tab1 },
                { name: 'with the equation', x: ts, y: cp.residuals[1], colour: t.tab0, width: 2.5 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'residual',
          x: { label: '$t$', limits: [0, 1] },
          y: { label: 'residual / $\\omega_0^2$', limits: [-1.5, 1.5] },
        },
      ),
    [cp, t],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        history.steps.length > 0
          ? [
              lines([
                { name: 'data only', x: history.steps, y: history.data, colour: t.tab1 },
                { name: 'with the equation', x: history.steps, y: history.pinn, colour: t.tab0, width: 2.5 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'error against the true motion',
          x: { label: 'step', limits: [0, Math.max(10, adamSteps + lbfgsSteps)] },
          y: { label: 'relative error', scale: 'log', limits: [1e-4, 10] },
        },
      ),
    [history, adamSteps, lbfgsSteps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two networks, one equation between them"
      playback={playback}
      caption={`Two multilayer perceptrons with two hidden layers of 32 units start from the same weights and see the same ${OBSERVED} observations of a damped oscillator released at rest from $x = 1$ (green dots). The data-only network fits the observations alone. The physics-informed network also pays $\\lambda$ times the mean squared residual of $x'' + 2\\zeta\\omega_0 x' + \\omega_0^2 x = 0$ (divided by $\\omega_0^2$, with $\\omega_0$ = ${OMEGA}) at the collocation points (grey ticks). Training is Adam, then full-batch L-BFGS; the run fills in as it trains, and the player scrubs its checkpoints. Top: the true motion (dashed) and the two networks. Bottom left: each network's residual on a fine grid. Bottom right: the relative $L_2$ error of each network on [0, 1], on a log scale. Drag the vertical line to end the data earlier or later. With ReLU the network's second derivative is zero almost everywhere, so the residual sees only the first-order part of the equation.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="damping ratio $\zeta$"
              value={zeta}
              onChange={(v) => set({ zeta: v })}
              min={0.02}
              max={0.4}
              step={0.02}
            />
            <NumberField
              label="data up to $t$"
              value={end}
              onChange={(v) => set({ until: v })}
              min={0.1}
              max={0.6}
              step={0.02}
            />
            <NumberField
              label="collocation points"
              value={collocation}
              onChange={(v) => set({ collocation: v })}
              min={2}
              max={200}
              step={1}
              integer
              ladder={[5, 10, 20, 40, 80]}
            />
            <NumberField
              label="equation weight $\lambda$"
              value={weight}
              onChange={(v) => set({ weight: v })}
              min={0}
              max={100}
              ladder={[0.01, 0.1, 1, 10]}
            />
            <Select
              label="activation"
              value={activation}
              options={ACTIVATIONS}
              onChange={(v) => set({ activation: v })}
            />
            <NumberField
              label="Adam steps"
              value={adamSteps}
              onChange={(v) => set({ adamSteps: v })}
              min={0}
              max={5000}
              step={1}
              integer
              ladder={[100, 200, 1000, 3000]}
            />
            <NumberField
              label="Adam learning rate"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={1e-4}
              max={0.3}
              ladder={[0.003, 0.01, 0.03]}
            />
            <NumberField
              label="L-BFGS steps"
              value={lbfgsSteps}
              onChange={(v) => set({ lbfgsSteps: v })}
              min={0}
              max={3000}
              step={1}
              integer
              ladder={[0, 500, 1000, 2000]}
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
        { label: 'error, data only', value: percent(cp?.errors[0]) },
        { label: 'error, with the equation', value: percent(cp?.errors[1]) },
        { label: 'mean squared residual at the collocation points', value: cp ? formatNumber(cp.residualLoss) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="min-w-0 md:col-span-2">
          <ResponsiveChart
            aspect={720 / (PANEL + 40)}
            narrowAspect={350 / (PANEL + 40)}
            build={buildMotion}
            overlay={
              <DraggableLine
                colour={t.tab3}
                axis="x"
                value={end}
                onChange={(v) => setDraft(Math.min(0.6, Math.max(0.1, Math.round(v * 50) / 50)))}
                min={0.1}
                max={0.6}
                step={0.02}
                label="data ends"
              />
            }
          />
        </div>
        <ResponsiveChart className="min-w-0" aspect={352 / PANEL} narrowAspect={350 / PANEL} build={buildResidual} />
        <ResponsiveChart className="min-w-0" aspect={352 / PANEL} narrowAspect={350 / PANEL} build={buildError} />
      </div>
    </FigureFrame>
  )
}
