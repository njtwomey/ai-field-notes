/**
 * Time-series specimens on omai-engine: a Kalman filter and RTS smoother tracking a target, ARMA processes and their
 * autocorrelations, Holt–Winters forecasts (ETS), GARCH volatility clustering, EM for a state-space model (in a
 * worker), and STL decomposition.
 */
import { kalmanFilter, rtsSmoother, simulateStateSpace } from 'omai-engine/dynamics/filtering'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { polyroots } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { lfilter } from 'omai-engine/signal'
import { item, matmul, reshape, type TensorLike, toFlat, type Value } from 'omai-engine/tensor'
import {
  acf,
  armaAcf,
  type EtsFit,
  type EtsSpec,
  etsFilter,
  etsFit,
  etsForecast,
  etsSimulate,
  garchSimulate,
  garchVariance,
  isStationary,
  pacf,
  stl,
} from 'omai-engine/timeseries'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, lines, points, polygons, type Polygon } from 'omai-render/charts'
import { extentOf, type Figure, padRange, type Range } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  Choice,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'
import { EM_ITERATIONS, EM_TRUTH, type EmFitInput, type EmFitResult, emModel } from './em-fit'

const steps = (n: number, start = 1) => Array.from({ length: n }, (_, i) => i + start)
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const NONE = { x: [] as number[], y: [] as number[] }

/** The k-σ ellipse of a 2×2 covariance about a mean, as a closed outline. */
function ellipse(mean: readonly number[], cov: number[][], k = 2) {
  const p = Array.from(toFlat(covarianceEllipse([mean[0] ?? 0, mean[1] ?? 0], cov, { nStd: k, points: 48 }).points))
  const x = p.filter((_, i) => i % 2 === 0)
  const y = p.filter((_, i) => i % 2 === 1)
  return { x: [...x, x[0] ?? Number.NaN], y: [...y, y[0] ?? Number.NaN] }
}

/** Bars of width w at numeric positions (aifn Bars), as rectangles from 0. */
const barShapes = (xs: readonly number[], ys: readonly number[], w: number, name: string, colour: string): Polygon[] =>
  xs.map((x, i) => ({
    name,
    colour,
    opacity: 0.85,
    edges: false,
    points: [
      [x - w / 2, 0],
      [x + w / 2, 0],
      [x + w / 2, ys[i] ?? 0],
      [x - w / 2, ys[i] ?? 0],
    ],
  }))

/** x ↦ A x on a single state, the form omai's simulator takes for the dynamics and the observation. */
const linear = (A: TensorLike) => (x: Value) => reshape(matmul(A, reshape(x, [-1, 1])), [-1])

/** Rows of a flat row-major array with `width` columns. */
const rowsOf = (flat: ArrayLike<number>, width: number): number[][] =>
  Array.from({ length: Math.floor(flat.length / width) }, (_, t) =>
    Array.from({ length: width }, (_, j) => flat[t * width + j] ?? Number.NaN),
  )

/** Open a walk-through on its last frame each time its data change (the figure reads the whole sample). */
function useOpenAtEnd(count: number, data: unknown) {
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(count - 1)
  }, [data, count, pause, seek])
  return playback
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Kalman filter and RTS smoother tracking a target in the plane.

/** Constant-velocity motion with unit time step: state (x, y, vx, vy), position observed. */
function constantVelocity(q: number, r: number) {
  return {
    F: [
      [1, 0, 1, 0],
      [0, 1, 0, 1],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ],
    H: [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
    ],
    // Discretised white-noise acceleration of intensity q.
    Q: [
      [q / 3, 0, q / 2, 0],
      [0, q / 3, 0, q / 2],
      [q / 2, 0, q, 0],
      [0, q / 2, 0, q],
    ],
    R: [
      [r, 0],
      [0, r],
    ],
    x0: [0, 0, 0.5, 0.2],
    P0: [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 0.1, 0],
      [0, 0, 0, 0.1],
    ],
  }
}

const KALMAN_T = 40

/** The 2×2 position block of the t-th n×n covariance in a flat [T, n, n] array. */
const positionCov = (covs: ArrayLike<number>, t: number, n = 4): number[][] => {
  const o = t * n * n
  return [
    [covs[o] ?? 0, covs[o + 1] ?? 0],
    [covs[o + n] ?? 0, covs[o + n + 1] ?? 0],
  ]
}

/** What the player shows at a position: the filter's predict and update at each t, then the smoother's pass back. */
function kalmanPhase(position: number, T: number): { t: number; phase: 'predict' | 'update' | 'smooth' } {
  if (position < 2 * T) return { t: Math.floor(position / 2), phase: position % 2 ? 'update' : 'predict' }
  return { t: T - 1 - (position - 2 * T), phase: 'smooth' }
}

export function KalmanTrackingSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams({ logQ: -2, logR: 0.5, seed: 4 })
  const { logQ, logR, seed } = s
  const T = KALMAN_T
  const model = useMemo(() => constantVelocity(10 ** logQ, 10 ** logR), [logQ, logR])
  const sim = useMemo(() => {
    const out = simulateStateSpace(
      { f: linear(model.F), h: linear(model.H), Q: model.Q, R: model.R, x0: model.x0, P0: model.P0 },
      T,
      keyFromPath(0, 'kalman', seed),
    )
    return {
      truth: rowsOf(toFlat(out.states), 4),
      obs: rowsOf(toFlat(out.observations), 2),
      observations: out.observations,
    }
  }, [model, seed, T])
  const run = useMemo(() => {
    const filt = kalmanFilter(model, sim.observations)
    const sm = rtsSmoother(model, filt)
    const pred = rowsOf(toFlat(filt.predictedMeans), 4)
    return {
      logLikelihood: item(filt.logLikelihood),
      pred,
      predCov: toFlat(filt.predictedCovariances),
      mean: rowsOf(toFlat(filt.means), 4),
      cov: toFlat(filt.covariances),
      smooth: rowsOf(toFlat(sm.means), 4),
      smoothCov: toFlat(sm.covariances),
      // The innovation y_t − Hμ_{t|t−1}: the observed position minus the predicted one.
      innovation: sim.obs.map((y, t) => [(y[0] ?? 0) - (pred[t]?.[0] ?? 0), (y[1] ?? 0) - (pred[t]?.[1] ?? 0)]),
    }
  }, [model, sim])
  const playback = usePlayback(3 * T, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const { t, phase } = kalmanPhase(playback.frame, T)

  const truth = sim.truth
  const obs = sim.obs
  const rmse = (rows: number[][]) =>
    Math.sqrt(
      rows.reduce(
        (acc, r, k) => acc + ((r[0] ?? 0) - (truth[k]?.[0] ?? 0)) ** 2 + ((r[1] ?? 0) - (truth[k]?.[1] ?? 0)) ** 2,
        0,
      ) / T,
    )
  const path = (rows: number[][]) => ({
    x: rows.map((r) => r[0] ?? Number.NaN),
    y: rows.map((r) => r[1] ?? Number.NaN),
  })
  const truePath = useMemo(() => path(truth), [truth])
  const observed = useMemo(() => path(obs), [obs])
  // The filter's path: the updated estimates so far, ending at the prediction while it waits for y_t.
  const filterRows =
    phase === 'smooth' ? run.mean : [...run.mean.slice(0, t), (phase === 'predict' ? run.pred[t] : run.mean[t]) ?? []]
  const filterPath = path(filterRows)
  const predicted = phase === 'smooth' ? NONE : ellipse(run.pred[t] ?? [], positionCov(run.predCov, t))
  const updated = phase === 'update' ? ellipse(run.mean[t] ?? [], positionCov(run.cov, t)) : NONE
  const smoothed = phase === 'smooth' ? path(run.smooth.slice(t)) : NONE
  const smoothedEllipse = phase === 'smooth' ? ellipse(run.smooth[t] ?? [], positionCov(run.smoothCov, t)) : NONE
  const seen = phase === 'update' ? path([obs[t] ?? []]) : NONE
  // Axes held per seed: the track and its observations with a margin for the ellipses.
  const box = useMemo(() => {
    const xs = [...truePath.x, ...observed.x]
    const ys = [...truePath.y, ...observed.y]
    return {
      x: padRange(extentOf(xs) ?? [-1, 1], 0.1) as Range,
      y: padRange(extentOf(ys) ?? [-1, 1], 0.1) as Range,
    }
  }, [truePath, observed])
  const xRange = useHeldRange(box.x, String(seed))
  const yRange = useHeldRange(box.y, String(seed))
  const P = positionCov(phase === 'smooth' ? run.smoothCov : phase === 'update' ? run.cov : run.predCov, t)
  const nu = run.innovation[t] ?? [Number.NaN, Number.NaN]
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'observations', x: observed.x, y: observed.y, colour: tk.muted, size: 5, opacity: 0.7 }]),
          lines([
            { name: 'true path', x: truePath.x, y: truePath.y, colour: tk.tab0 },
            { name: 'Kalman filter', x: filterPath.x, y: filterPath.y, colour: tk.tab1 },
            { name: 'predicted 2σ', x: predicted.x, y: predicted.y, colour: tk.tab1, dash: 'dashed' },
            { name: 'updated 2σ', x: updated.x, y: updated.y, colour: tk.tab1 },
            { name: 'RTS smoother', x: smoothed.x, y: smoothed.y, colour: tk.tab2 },
            { name: 'smoothed 2σ', x: smoothedEllipse.x, y: smoothedEllipse.y, colour: tk.tab2 },
          ]),
          ...(seen.x.length ? [points([{ name: 'y_t', x: seen.x, y: seen.y, colour: tk.fg, size: 9 }])] : []),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x', limits: xRange }, y: { label: 'y', limits: yRange } },
      ),
    [observed, truePath, filterPath, predicted, updated, smoothed, smoothedEllipse, seen, xRange, yRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kalman filter and RTS smoother"
      purpose="The filter alternates a prediction from the motion model with an update from each observation; the smoother then runs back from the end and also uses the later observations, so its ellipses are smaller."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · model" columns={3}>
            <NumberField
              label="log₁₀ process noise q"
              value={logQ}
              onChange={(v) => set({ logQ: v })}
              min={-4}
              max={0}
              step={0.25}
            />
            <NumberField
              label="log₁₀ observation noise r"
              value={logR}
              onChange={(v) => set({ logR: v })}
              min={-1}
              max={1.5}
              step={0.25}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} integer />
          </ControlPanel>
          <ControlPanel title="2 · steps" columns={1}>
            <Player
              controller={playback}
              stamp={(p) => {
                const k = kalmanPhase(p, T)
                return `t = ${k.t + 1} · ${k.phase}`
              }}
            />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'step', value: `${phase} at t = ${t + 1}` },
        { label: 'position variance tr P', value: fmt((P[0]?.[0] ?? 0) + (P[1]?.[1] ?? 0)) },
        {
          label: 'innovation y_t − Hμ_{t|t−1}',
          value: phase === 'update' ? `(${fmt(nu[0] ?? Number.NaN)}, ${fmt(nu[1] ?? Number.NaN)})` : '–',
        },
        { label: 'filter RMSE', value: fmt(rmse(run.mean)) },
        { label: 'smoother RMSE', value: fmt(rmse(run.smooth)) },
        { label: 'raw observation RMSE', value: fmt(rmse(obs)) },
        { label: 'log p(y)', value: fmt(run.logLikelihood) },
      ]}
      caption="A target moving with nearly constant velocity, observed with noise of variance r in each coordinate (omai-engine's simulateStateSpace, kalmanFilter and rtsSmoother). Play or step: at each t the filter predicts the position from the motion model (dashed 2σ ellipse, which grows), then sees y_t (ink) and updates (solid ellipse, which shrinks). After t = 40 the RTS smoother runs back from the end; its ellipses are smallest in the middle of the track, where there are observations on both sides. With small q the filter trusts its motion model and smooths hard; with large q it follows the observations."
    >
      <ResponsiveChart aspect={720 / 420} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. ARMA processes: stationarity triangle, series, ACF and PACF.

/** The fewest values the sample ACF is drawn from. */
const MIN_ACF = 30
const ARMA_N = 300
const ARMA_BURN = 200
const LAGS = 24
const LAG_X = steps(LAGS)
/** Where a non-stationary series counts as overflowed. */
const OVERFLOW = 1e6

const TRIANGLE: [number, number][] = [
  [-2, -1],
  [0, 1],
  [2, -1],
]
const CIRCLE = {
  x: Array.from({ length: 121 }, (_, i) => Math.cos((2 * Math.PI * i) / 120)),
  y: Array.from({ length: 121 }, (_, i) => Math.sin((2 * Math.PI * i) / 120)),
}
const PARABOLA = (() => {
  const u = steps(81, 0).map((i) => -2 + i / 20)
  return { x: u, y: u.map((v) => -(v * v) / 4) }
})()

/** Roots of 1 + a₁z + a₂z² (linear when a₂ = 0, none when both vanish), as real and imaginary parts. */
function rootsOf(a1: number, a2: number): { re: number[]; im: number[] } {
  const c = [1, a1, a2]
  while (c.length > 1 && Math.abs(c[c.length - 1] ?? 0) < 1e-12) c.pop()
  if (c.length < 2) return { re: [], im: [] }
  const r = polyroots(c)
  const im = toFlat(r.im)
  return { re: Array.from(toFlat(r.re)), im: Array.from(im, (v) => (Math.abs(v) < 1e-12 ? 0 : v)) }
}
const minModulus = (r: { re: number[]; im: number[] }) =>
  r.re.length ? Math.min(...r.re.map((re, i) => Math.hypot(re, r.im[i] ?? 0))) : Infinity

export function ArmaSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams({ phi1: 0.5, phi2: 0.3, theta: 0, seed: 2, theory: true as boolean })
  const { phi1, phi2, theta, seed, theory } = s
  const n = ARMA_N
  const stationary = isStationary([phi1, phi2])
  // The filter (1 + θB) / (1 − φ₁B − φ₂B²) on Gaussian noise; a stationary series drops a burn-in, an explosive one
  // starts from rest and is drawn until it overflows.
  const sim = useMemo(() => {
    const burn = stationary ? ARMA_BURN : 0
    const e = toFlat(new Generator(keyFromPath(0, 'arma', seed)).normal([n + burn]))
    const raw = Array.from(toFlat(lfilter([1, theta], [1, -phi1, -phi2], e))).slice(burn)
    const at = raw.findIndex((v) => !Number.isFinite(v) || Math.abs(v) > OVERFLOW)
    return { x: raw.map((v, i) => (at >= 0 && i >= at ? Number.NaN : v)), divergedAt: at >= 0 ? at + 1 : null }
  }, [phi1, phi2, theta, seed, stationary, n])
  const xs = sim.x
  const rho = useMemo(
    () => (stationary ? Array.from(armaAcf([phi1, phi2], [theta], LAGS)).slice(1) : []),
    [phi1, phi2, theta, stationary],
  )
  const playback = useOpenAtEnd(n + 1, sim)
  const t = playback.frame
  // The sample ACF and PACF of the first t values (none below MIN_ACF).
  const frame = useMemo(() => {
    if (!stationary || t < MIN_ACF) return null
    const seen = xs.slice(0, t)
    return {
      acf: Array.from(acf(seen, LAGS).acf).slice(1),
      pacf: Array.from(pacf(seen, LAGS, 'yule-walker-mle')).slice(1),
      band: 1.96 / Math.sqrt(t),
    }
  }, [xs, t, stationary])
  const arRoots = rootsOf(-phi1, -phi2)
  const maRoots = rootsOf(theta, 0)
  const yRange = useMemo((): Range => padRange(extentOf(xs.filter(Number.isFinite)) ?? [-1, 1], 0.05), [xs])
  const rootRange = useMemo((): Range => {
    const all = [...arRoots.re, ...arRoots.im, ...maRoots.re, ...maRoots.im].map(Math.abs).filter(Number.isFinite)
    const m = Math.max(1.2, ...all.map((v) => Math.min(v, 6))) * 1.1
    return [-m, m]
  }, [arRoots, maRoots])

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons([{ name: 'stationary region', points: TRIANGLE, colour: tk.muted, opacity: 0.12, edges: false }]),
          lines([
            { name: 'complex roots below', x: PARABOLA.x, y: PARABOLA.y, colour: tk.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        { figure: fig, x: { label: 'φ₁', limits: [-2.2, 2.2] }, y: { label: 'φ₂', limits: [-1.2, 1.2] } },
      ),
    [tk],
  )
  const buildRoots = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'unit circle', x: CIRCLE.x, y: CIRCLE.y, colour: tk.muted, width: 1 }]),
          points([
            { name: 'AR roots', x: arRoots.re, y: arRoots.im, colour: tk.tab0, size: 9 },
            { name: 'MA roots', x: maRoots.re, y: maRoots.im, colour: tk.tab1, size: 9 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'Re z', limits: rootRange },
          y: { label: 'Im z', limits: rootRange },
        },
      ),
    [arRoots, maRoots, rootRange, tk],
  )
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'x', x: steps(t), y: xs.slice(0, t), colour: tk.tab0 }]),
          ...(t > 0 ? [points([{ name: 'x_t', x: [t], y: [xs[t - 1] ?? Number.NaN], colour: tk.tab0, size: 7 }])] : []),
        ],
        { figure: fig, legend: false, x: { label: 't', limits: [0, n] }, y: { label: 'x_t', limits: yRange } },
      ),
    [xs, t, n, yRange, tk],
  )
  const buildAcf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(frame ? [polygons(barShapes(LAG_X, frame.acf, 0.5, 'sample ACF', tk.tab0))] : []),
          lines([
            ...(theory && stationary ? [{ name: 'theoretical ACF', x: LAG_X, y: rho, colour: tk.tab2 }] : []),
            ...(frame
              ? [
                  {
                    name: '±1.96/√t',
                    x: [0.5, LAGS + 0.5, Number.NaN, 0.5, LAGS + 0.5],
                    y: [frame.band, frame.band, Number.NaN, -frame.band, -frame.band],
                    colour: tk.muted,
                    dash: 'dashed' as const,
                    width: 1,
                  },
                ]
              : []),
          ]),
          ...(frame ? [points([{ name: 'sample PACF', x: LAG_X, y: frame.pacf, colour: tk.tab1, size: 7 }])] : []),
        ],
        {
          figure: fig,
          x: { label: 'lag', limits: [0.5, LAGS + 0.5] },
          y: { label: 'autocorrelation', limits: [-1, 1] },
        },
      ),
    [frame, theory, stationary, rho, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ARMA processes and their autocorrelations"
      purpose="Inside the triangle the AR(2) is stationary: both AR roots lie outside the unit circle, its ACF decays and its PACF cuts off after lag 2."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · model" columns={3}>
            <NumberField label="φ₁" value={phi1} onChange={(v) => set({ phi1: v })} min={-2} max={2} step={0.01} />
            <NumberField label="φ₂" value={phi2} onChange={(v) => set({ phi2: v })} min={-1} max={1} step={0.01} />
            <NumberField
              label="θ₁ (MA)"
              value={theta}
              onChange={(v) => set({ theta: v })}
              min={-0.95}
              max={0.95}
              step={0.05}
            />
          </ControlPanel>
          <ControlPanel title="2 · sample and reveal" columns={2}>
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} integer />
            <Toggle label="theoretical ACF" value={theory} onChange={(v) => set({ theory: v })} />
          </ControlPanel>
          <ControlPanel title="3 · time" columns={1}>
            <Player controller={playback} stamp={(k) => `t = ${k}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'stationary', value: stationary ? 'yes' : 'no' },
        { label: 'smallest AR root modulus', value: fmt(minModulus(arRoots)) },
        { label: 'MA invertible', value: minModulus(maRoots) > 1 ? 'yes' : 'no' },
        { label: 'values in the sample ACF', value: frame ? t : `– (fewer than ${MIN_ACF})` },
        ...(sim.divergedAt !== null ? [{ label: 'series passed 10⁶ at', value: `t = ${sim.divergedAt}` }] : []),
      ]}
      caption="Drag the point in the (φ₁, φ₂) plane (the shaded triangle is the stationary region). The AR polynomial 1 − φ₁z − φ₂z² is stationary inside the triangle, where both its roots (right panel) lie outside the unit circle; below the parabola φ₁² + 4φ₂ = 0 the roots are complex and the ACF oscillates. Outside the triangle the series starts from rest, explodes and is drawn until it passes 10⁶, and no ACF is drawn. The figure opens with all 300 values, since the ACF and PACF are read from the whole sample; play to watch the series unfold: the sample ACF (bars) and PACF (points) are computed from the values so far, so they settle towards the theoretical ACF as t grows. Dashed lines are the ±1.96/√t white-noise band."
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart
          aspect={360 / 280}
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[[phi1, phi2]]}
              constrain={inBox([-2, 2], [-1, 1])}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ phi1: Math.round(q[0] * 100) / 100, phi2: Math.round(q[1] * 100) / 100 })
              }}
              colour={tk.tab0}
              labels={['(φ₁, φ₂)']}
            />
          }
        />
        <ResponsiveChart aspect={360 / 280} build={buildRoots} />
        <ResponsiveChart aspect={360 / 280} build={buildSeries} />
        <ResponsiveChart aspect={360 / 280} build={buildAcf} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Holt–Winters forecasts.

const PERIOD = 12
const HW_N = 72
const HW_H = 24
const SEASON = Array.from({ length: PERIOD }, (_, j) => 1 + 0.25 * Math.sin((2 * Math.PI * j) / PERIOD))
const HW_DATA = (() => {
  const e = toFlat(new Generator(keyFromPath(0, 'holt-winters')).normal([HW_N]))
  // A trending level with a multiplicative season: the season's swing grows with the level.
  return steps(HW_N, 0).map((t) => (20 + 0.4 * t) * (SEASON[t % PERIOD] ?? 1) + 1.5 * (e[t] ?? 0))
})()

type Seasonality = 'mul' | 'add'
type TrendKind = 'add' | 'damped'
const SEASON_OPTIONS: { value: Seasonality; label: string }[] = [
  { value: 'mul', label: 'multiplicative' },
  { value: 'add', label: 'additive' },
]
const TREND_OPTIONS: { value: TrendKind; label: string }[] = [
  { value: 'add', label: 'additive' },
  { value: 'damped', label: 'damped' },
]

/** Forecast origins from two seasons of data to the end. */
const ORIGINS = steps(HW_N - 2 * PERIOD + 1, 2 * PERIOD)
const HW_T = steps(HW_N, 0)
/** Paths simulated for the interval of a model with a multiplicative part (no closed form). */
const HW_PATHS = 400

/**
 * Classical starting states from the first two seasons: the level is the first season's mean, the trend the change
 * of the seasonal means per step, and the season the first season's values against the level (ratios or
 * differences).
 */
function startingStates(seasonal: Seasonality) {
  const mean = (a: number[]) => a.reduce((acc, v) => acc + v, 0) / a.length
  const first = HW_DATA.slice(0, PERIOD)
  const second = HW_DATA.slice(PERIOD, 2 * PERIOD)
  const level0 = mean(first)
  const trend0 = (mean(second) - level0) / PERIOD
  const seasonal0 = first.map((v) => (seasonal === 'mul' ? v / level0 : v - level0))
  return { level0, trend0, seasonal0 }
}

/** The quantile q of sorted values (linear interpolation). */
const quantile = (sorted: number[], q: number) => {
  const i = q * (sorted.length - 1)
  const lo = Math.floor(i)
  return (sorted[lo] ?? 0) + (i - lo) * ((sorted[Math.min(lo + 1, sorted.length - 1)] ?? 0) - (sorted[lo] ?? 0))
}

export function HoltWintersSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams({
    seasonal: 'mul' as Seasonality,
    trend: 'add' as TrendKind,
    alpha: 0.3,
    betaStar: 0.1,
    gammaStar: 0.2,
    phi: 0.95,
  })
  const { seasonal, trend, alpha, betaStar, gammaStar, phi } = s
  const spec = useMemo(
    (): EtsSpec => ({ error: 'add', trend: 'add', damped: trend === 'damped', seasonal, period: PERIOD }),
    [trend, seasonal],
  )
  // omai's ETS weights (statsmodels' convention): β = αβ*, γ = (1 − α)γ*.
  const params = useMemo(
    () => ({
      alpha,
      beta: alpha * betaStar,
      gamma: (1 - alpha) * gammaStar,
      ...(trend === 'damped' ? { phi } : {}),
      ...startingStates(seasonal),
    }),
    [alpha, betaStar, gammaStar, phi, trend, seasonal],
  )
  // One filter per forecast origin: the model sees data[0 … origin − 1] and forecasts HW_H steps on from there.
  const fits = useMemo(
    () =>
      ORIGINS.map((origin, k) => {
        const run = etsFilter(HW_DATA.slice(0, origin), spec, params)
        const fit: EtsFit = {
          spec,
          params,
          logLikelihood: run.logLikelihood,
          sigma2: run.sigma2,
          nparams: 0,
          aic: Number.NaN,
          bic: Number.NaN,
          nobs: origin,
          final: run.final,
          converged: true,
          iterations: 0,
        }
        const forecast = etsForecast(fit, HW_H)
        const closed = forecast.intervals?.[0]
        // A multiplicative season has no closed-form interval: the 2.5% and 97.5% points of simulated futures.
        const simulated = closed
          ? null
          : (() => {
              const paths = etsSimulate(fit, HW_H, HW_PATHS, keyFromPath(0, 'holt-winters/paths', k))
              const at = (h: number) => paths.map((p) => p[h] ?? Number.NaN).sort((a, b) => a - b)
              return {
                lower: steps(HW_H, 0).map((h) => quantile(at(h), 0.025)),
                upper: steps(HW_H, 0).map((h) => quantile(at(h), 0.975)),
              }
            })()
        return {
          fitted: Array.from(run.fitted),
          sse: run.sigma2 * origin,
          sigma2: run.sigma2,
          forecast: forecast.mean,
          lower: closed?.lower ?? simulated?.lower ?? [],
          upper: closed?.upper ?? simulated?.upper ?? [],
          simulatedInterval: !closed,
        }
      }),
    [spec, params],
  )
  const playback = usePlayback(ORIGINS.length, { fps: 60 })
  const k = Math.min(playback.frame, ORIGINS.length - 1)
  const origin = ORIGINS[k] ?? 2 * PERIOD
  const fit = fits[k] ?? fits[0]
  const yRange = useMemo((): Range => {
    const all = [...HW_DATA, ...fits.flatMap((f) => [...f.upper, ...f.lower])].filter(Number.isFinite)
    return [Math.min(0, ...all), Math.max(...all)]
  }, [fits])
  const [fitting, setFitting] = useState(false)
  const fitByLikelihood = () => {
    setFitting(true)
    // Let the button show that it is working before the fit blocks the page.
    setTimeout(() => {
      const best = etsFit(HW_DATA, spec).params
      const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, Number.isFinite(v) ? v : lo))
      const a = clamp(best.alpha, 0.01, 1)
      set({
        alpha: a,
        betaStar: clamp((best.beta ?? alpha * betaStar) / a, 0, 1),
        gammaStar: clamp((best.gamma ?? (1 - alpha) * gammaStar) / Math.max(1e-9, 1 - a), 0, 1),
        ...(best.phi !== undefined ? { phi: clamp(best.phi, 0.8, 1) } : {}),
      })
      setFitting(false)
    }, 0)
  }
  const future = steps(HW_H, origin)
  const seenT = steps(origin, 0)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            { name: '95% interval', x: future, lower: fit.lower, upper: fit.upper, colour: tk.tab1, opacity: 0.18 },
          ]),
          lines([
            { name: 'data', x: HW_T, y: HW_DATA, colour: tk.muted, opacity: 0.7, width: 1 },
            { name: 'data seen', x: seenT, y: HW_DATA.slice(0, origin), colour: tk.tab3, markers: true },
            { name: 'one-step forecasts', x: seenT, y: fit.fitted, colour: tk.tab0 },
            { name: 'forecast', x: future, y: fit.forecast, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 't', limits: [0, HW_N + HW_H] },
          y: { label: 'y', limits: yRange },
        },
      ),
    [future, seenT, origin, fit, yRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Holt–Winters forecasts"
      purpose="Level, trend and season are updated by exponential smoothing; the forecast extends them with an interval that widens with the horizon."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · structure" columns={2}>
            <Choice label="season" value={seasonal} options={SEASON_OPTIONS} onChange={(v) => set({ seasonal: v })} />
            <Choice label="trend" value={trend} options={TREND_OPTIONS} onChange={(v) => set({ trend: v })} />
          </ControlPanel>
          <ControlPanel title="2 · smoothing" columns={4}>
            <NumberField
              label="α (level)"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.01}
              max={1}
              step={0.01}
            />
            <NumberField
              label="β* (trend)"
              value={betaStar}
              onChange={(v) => set({ betaStar: v })}
              min={0}
              max={1}
              step={0.01}
            />
            <NumberField
              label="γ* (season)"
              value={gammaStar}
              onChange={(v) => set({ gammaStar: v })}
              min={0}
              max={1}
              step={0.01}
            />
            {trend === 'damped' && (
              <NumberField
                label="φ (damping)"
                value={phi}
                onChange={(v) => set({ phi: v })}
                min={0.8}
                max={1}
                step={0.005}
              />
            )}
          </ControlPanel>
          <div>
            <button
              type="button"
              className="rounded-md border px-3 py-1 text-sm hover:bg-muted disabled:opacity-50"
              onClick={fitByLikelihood}
              disabled={fitting}
            >
              {fitting ? 'Fitting…' : 'Fit α, β*, γ* by maximum likelihood'}
            </button>
          </div>
          <ControlPanel title="3 · forecast origin" columns={1}>
            <Player controller={playback} stamp={(p) => `t = ${ORIGINS[p] ?? ''}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'forecast origin', value: `t = ${origin} (${fmt(origin / PERIOD)} seasons seen)` },
        { label: 'SSE', value: fmt(fit.sse) },
        { label: 'σ̂', value: fmt(Math.sqrt(fit.sigma2)) },
        { label: 'α, β*, γ*', value: `${fmt(alpha)}, ${fmt(betaStar)}, ${fmt(gammaStar)}` },
        ...(fit.simulatedInterval ? [{ label: 'intervals', value: `${HW_PATHS} simulated futures` }] : []),
      ]}
      caption="A trending series whose seasonal swing grows with its level. The multiplicative model captures the growing swing; the additive one leaves it in the residuals, so its SSE is larger. Both are omai-engine ETS models with additive errors (etsFilter), started from the first two seasons; the forecast is etsForecast, its 95% interval closed-form for the additive model and the 2.5% and 97.5% points of simulated futures (etsSimulate) for the multiplicative one. The interval widens with the horizon as the level, trend and season uncertainties accumulate. Play to move the forecast origin: the model sees only the data before it (the rest is grey), and the forecast from two seasons is poorer than from six. The fit button runs etsFit (maximum likelihood, which for additive errors minimises the one-step SSE, with the starting states fitted too) on the whole series and copies α, β* and γ* into the fields."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. GARCH volatility clustering.

/** Steps between the ACFs the player shows, and the fewest returns they are drawn from. */
const GARCH_EVERY = 10
const GARCH_MIN = 40
const GARCH_N = 1000
const GARCH_BURN = 200
const GARCH_LAGS = 30
const GARCH_LAG_X = steps(GARCH_LAGS)
const GARCH_SPEC = { mean: 'zero', p: 1, q: 1 } as const

export function GarchSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams({ persistence: 0.97, alpha: 0.1, seed: 3 })
  const { persistence, seed } = s
  const a = Math.min(s.alpha, persistence)
  const n = GARCH_N
  // ω = 1 − (α + β) keeps the unconditional variance at 1.
  const garch = useMemo(
    () => ({ mu: 0, omega: 1 - persistence, alpha: [a], gamma: [] as number[], beta: [persistence - a] }),
    [persistence, a],
  )
  const sim = useMemo(() => {
    const r = Array.from(garchSimulate(keyFromPath(0, 'garch', seed), n, GARCH_SPEC, garch, GARCH_BURN))
    const sd = Array.from(garchVariance(r, GARCH_SPEC, garch), Math.sqrt)
    return { r, sd }
  }, [seed, garch, n])
  const { r, sd } = sim
  const playback = useOpenAtEnd(n + 1, sim)
  const t = playback.frame
  // The ACFs of the returns seen so far, every GARCH_EVERY steps (none below GARCH_MIN values).
  const at = Math.floor(t / GARCH_EVERY) * GARCH_EVERY
  const frame = useMemo(() => {
    if (at < GARCH_MIN) return null
    const seen = r.slice(0, at)
    return {
      acf: Array.from(acf(seen, GARCH_LAGS).acf).slice(1),
      acf2: Array.from(
        acf(
          seen.map((v) => v * v),
          GARCH_LAGS,
        ).acf,
      ).slice(1),
      band: 1.96 / Math.sqrt(at),
    }
  }, [r, at])
  const acfRange = useHeldRange(
    frame
      ? [
          Math.min(-0.1, ...frame.acf, ...frame.acf2, -frame.band) - 0.05,
          Math.max(0.2, ...frame.acf, ...frame.acf2, frame.band) + 0.05,
        ]
      : [-0.15, 0.25],
    `${persistence}-${a}-${seed}`,
  )
  const rRange = useMemo((): Range => {
    const m = Math.max(...r.map(Math.abs), ...sd.map((v) => 2 * v)) * 1.05
    return [-m, m]
  }, [r, sd])
  const p = persistence
  const denom = 1 - p * p - 2 * a * a
  // The kurtosis of a GARCH(1,1) with Gaussian shocks, 3(1 − (α + β)²) / (1 − (α + β)² − 2α²), infinite when the
  // fourth moment does not exist.
  const kurtosis = denom > 0 ? (3 * (1 - p * p)) / denom : Infinity
  const seen = r.slice(0, t)
  const m2 = seen.reduce((acc, v) => acc + v * v, 0) / Math.max(1, t)
  const m4 = seen.reduce((acc, v) => acc + v ** 4, 0) / Math.max(1, t)
  const x = steps(t)
  const upper = sd.slice(0, t).map((v) => 2 * v)
  const buildReturns = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'returns', x, y: seen, colour: tk.tab0, width: 1, opacity: 0.45 },
            {
              name: '±2σ_t',
              x: [...x, Number.NaN, ...x],
              y: [...upper, Number.NaN, ...upper.map((v) => -v)],
              colour: tk.tab1,
            },
          ]),
        ],
        { figure: fig, x: { label: 't', limits: [0, n] }, y: { label: 'r_t', limits: rRange } },
      ),
    [x, seen, upper, n, rRange, tk],
  )
  const buildAcf = useCallback(
    (fig: Figure) =>
      cartesian(
        frame
          ? [
              polygons(barShapes(GARCH_LAG_X, frame.acf, 0.5, 'ACF of r', tk.tab0)),
              lines([
                { name: 'ACF of r²', x: GARCH_LAG_X, y: frame.acf2, colour: tk.tab1, markers: true },
                {
                  name: '±1.96/√t',
                  x: [0.5, GARCH_LAGS + 0.5, Number.NaN, 0.5, GARCH_LAGS + 0.5],
                  y: [frame.band, frame.band, Number.NaN, -frame.band, -frame.band],
                  colour: tk.muted,
                  dash: 'dashed',
                  width: 1,
                },
              ]),
            ]
          : [],
        { figure: fig, x: { label: 'lag', limits: [0.5, GARCH_LAGS + 0.5] }, y: { label: 'ACF', limits: acfRange } },
      ),
    [frame, acfRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="GARCH(1,1) volatility clustering"
      purpose="Returns are uncorrelated, but their squares are not: large moves cluster, and the tails are heavier than normal."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · model" columns={3}>
            <NumberField
              label="persistence α + β"
              value={persistence}
              onChange={(v) => set({ persistence: v })}
              min={0}
              max={0.995}
              step={0.005}
            />
            <NumberField
              label="α (reaction)"
              value={s.alpha}
              onChange={(v) => set({ alpha: v })}
              min={0}
              max={0.3}
              step={0.01}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} integer />
          </ControlPanel>
          <ControlPanel title="2 · time" columns={1}>
            <Player controller={playback} stamp={(k) => `t = ${k}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'β', value: fmt(persistence - a) },
        { label: 'sample kurtosis (so far)', value: t > 1 ? fmt(m4 / (m2 * m2)) : '–' },
        { label: 'theoretical kurtosis', value: Number.isFinite(kurtosis) ? fmt(kurtosis) : '∞' },
      ]}
      caption="ω = 1 − (α + β) keeps the unconditional variance at 1 (omai-engine's garchSimulate after 200 burn-in steps, σ_t from garchVariance). The top panel shows returns with ±2σ_t; the bottom compares the autocorrelations of r_t (near zero) and r_t² (slowly decaying, at a rate set by the persistence). With α = 0 the variance is constant and both ACFs vanish. The figure opens with all 1000 returns, since volatility clustering and the ACF of r² need the whole series; play to watch the series unfold: the ACFs are computed from the returns so far (from 40 values), so the slow decay of the ACF of r² emerges as calm and turbulent stretches accumulate."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.6} build={buildReturns} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildAcf} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. EM for a linear-Gaussian state-space model.

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const NO_EM: EmFitResult = { input: { a0: Number.NaN }, y: [], history: [] }
const EM_STEPS = steps(EM_ITERATIONS + 1, 0)

export function EmSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams({ a0: 0.3 })
  const { a0 } = s
  // 150 EM iterations take seconds: they run in a worker, and the last finished run stays drawn while a new one goes.
  const stages = useMemo(
    () => [
      workerStage<unknown, EmFitResult>({
        name: 'running EM',
        createWorker: () => new Worker(new URL('./em.worker.ts', import.meta.url), { type: 'module' }),
        input: (): EmFitInput => ({ a0 }),
      }),
    ],
    [a0],
  )
  const job = useJob<EmFitResult>({ stages, inputs: [a0] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined, NO_EM)
  const stale = job.phase === 'running'
  const count = Math.max(1, result.history.length)
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const k = Math.min(playback.frame, count - 1)
  const now = result.history[k]
  const T = result.y.length
  const times = useMemo(() => steps(T), [T])
  // The smoothed state under the model of the shown iteration.
  const smoothed = useMemo(() => {
    if (!now || T === 0) return []
    const model = emModel(now.A, now.Q, now.R)
    return Array.from(
      toFlat(
        rtsSmoother(
          model,
          kalmanFilter(
            model,
            result.y.map((v) => [v]),
          ),
        ).means,
      ),
    )
  }, [now, result, T])
  const yRange = useHeldRange(padRange(extentOf(result.y) ?? [-1, 1], 0.05), String(T))
  const series = (pick: (h: EmFitResult['history'][number]) => number) => result.history.map(pick)
  const traces = useMemo(
    () => [
      { name: 'log p(y)', y: series((h) => h.logLik), colour: tk.tab0 },
      { name: 'A', y: series((h) => h.A), colour: tk.tab1 },
      { name: 'Q', y: series((h) => h.Q), colour: tk.tab2 },
      { name: 'R', y: series((h) => h.R), colour: tk.tab3 },
    ],
    // series reads result
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [result, tk],
  )
  const buildState = useCallback(
    (fig: Figure) =>
      cartesian(
        T === 0
          ? []
          : [
              points([{ name: 'observations', x: times, y: result.y, colour: tk.muted, size: 4, opacity: 0.6 }]),
              lines([{ name: 'smoothed state', x: times, y: smoothed, colour: tk.tab0, opacity: stale ? 0.4 : 1 }]),
            ],
        { figure: fig, x: { label: 't', limits: [1, Math.max(2, T)] }, y: { label: 'y, E[z_t | y]', limits: yRange } },
      ),
    [T, times, result, smoothed, yRange, stale, tk],
  )
  const buildTrace = (trace: (typeof traces)[number]) => (fig: Figure) => {
    const finite = trace.y.filter(Number.isFinite)
    const range = padRange(extentOf(finite) ?? [0, 1], 0.08)
    return cartesian(
      finite.length
        ? [
            lines([
              {
                name: trace.name,
                x: EM_STEPS.slice(0, trace.y.length),
                y: trace.y,
                colour: trace.colour,
                opacity: stale ? 0.4 : 1,
              },
            ]),
            points([{ name: 'shown', x: [k], y: [trace.y[k] ?? Number.NaN], colour: tk.fg, size: 7 }]),
          ]
        : [],
      {
        figure: fig,
        legend: false,
        x: { label: 'EM step', limits: [0, EM_ITERATIONS] },
        y: { label: trace.name, limits: range },
      },
    )
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EM for a state-space model"
      purpose="Each EM step smooths with the current model and re-estimates A, Q and R from the smoothed moments; the likelihood never falls."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · start" columns={1}>
            <NumberField
              label="starting A"
              value={a0}
              onChange={(v) => set({ a0: v })}
              min={-0.9}
              max={0.99}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · EM steps" columns={1}>
            <Player controller={playback} stamp={(i) => `step ${i}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        ...(stale ? [{ label: 'EM', value: `running, ${Math.round(job.progress * 100)}%` }] : []),
        { label: 'log p(y)', value: fmt(now?.logLik ?? Number.NaN) },
        { label: 'A', value: fmt(now?.A ?? Number.NaN) },
        { label: 'Q', value: fmt(now?.Q ?? Number.NaN) },
        { label: 'R', value: fmt(now?.R ?? Number.NaN) },
      ]}
      caption={`200 observations of an AR(1) state (A = ${EM_TRUTH.A}, Q = ${EM_TRUTH.Q}) seen through noise of variance R = ${EM_TRUTH.R}, with C fixed at 1 (otherwise the scale of the state is not identified). omai-engine's emAlgorithm runs 150 steps from Q = 1, R = 3 in a worker. Scrub the steps: the smoothed state under the current model (rtsSmoother) tightens around the data as A rises towards its maximum-likelihood value; the small panels trace log p(y), A, Q and R.`}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildState} />
        <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
          {traces.map((trace) => (
            <div key={trace.name} className="min-w-0">
              <ResponsiveChart aspect={1.3} build={buildTrace(trace)} group="em-trace" />
            </div>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 6. Seasonal decomposition by STL.

const STL_N = 96
const STL_DATA = (() => {
  const e = toFlat(new Generator(keyFromPath(0, 'stl')).normal([STL_N]))
  return steps(STL_N, 0).map((t) => 5 + 3 * Math.sin(t / 15) + 2 * Math.sin((2 * Math.PI * t) / 12) + 0.6 * (e[t] ?? 0))
})()
const STL_X = steps(STL_N, 0)
const STL_Y_RANGE = padRange(extentOf(STL_DATA) ?? [0, 1], 0.05)

export function StlSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams({ span: 7 })
  // The seasonal smoother's length must be odd.
  const span = Math.max(7, 2 * Math.floor(s.span / 2) + 1)
  const d = useMemo(() => stl(STL_DATA, { period: 12, seasonal: span }), [span])
  const seasonalRange = useHeldRange(padRange(extentOf(d.seasonal) ?? [-1, 1], 0.05))
  const residRange = useHeldRange(padRange(extentOf(d.resid) ?? [-1, 1], 0.05))
  const buildTrend = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'y', x: STL_X, y: STL_DATA, colour: tk.muted, opacity: 0.7, width: 1 },
            { name: 'trend', x: STL_X, y: [...d.trend], colour: tk.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 't', limits: [0, STL_N - 1] }, y: { label: 'y, trend', limits: STL_Y_RANGE } },
      ),
    [d, tk],
  )
  const buildSeasonal = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'seasonal', x: STL_X, y: [...d.seasonal], colour: tk.tab1 }])], {
        figure: fig,
        x: { label: 't', limits: [0, STL_N - 1] },
        y: { label: 'seasonal', limits: seasonalRange },
      }),
    [d, seasonalRange, tk],
  )
  const buildResid = useCallback(
    (fig: Figure) =>
      cartesian([polygons(barShapes(STL_X, [...d.resid], 0.6, 'remainder', tk.tab2))], {
        figure: fig,
        x: { label: 't', limits: [-0.5, STL_N - 0.5] },
        y: { label: 'remainder', limits: residRange },
      }),
    [d, residRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Seasonal-trend decomposition by loess"
      purpose="STL splits a series into a smooth trend, a seasonal pattern that may drift, and a remainder; the seasonal span sets how fast the pattern may drift."
      controls={
        <ControlPanel title="1 · smoothing" columns={1}>
          <NumberField
            label="seasonal span (odd)"
            value={span}
            onChange={(v) => set({ span: v })}
            min={7}
            max={51}
            step={2}
            integer
          />
        </ControlPanel>
      }
      caption="A slow wave plus a period-12 season plus noise, decomposed by omai-engine's stl. A short seasonal span lets the seasonal pattern change from year to year and absorb some noise; a long span forces it towards one fixed pattern."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildTrend} group="stl" />
        <ResponsiveChart aspect={720 / 150} narrowAspect={2.4} build={buildSeasonal} group="stl" />
        <ResponsiveChart aspect={720 / 150} narrowAspect={2.4} build={buildResid} group="stl" />
      </div>
    </FigureFrame>
  )
}
