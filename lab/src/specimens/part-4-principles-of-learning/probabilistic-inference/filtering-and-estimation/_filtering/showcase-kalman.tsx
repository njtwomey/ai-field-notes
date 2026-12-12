/**
 * Kalman filter and RTS smoother tracking a target in the plane (omai-engine/dynamics/filtering: `simulateStateSpace`,
 * `kalmanFilter`, `rtsSmoother`, `nees`), played step by step: the prior, each filter step, then the smoother's pass
 * back, with the current measurement draggable.
 */
import { useCallback, useMemo, useState } from 'react'
import { chi2 } from 'omai-engine/dists'
import {
  kalmanFilter,
  nees,
  rtsSmoother,
  simulateStateSpace,
  type LinearGaussianModel,
} from 'omai-engine/dynamics/filtering'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { keyFromPath } from 'omai-engine/random'
import { item, matmul, reshape, toFlat, type TensorLike, type Value } from 'omai-engine/tensor'
import { cartesian, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'

const f3 = (v: number) => formatNumber(Number(v.toPrecision(3)))
type P2 = [number, number]

const T = 40
const DROPOUT = { from: 16, to: 26 } // steps t = 16 … 25 (1-based) have no measurement when dropouts are on
const TRUE_Q = 0.05
const TRUE_SD = 1.5
const INITIAL = [0, 0, 1, 0.6]

/**
 * Constant-velocity motion with unit time step: state (x, y, vx, vy), the position measured with noise sd `sd`, and
 * discretised white-noise acceleration of intensity `q` as the process noise.
 */
function constantVelocity(q: number, sd: number, positionSd: number, velocitySd: number): LinearGaussianModel {
  const pv = positionSd ** 2
  const vv = velocitySd ** 2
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
    Q: [
      [q / 3, 0, q / 2, 0],
      [0, q / 3, 0, q / 2],
      [q / 2, 0, q, 0],
      [0, q / 2, 0, q],
    ],
    R: [
      [sd * sd, 0],
      [0, sd * sd],
    ],
    x0: INITIAL,
    P0: [
      [pv, 0, 0, 0],
      [0, pv, 0, 0],
      [0, 0, vv, 0],
      [0, 0, 0, vv],
    ],
  }
}

/** x ↦ A x on a single state, the form the simulator takes for the dynamics and the observation. */
const linear = (A: TensorLike) => (x: Value) => reshape(matmul(A, reshape(x, [-1, 1])), [-1])

/** The true track and its measurements, simulated once from the true model. */
const TRUTH = (() => {
  const m = constantVelocity(TRUE_Q, TRUE_SD, 0.01, 0.01)
  const sim = simulateStateSpace(
    { f: linear(m.F), h: linear(m.H), Q: m.Q, R: m.R, x0: m.x0, P0: m.P0 },
    T,
    keyFromPath(0, 'showcase-kalman'),
  )
  const z = toFlat(sim.states)
  const y = toFlat(sim.observations)
  return {
    states: sim.states,
    position: Array.from({ length: T }, (_, t): P2 => [z[4 * t] ?? 0, z[4 * t + 1] ?? 0]),
    measured: Array.from({ length: T }, (_, t): P2 => [y[2 * t] ?? 0, y[2 * t + 1] ?? 0]),
  }
})()

/** Held axes: the track and its measurements with a margin for the ellipses. */
const BOX = (() => {
  const all = [...TRUTH.position, ...TRUTH.measured]
  const xs = all.map((p) => p[0])
  const ys = all.map((p) => p[1])
  const pad = 4
  return {
    x: [Math.floor(Math.min(...xs) - pad), Math.ceil(Math.max(...xs) + pad)] as P2,
    y: [Math.floor(Math.min(...ys) - pad), Math.ceil(Math.max(...ys) + pad)] as P2,
  }
})()
const IN_BOX = inBox(BOX.x, BOX.y)

type Moments = { mean: P2; cov: number[][] }

/** The filter's prior: the true initial state, unsure by 3 in position and 1 in velocity. */
const PRIOR_SD = { position: 3, velocity: 1 }
const PRIOR: Moments = {
  mean: [INITIAL[0] ?? 0, INITIAL[1] ?? 0],
  cov: [
    [PRIOR_SD.position ** 2, 0],
    [0, PRIOR_SD.position ** 2],
  ],
}

/** The position mean and 2 × 2 position covariance of step t of flat [T, 4] means and [T, 4, 4] covariances. */
function positionAt(means: ArrayLike<number>, covs: ArrayLike<number>, t: number): Moments {
  const o = 16 * t
  return {
    mean: [means[4 * t] ?? 0, means[4 * t + 1] ?? 0],
    cov: [
      [covs[o] ?? 0, covs[o + 1] ?? 0],
      [covs[o + 4] ?? 0, covs[o + 5] ?? 0],
    ],
  }
}

/** The 95% ellipse of a position. */
function ellipse({ mean, cov }: Moments) {
  const p = toFlat(covarianceEllipse(mean, cov, { confidence: 0.95, points: 60 }).points)
  return { x: Array.from(p).filter((_, i) => i % 2 === 0), y: Array.from(p).filter((_, i) => i % 2 === 1) }
}

const xy = (pts: readonly P2[]) => ({ x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) })
const TIMES = Array.from({ length: T }, (_, i) => i + 1)
const sdOf = (c: number[][]) => Math.sqrt((c[0]?.[0] ?? 0) + (c[1]?.[1] ?? 0))
const avg = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / v.length
const ppf = (df: number, p: number) => item(chi2(df).ppf(p))
const NIS_BAND: P2 = [ppf(2, 0.025), ppf(2, 0.975)]

/** The 95% band of an average of n χ²_df values. */
const band = (df: number, n: number) =>
  n === 0 ? '—' : `[${f3(ppf(df * n, 0.025) / n)}, ${f3(ppf(df * n, 0.975) / n)}]`

export function KalmanTracking() {
  const tk = useTokens()
  const { values, set } = useParams({ dropouts: true as boolean, q: TRUE_Q, sd: TRUE_SD })
  const { dropouts, q, sd } = values
  const [moved, setMoved] = useState<Record<number, P2>>({})
  // Frames: 0 is before any data; 1 … T run the filter forward to step t; T + 1 … 2T run the smoother back to step s.
  const playback = usePlayback(2 * T + 1, { fps: 60 })
  const pos = Math.min(playback.frame, 2 * T)

  // The measurements as drawn: a dragged one moves on the pointer event; a dropout is a NaN row the filter skips.
  const measured = useMemo(
    () =>
      TRUTH.measured.map((p, t): P2 =>
        dropouts && t + 1 >= DROPOUT.from && t + 1 < DROPOUT.to ? [Number.NaN, Number.NaN] : (moved[t] ?? p),
      ),
    [dropouts, moved],
  )
  const model = useMemo(() => constantVelocity(q, sd, PRIOR_SD.position, PRIOR_SD.velocity), [q, sd])
  // Filter, smoother and their consistency over the whole run: 40 steps, rerun in the render a drag happens in.
  const result = useMemo(() => {
    const filter = kalmanFilter(model, measured)
    const smoother = rtsSmoother(model, filter)
    const [fm, fc, pm, pc, sm, sc] = [
      filter.means,
      filter.covariances,
      filter.predictedMeans,
      filter.predictedCovariances,
      smoother.means,
      smoother.covariances,
    ].map((v) => toFlat(v))
    const steps = TIMES.map((_, t) => ({
      predicted: positionAt(pm, pc, t),
      filtered: positionAt(fm, fc, t),
      smoothed: positionAt(sm, sc, t),
    }))
    return {
      steps,
      prior: PRIOR,
      nis: filter.nis,
      neesFilter: nees(filter, TRUTH.states),
      neesSmoother: nees(smoother, TRUTH.states),
      logLikelihood: item(filter.logLikelihood),
    }
  }, [model, measured])

  const smoothing = pos > T
  const t = smoothing ? T - 1 : pos - 1 // the filter's last processed step (0-based), −1 before any
  const s = smoothing ? 2 * T - pos : T // the smoother's current step (0-based)
  const observed = (i: number) => !Number.isNaN(measured[i]?.[0] ?? Number.NaN)

  // The ellipses at the played step: the prior before any data; predict and update while filtering; filter and
  // smoother while smoothing.
  const track = useMemo(() => {
    const curves: Curve[] = [
      { name: 'truth', ...xy(TRUTH.position.slice(0, t + 1)), colour: tk.fg, dash: 'dashed', width: 1.2, opacity: 0.6 },
      {
        name: 'filter',
        ...xy(result.steps.slice(0, t + 1).map((st) => st.filtered.mean)),
        colour: slot(tk, 1),
        width: smoothing ? 1 : 2,
      },
    ]
    if (t < 0) curves.push({ name: 'prior 95%', ...ellipse(result.prior), colour: slot(tk, 1), dash: 'dashed' })
    else if (!smoothing) {
      const st = result.steps[t]
      if (st) {
        curves.push({ name: 'predict 95%', ...ellipse(st.predicted), colour: slot(tk, 1), dash: 'dashed' })
        if (observed(t)) curves.push({ name: 'update 95%', ...ellipse(st.filtered), colour: slot(tk, 1) })
      }
    } else {
      curves.push({
        name: 'smoother',
        ...xy(result.steps.slice(s).map((st) => st.smoothed.mean)),
        colour: slot(tk, 2),
      })
      const st = result.steps[s]
      if (st) {
        curves.push({ name: 'filter 95%', ...ellipse(st.filtered), colour: slot(tk, 1), dash: 'dashed' })
        curves.push({ name: 'smoother 95%', ...ellipse(st.smoothed), colour: slot(tk, 2) })
      }
    }
    const seen = measured.slice(0, t + 1).filter((p) => !Number.isNaN(p[0]))
    const ahead = measured.slice(t + 1).filter((p) => !Number.isNaN(p[0]))
    return { curves, seen: xy(seen), ahead: xy(ahead) }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- observed reads measured
  }, [result, measured, t, s, smoothing, tk])

  const buildTrack = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(track.curves),
          points([
            { name: 'measurements', ...track.seen, colour: slot(tk, 0), size: 6 },
            ...(track.ahead.x.length > 0 ? [{ name: 'to come', ...track.ahead, colour: tk.muted, size: 5 }] : []),
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x', limits: BOX.x }, y: { label: 'y', limits: BOX.y } },
      ),
    [track, tk],
  )

  // The position uncertainty √(P_xx + P_yy) of the filter so far and of the smoother from its current step on.
  const buildSpread = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        {
          name: 'filter',
          x: TIMES.slice(0, t + 1),
          y: result.steps.slice(0, t + 1).map((st) => sdOf(st.filtered.cov)),
          colour: slot(tk, 1),
        },
      ]
      if (smoothing)
        curves.push({
          name: 'smoother',
          x: TIMES.slice(s),
          y: result.steps.slice(s).map((st) => sdOf(st.smoothed.cov)),
          colour: slot(tk, 2),
        })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 't', limits: [0, T + 1] },
        y: { label: 'position sd', limits: [0, 10] },
      })
    },
    [result, t, s, smoothing, tk],
  )

  const buildNis = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'χ²₂ 97.5%', x: [1, T], y: [NIS_BAND[1], NIS_BAND[1]], colour: tk.muted, dash: 'dashed', width: 1 },
            { name: 'χ²₂ 2.5%', x: [1, T], y: [NIS_BAND[0], NIS_BAND[0]], colour: tk.muted, dash: 'dashed', width: 1 },
          ]),
          points([
            { name: 'NIS', x: TIMES.slice(0, t + 1), y: result.nis.slice(0, t + 1), colour: slot(tk, 0), size: 6 },
          ]),
        ],
        { figure: fig, x: { label: 't', limits: [0, T + 1] }, y: { label: 'NIS', limits: [0, 15] } },
      ),
    [result, t, tk],
  )

  // Average NIS over the observed steps so far, against the χ²_{2n}/n band; average NEES against χ²_{4n}/n.
  const seenNis = result.nis.slice(0, t + 1).filter((v) => Number.isFinite(v))
  const avgNis = seenNis.length ? avg(seenNis) : Number.NaN
  const neesNow = smoothing ? avg(result.neesSmoother) : t >= 0 ? avg(result.neesFilter.slice(0, t + 1)) : Number.NaN
  const current = !smoothing && t >= 0 && observed(t) ? measured[t] : null

  const handle = current ? (
    <DraggablePoints
      points={[current]}
      constrain={IN_BOX}
      colour={slot(tk, 0)}
      labels={[`y_${t + 1}`]}
      onChange={(pts) => {
        const p = pts[0]
        if (p) setMoved((m) => ({ ...m, [t]: [p[0], p[1]] }))
      }}
    />
  ) : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kalman filter and RTS smoother tracking a target in the plane"
      purpose="Each step the filter predicts (the ellipse grows by the process noise) and then updates on the measurement (it shrinks); through a dropout it only predicts, and the backward smoother pass then pulls every estimate towards the later data and shrinks the ellipses most where the filter was least sure."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data">
            <Toggle label="dropouts (steps 16–25 missing)" value={dropouts} onChange={(v) => set({ dropouts: v })} />
          </ControlPanel>
          <ControlPanel title="2 · filter's model" columns={2}>
            <NumberField
              label="process noise q"
              value={q}
              onChange={(v) => set({ q: v })}
              min={0.001}
              max={2}
              step={0.001}
            />
            <NumberField
              label="measurement sd σ"
              value={sd}
              onChange={(v) => set({ sd: v })}
              min={0.1}
              max={6}
              step={0.05}
            />
          </ControlPanel>
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(p) => `3 · ${p === 0 ? 'prior' : p <= T ? `filter, t = ${p}` : `smoother, t = ${2 * T - p + 1}`}`}
            />
          </div>
        </div>
      }
      readouts={[
        { label: 'average NIS (observed steps)', value: Number.isFinite(avgNis) ? f3(avgNis) : '—' },
        { label: 'its 95% band', value: band(2, seenNis.length) },
        {
          label: smoothing ? 'average NEES (smoother)' : 'average NEES (filter)',
          value: Number.isFinite(neesNow) ? f3(neesNow) : '—',
        },
        { label: 'its 95% band', value: band(4, smoothing ? T : Math.max(t + 1, 0)) },
        { label: 'log-likelihood', value: f3(result.logLikelihood) },
      ]}
      caption={`The target moves at nearly constant velocity (true q = ${TRUE_Q}, true σ = ${TRUE_SD}); the fields set the filter's own model. Left: the true track (dashed), the measurements (faint until the filter reaches them), the prior position ellipse at the start, the filter mean, and at the played step the predicted (dashed) and updated (solid) 95% position ellipses. Drag the current measurement to see the update follow it. After step ${T} the player runs the RTS smoother backwards: the smoothed track and, at its current step, the filtered (dashed) and smoothed (solid) ellipses. Top right: the position uncertainty √(P_xx + P_yy) of the filter and the smoother; it grows through the dropout (steps 16–25). Bottom right: the normalised innovation squared at each step with the χ²₂ 95% band. With the true noise the average NIS and NEES sit in or near their bands (one simulated track); shrink q and they climb out of them (the filter is overconfident and lags), raise σ and they fall below (underconfident).`}
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-[1.3fr_1fr]">
        <ResponsiveChart className="min-w-0" square build={buildTrack} overlay={handle} />
        <div className="flex min-w-0 flex-col gap-2">
          <ResponsiveChart aspect={1.6} build={buildSpread} />
          <ResponsiveChart aspect={1.6} build={buildNis} />
        </div>
      </div>
    </FigureFrame>
  )
}
