import { chi2 } from 'omai-engine/dists'
import { kalmanFilter, nees as neesOf, rtsSmoother, simulateStateSpace } from 'omai-engine/dynamics/filtering'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { keyFromPath } from 'omai-engine/random'
import { matmul, reshape, toFlat, type TensorLike, type Value } from 'omai-engine/tensor'
import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  type ReadoutItem,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { constantVelocityModel } from '../_shared/constant-velocity'

const f3 = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
type P2 = [number, number]

const T = 40
const DROPOUT = { from: 16, to: 26 } // steps t = 16 … 25 (1-based) have no measurement when dropouts are on
const TRUE_Q = 0.05
const TRUE_SD = 1.5
const INITIAL = [0, 0, 1, 0.6]

/** The nearly-constant-velocity model in the plane, and the prior's flat mean and covariance. */
function velocityModel(q: number, sd: number, positionStd: number, velocityStd: number) {
  const model = constantVelocityModel({
    processNoise: q,
    measurementStd: sd,
    initialMean: INITIAL,
    initialPositionStd: positionStd,
    initialVelocityStd: velocityStd,
  })
  return { model, x0: INITIAL, P0: (model.P0 as number[][]).flat() }
}

/** x ↦ A x on a single state, the form omai's simulator takes for the dynamics and the observation. */
const linear = (A: TensorLike) => (x: Value) => reshape(matmul(A, reshape(x, [-1, 1])), [-1])

/** The true track and its measurements, simulated once from the true model. */
const TRUTH = (() => {
  const { model } = velocityModel(TRUE_Q, TRUE_SD, 0.01, 0.01)
  // Path index 12: a track that runs left to right across a wide box, as the figure was drawn for.
  const sim = simulateStateSpace(
    { f: linear(model.F), h: linear(model.H), Q: model.Q, R: model.R, x0: model.x0, P0: model.P0 },
    T,
    keyFromPath(0, 'showcase-kalman', 12),
  )
  const z = toFlat(sim.states)
  const y = toFlat(sim.observations)
  return {
    states: sim.states,
    position: Array.from({ length: T }, (_, t): P2 => [z[4 * t], z[4 * t + 1]]),
    measured: Array.from({ length: T }, (_, t): P2 => [y[2 * t], y[2 * t + 1]]),
  }
})()

/** Held axes: the track and its measurements with a margin for the ellipses. */
const BOX = (() => {
  const all = [...TRUTH.position, ...TRUTH.measured]
  const xs = all.map((p) => p[0])
  const ys = all.map((p) => p[1])
  const pad = 4
  return {
    x: [Math.floor(Math.min(...xs) - pad), Math.ceil(Math.max(...xs) + pad)] as [number, number],
    y: [Math.floor(Math.min(...ys) - pad), Math.ceil(Math.max(...ys) + pad)] as [number, number],
  }
})()

/** Position mean and 2×2 position covariance at step t of stacked flat 4-vector means and 4 × 4 covariances. */
function position(mean: readonly number[], cov: readonly number[], t = 0) {
  const m = mean.slice(4 * t, 4 * t + 2)
  const P = cov.slice(16 * t, 16 * t + 6)
  return {
    mean: [m[0], m[1]] as P2,
    cov: [
      [P[0], P[1]],
      [P[4], P[5]],
    ],
  }
}

/** The 95% ellipse as a closed outline (the first point repeated at the end). */
function ellipse(mean: P2, cov: number[][]) {
  const p = toFlat(covarianceEllipse(mean, cov, { confidence: 0.95, points: 60 }).points)
  const x = p.filter((_, i) => i % 2 === 0)
  const y = p.filter((_, i) => i % 2 === 1)
  return { x: [...x, x[0]], y: [...y, y[0]] }
}

const xy = (pts: readonly P2[]) => ({ x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) })
const TIMES = Array.from({ length: T }, (_, i) => i + 1)
const NIS_BAND = toFlat(chi2(2).ppf([0.025, 0.975]))

/** Readouts in titled groups, drawn under the charts. */
function ReadoutGroups({ groups }: { groups: { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-2">
      {groups.map((g) => (
        <div key={g.title} className="min-w-0">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

export function KalmanTracking() {
  const tk = useTokens()
  const { values, set } = useParams({ dropouts: true as boolean, q: TRUE_Q, sd: TRUE_SD })
  const { dropouts, q, sd } = values
  const [moved, setMoved] = useState<Record<number, P2>>({})
  // Frames: 0 is before any data; 1 … T run the filter forward to step t; T + 1 … 2T run the smoother back to step s.
  const playback = usePlayback(2 * T + 1, { fps: 60 })
  const pos = playback.frame

  // The measurements as drawn: a dragged one moves on the pointer event.
  const measured = useMemo(
    () =>
      TRUTH.measured.map((p, t): P2 =>
        dropouts && t + 1 >= DROPOUT.from && t + 1 < DROPOUT.to ? [NaN, NaN] : (moved[t] ?? p),
      ),
    [dropouts, moved],
  )
  const smoothing = pos > T
  const { model, x0, P0 } = useMemo(() => velocityModel(q, sd, 3, 1), [q, sd])
  const y = useMemo(() => measured.map((p) => [p[0], p[1]]), [measured])
  // The forward filter, its NIS and NEES. Dragging a measurement reruns it in the same render (a few milliseconds).
  const filtered = useMemo(() => {
    // Played frame t shows the prediction and update of step t, read from the stacked moments.
    const filter = kalmanFilter(model, y)
    const means = toFlat(filter.means)
    const covs = toFlat(filter.covariances)
    const predictedMeans = toFlat(filter.predictedMeans)
    const predictedCovs = toFlat(filter.predictedCovariances)
    const steps = Array.from({ length: T }, (_, t) => ({
      predicted: position(predictedMeans, predictedCovs, t),
      filtered: position(means, covs, t),
    }))
    const prior = position(x0, P0)
    // NIS (NaN at a missing step) and NEES over the whole run.
    return {
      steps,
      prior,
      nis: filter.nis,
      neesFilter: neesOf(filter, TRUTH.states),
      logLikelihood: toFlat(filter.logLikelihood)[0],
    }
  }, [model, x0, P0, y])
  // The backward smoother pass, only once the player reaches it (a drag of q or σ while smoothing reruns both passes).
  const smoothed = useMemo(() => {
    if (!smoothing) return null
    const smoother = rtsSmoother(model, kalmanFilter(model, y))
    const means = toFlat(smoother.means)
    const covs = toFlat(smoother.covariances)
    return {
      steps: Array.from({ length: T }, (_, t) => position(means, covs, t)),
      nees: neesOf(smoother, TRUTH.states),
    }
  }, [smoothing, model, y])
  const result = useMemo(
    () => ({
      ...filtered,
      steps: filtered.steps.map((st, t) => ({ ...st, smoothed: smoothed?.steps[t] ?? st.filtered })),
      neesSmoother: smoothed?.nees ?? [],
    }),
    [filtered, smoothed],
  )

  const t = smoothing ? T - 1 : pos - 1 // the filter's last processed step (0-based), −1 before any
  const s = smoothing ? 2 * T - pos : T // the smoother's current step (0-based)
  const observed = useCallback((i: number) => !Number.isNaN(measured[i][0]), [measured])

  const tracks = useMemo(
    () => ({
      truth: xy(TRUTH.position.slice(0, t + 1)),
      seen: xy(measured.slice(0, t + 1)),
      ahead: xy(measured.slice(t + 1)),
      filter: xy(result.steps.slice(0, t + 1).map((st) => st.filtered.mean)),
      smoother: smoothing ? xy(result.steps.slice(s).map((x) => x.smoothed.mean)) : null,
    }),
    [result, measured, t, s, smoothing],
  )
  // The ellipses at the played step: the prior before any data; predict and update while filtering; filter and
  // smoother while smoothing.
  const ellipses = useMemo(() => {
    if (t < 0) return { prior: ellipse(result.prior.mean, result.prior.cov) }
    if (!smoothing) {
      const st = result.steps[t]
      return {
        predict: ellipse(st.predicted.mean, st.predicted.cov),
        update: observed(t) ? ellipse(st.filtered.mean, st.filtered.cov) : undefined,
      }
    }
    const st = result.steps[s]
    return { filter: ellipse(st.filtered.mean, st.filtered.cov), smoother: ellipse(st.smoothed.mean, st.smoothed.cov) }
  }, [result, observed, t, s, smoothing])

  const spread = useMemo(() => {
    const sdOf = (c: number[][]) => Math.sqrt(c[0][0] + c[1][1])
    return {
      filter: { x: TIMES.slice(0, t + 1), y: result.steps.slice(0, t + 1).map((st) => sdOf(st.filtered.cov)) },
      smoother: smoothing ? { x: TIMES.slice(s), y: result.steps.slice(s).map((st) => sdOf(st.smoothed.cov)) } : null,
    }
  }, [result, t, s, smoothing])
  const nisNow = useMemo(() => ({ x: TIMES.slice(0, t + 1), y: result.nis.slice(0, t + 1) }), [result, t])

  // Average NIS over the observed steps so far, against the χ²_{2n}/n band; average NEES against χ²_{4n}/n.
  const seen = result.nis.slice(0, t + 1).filter((v) => Number.isFinite(v))
  const avgNis = seen.length ? seen.reduce((a, b) => a + b, 0) / seen.length : NaN
  const band = (df: number, n: number) => {
    if (n === 0) return '—'
    const [lo, hi] = toFlat(chi2(df * n).ppf([0.025, 0.975]))
    return `[${f3(lo / n)}, ${f3(hi / n)}]`
  }
  const avg = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / v.length
  const nees = smoothing ? avg(result.neesSmoother) : t >= 0 ? avg(result.neesFilter.slice(0, t + 1)) : NaN

  const current = !smoothing && t >= 0 && observed(t) ? measured[t] : null

  const buildPlane = useCallback(
    (fig: Figure) => {
      const curves = [
        { name: 'truth', ...tracks.truth, colour: tk.muted, dash: 'dashed' as const },
        { name: 'filter', ...tracks.filter, colour: tk.tab1, ...(smoothing ? { width: 1 } : {}) },
        ...(ellipses.prior ? [{ name: 'prior 95%', ...ellipses.prior, colour: tk.tab1, dash: 'dashed' as const }] : []),
        ...(ellipses.predict
          ? [{ name: 'predict 95%', ...ellipses.predict, colour: tk.tab1, dash: 'dashed' as const }]
          : []),
        ...(ellipses.update ? [{ name: 'update 95%', ...ellipses.update, colour: tk.tab1 }] : []),
        ...(tracks.smoother ? [{ name: 'smoother', ...tracks.smoother, colour: tk.tab2 }] : []),
        ...(ellipses.filter
          ? [{ name: 'filter 95%', ...ellipses.filter, colour: tk.tab1, dash: 'dashed' as const }]
          : []),
        ...(ellipses.smoother ? [{ name: 'smoother 95%', ...ellipses.smoother, colour: tk.tab2 }] : []),
      ]
      return cartesian(
        [
          lines(curves),
          points([
            { name: 'measurements', ...tracks.seen, colour: tk.tab0 },
            ...(tracks.ahead.x.length > 0 ? [{ name: 'to come', ...tracks.ahead, colour: tk.muted }] : []),
            ...(current
              ? [
                  {
                    x: [current[0]],
                    y: [current[1]],
                    symbol: 'none',
                    labels: [`y_${t + 1}`],
                    labelOffset: [8, -12] as const,
                  },
                ]
              : []),
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x', limits: BOX.x }, y: { label: 'y', limits: BOX.y } },
      )
    },
    [tracks, ellipses, current, smoothing, t, tk],
  )
  const buildSpread = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'filter', ...spread.filter, colour: tk.tab1 },
            ...(spread.smoother ? [{ name: 'smoother', ...spread.smoother, colour: tk.tab2 }] : []),
          ]),
        ],
        { figure: fig, x: { label: 't', limits: [0, T + 1] }, y: { label: 'position sd', limits: [0, 10] } },
      ),
    [spread, tk],
  )
  const buildNis = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'NIS', ...nisNow, colour: tk.tab0 }]),
          lines([
            { name: 'χ²₂ 97.5%', x: [1, T], y: [NIS_BAND[1], NIS_BAND[1]], colour: tk.muted, dash: 'dashed' },
            { name: 'χ²₂ 2.5%', x: [1, T], y: [NIS_BAND[0], NIS_BAND[0]], colour: tk.muted, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 't', limits: [0, T + 1] }, y: { label: 'NIS', limits: [0, 15] } },
      ),
    [nisNow, tk],
  )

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
          <ControlPanel title="3 · play">
            <Player
              controller={playback}
              stamp={(p) => (p === 0 ? 'prior' : p <= T ? `filter, t = ${p}` : `smoother, t = ${2 * T - p + 1}`)}
            />
          </ControlPanel>
        </div>
      }
      caption={`The target moves at nearly constant velocity (true q = ${TRUE_Q}, true σ = ${TRUE_SD}); the sliders set the filter's own model. Left: the true track (dashed), the measurements (faint until the filter reaches them), the prior position ellipse at the start, the filter mean, and at the played step the predicted (dashed) and updated (solid) 95% position ellipses. Drag the current measurement to see the update follow it. After step ${T} the player runs the RTS smoother backwards: the smoothed track and, at its current step, the filtered (dashed) and smoothed (solid) ellipses. Top right: the position uncertainty √(P_xx + P_yy) of the filter and the smoother; it grows through the dropout (steps 16–25). Bottom right: the normalised innovation squared at each step with the χ²₂ 95% band. With the true noise the average NIS and NEES sit in or near their bands (one simulated track); shrink q and they climb out of them (the filter is overconfident and lags), raise σ and they fall below (underconfident).`}
    >
      <div className="space-y-4">
        <div className="grid gap-4 md:grid-cols-[1.3fr_1fr]">
          <ResponsiveChart
            className="min-w-0"
            aspect={1}
            build={buildPlane}
            overlay={
              current ? (
                <DraggablePoints
                  points={[current]}
                  labels={[`y_${t + 1}`]}
                  colour={tk.tab0}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) setMoved((m) => ({ ...m, [t]: [p[0], p[1]] }))
                  }}
                />
              ) : undefined
            }
          />
          <div className="flex min-w-0 flex-col gap-2">
            <ResponsiveChart aspect={1.6} build={buildSpread} />
            <ResponsiveChart aspect={1.6} build={buildNis} />
          </div>
        </div>
        <ReadoutGroups
          groups={[
            {
              title: 'consistency',
              items: [
                { label: 'average NIS (observed steps)', value: Number.isFinite(avgNis) ? f3(avgNis) : '—' },
                { label: 'its 95% band', value: band(2, seen.length) },
                {
                  label: smoothing ? 'average NEES (smoother)' : 'average NEES (filter)',
                  value: Number.isFinite(nees) ? f3(nees) : '—',
                },
                { label: 'its 95% band', value: band(4, smoothing ? T : Math.max(t + 1, 0)) },
              ],
            },
            { title: 'fit', items: [{ label: 'log-likelihood', value: f3(result.logLikelihood) }] },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
