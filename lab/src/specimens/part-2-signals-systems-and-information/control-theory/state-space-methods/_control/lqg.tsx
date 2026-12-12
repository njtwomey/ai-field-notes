/**
 * "LQG: estimate, then control": the sampled double integrator with process noise, of which only the position is
 * measured, with noise. omai-engine's `control.dlqr` designs the LQR gain K and `control.dlqe` the Kalman gain L
 * separately (the separation principle). Each closed loop (the certainty-equivalent u = −Kx̂ and, on the same noise, the
 * full-state LQR u = −Kx) is one linear system in (x, x̂) driven by the noise (w, v), simulated by `lsim`.
 */
import { control } from 'omai-engine/dynamics'
import { keyFromPath, normal } from 'omai-engine/random'
import { lsim, ss } from 'omai-engine/systems'
import { concat, eye, matmul, neg, sub, toArray, toFlat, type TensorLike, zeros } from 'omai-engine/tensor'
import { useCallback, useEffect, useMemo, useRef } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const fmt = (v: number) => formatNumber(v)
const DT = 0.1
const A = [
  [1, DT],
  [0, 1],
]
const B = [[0.5 * DT * DT], [DT]]
const C = [[1, 0]]
const Q = [
  [1, 0],
  [0, 0.1],
]
const X0 = [3, 0]
const CIRCLE = (() => {
  const t = Array.from({ length: 121 }, (_, k) => (2 * Math.PI * k) / 120)
  return { x: t.map(Math.cos), y: t.map(Math.sin) }
})()

const block = (rows: TensorLike[][]) =>
  concat(
    rows.map((row) => concat(row, 1)),
    0,
  )

/**
 * The discrete LQG loop as one linear system driven by the noise: the plant x⁺ = Ax + Bu + w, y = Cx + v, the
 * predictor-form estimator x̂⁺ = Ax̂ + Bu + L(y − Cx̂), and u = −Kx̂ (or u = −Kx, the full-information LQR). The state
 * is (x, x̂), the inputs (w, v) and the outputs (p, v, p̂, v̂, y, u).
 */
function closedLoop(K: TensorLike, L: TensorLike, feedback: 'estimate' | 'state') {
  const BK = matmul(B, K)
  const LC = matmul(L, C)
  const Z2 = zeros([2, 2])
  const a =
    feedback === 'estimate'
      ? block([
          [A, neg(BK)],
          [LC, sub(sub(A, BK), LC)],
        ])
      : block([
          [sub(A, BK), Z2],
          [sub(LC, BK), sub(A, LC)],
        ])
  const b = block([
    [eye(2), zeros([2, 1])],
    [Z2, L],
  ])
  const gain = neg(K)
  const c = block([
    [[[1, 0]], [[0, 0]]],
    [[[0, 1]], [[0, 0]]],
    [[[0, 0]], [[1, 0]]],
    [[[0, 0]], [[0, 1]]],
    [C, [[0, 0]]],
    feedback === 'estimate' ? [[[0, 0]], gain] : [gain, [[0, 0]]],
  ])
  const d = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 0],
  ]
  return ss(a, b, c, d, { dt: DT })
}

type Loop = {
  t: number[]
  p: number[]
  v: number[]
  pHat: number[]
  vHat: number[]
  y: number[]
  u: number[]
  /** The mean stage cost xᵀQx + uᵀRu over the steps before each one (0 at the start). */
  cost: number[]
}

/** Both loops on one noise realisation, the gains, and the poles of the regulator (A − BK) and estimator (A − LC). */
function lqgRun(logW: number, logV: number, seed: number, logR: number, logMismatch: number, steps: number) {
  // Process noise enters the velocity (a random force) plus a little on the position, so W is positive definite.
  const w = 10 ** logW
  const W = [
    [1e-3 * w, 0],
    [0, w],
  ]
  const V = 10 ** logV
  const r = 10 ** logR
  const regulator = control.dlqr(A, B, Q, [[r]])
  // The filter may be tuned for the wrong measurement noise; the regulator never depends on the noise.
  const estimator = control.dlqe(A, eye(2), C, W, [[10 ** (logV + logMismatch)]])
  const tuned = control.dlqe(A, eye(2), C, W, [[V]])
  // One noise realisation for both loops: w = (√W₁₁ z₁, √W₂₂ z₂) and v = √V z₃ per sample.
  const z = toArray(normal(keyFromPath(seed, 'lqg-page'), [steps + 1, 3])) as number[][]
  const inputs = z.map(([z1 = 0, z2 = 0, z3 = 0]) => [Math.sqrt(1e-3 * w) * z1, Math.sqrt(w) * z2, Math.sqrt(V) * z3])
  const loop = (feedback: 'estimate' | 'state'): Loop => {
    const out = toArray(
      lsim(closedLoop(regulator.K, estimator.L, feedback), inputs, undefined, { x0: [...X0, 0, 0] }).y,
    ) as number[][]
    let running = 0
    const cost = out.map(([p = 0, v = 0, , , , u = 0], i) => {
      const mean = i > 0 ? running / i : 0
      running += p * p + 0.1 * v * v + r * u * u
      return mean
    })
    const col = (j: number) => out.map((row) => row[j] ?? Number.NaN)
    return {
      t: out.map((_, i) => i * DT),
      p: col(0),
      v: col(1),
      pHat: col(2),
      vHat: col(3),
      y: col(4),
      u: col(5),
      cost,
    }
  }
  return {
    K: toFlat(regulator.K),
    L: toFlat(estimator.L),
    tunedL: toFlat(tuned.L),
    regulatorPoles: regulator.E,
    estimatorPoles: estimator.E,
    out: loop('estimate'),
    full: loop('state'),
  }
}

export function LqgSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ logW: -2, logV: -1, seed: 0, logR: -1, logMismatch: 0, steps: 300 })
  const { logW, logV, seed, logR, logMismatch, steps } = values
  const result = useMemo(
    () => lqgRun(logW, logV, seed, logR, logMismatch, steps),
    [logW, logV, seed, logR, logMismatch, steps],
  )
  const { out, full } = result
  const count = out.t.length
  // The player keeps its place as a fraction of the run when the number of steps changes.
  const playback = usePlayback(count, { fps: 60 })
  const { seek } = playback
  const shownAt = useRef({ frame: playback.frame, count })
  useEffect(() => {
    const last = shownAt.current
    if (last.count !== count) {
      const f = last.count > 1 ? Math.round((last.frame / (last.count - 1)) * (count - 1)) : 0
      seek(f)
      shownAt.current = { frame: f, count }
      return
    }
    shownAt.current = { frame: playback.frame, count }
  })
  const i = Math.min(playback.frame, count - 1)
  const slice = (xs: number[]) => xs.slice(0, i + 1)
  const reg = result.regulatorPoles
  const est = result.estimatorPoles
  const rms = (a: number[], b: number[]) => Math.sqrt(a.reduce((s, v, k) => s + (v - (b[k] ?? 0)) ** 2, 0) / a.length)
  const runKey = `${logW},${logV},${seed},${logR},${logMismatch},${steps}`
  const tEnd = steps * DT
  const both = (f: (l: Loop) => number[]) => [...f(out), Number.NaN, ...f(full)]
  const range = (vs: number[]) => padRange(extentOf(vs.filter(Number.isFinite)) ?? [-1, 1], 0.05)
  const posRange = useHeldRange(range([...out.p, ...full.p, ...out.y, ...out.pHat]), runKey)
  const velRange = useHeldRange(range([...out.v, ...full.v, ...out.vHat]), runKey)
  const forceRange = useHeldRange(range([...out.u, ...full.u]), runKey)
  const costs = [...out.cost.slice(1), ...full.cost.slice(1)].filter((v) => v > 0)
  const costRange = useHeldRange(extentOf(costs) ?? [0.01, 1], runKey)
  const timeAxis = { label: 't (s)', limits: [0, tEnd] as [number, number] }

  const buildPos = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'whole runs', x: both((l) => l.t), y: both((l) => l.p), colour: tk.muted, width: 1 }]),
          points([{ name: 'measurement y', x: slice(out.t), y: slice(out.y), colour: tk.muted, size: 3 }]),
          lines([
            { name: 'LQG: true p', x: slice(out.t), y: slice(out.p), colour: tk.tab0 },
            { name: 'estimate p̂', x: slice(out.t), y: slice(out.pHat), colour: tk.tab0, dash: 'dashed' },
            { name: 'full-state LQR', x: slice(full.t), y: slice(full.p), colour: tk.tab2 },
          ]),
        ],
        { figure: fig, x: timeAxis, y: { label: 'position p', limits: posRange } },
      ),
    [out, full, i, posRange, tEnd, tk],
  )
  const buildVel = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'whole runs', x: both((l) => l.t), y: both((l) => l.v), colour: tk.muted, width: 1 },
            { name: 'LQG: true v', x: slice(out.t), y: slice(out.v), colour: tk.tab0 },
            { name: 'estimate v̂', x: slice(out.t), y: slice(out.vHat), colour: tk.tab0, dash: 'dashed' },
            { name: 'full-state LQR', x: slice(full.t), y: slice(full.v), colour: tk.tab2 },
          ]),
        ],
        { figure: fig, x: timeAxis, y: { label: 'velocity v (not measured)', limits: velRange }, legend: false },
      ),
    [out, full, i, velRange, tEnd, tk],
  )
  const buildForce = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'whole runs', x: both((l) => l.t), y: both((l) => l.u), colour: tk.muted, width: 1 },
            { name: 'LQG', x: slice(out.t), y: slice(out.u), colour: tk.tab0 },
            { name: 'full-state LQR', x: slice(full.t), y: slice(full.u), colour: tk.tab2 },
          ]),
        ],
        { figure: fig, x: timeAxis, y: { label: 'force u', limits: forceRange }, legend: false },
      ),
    [out, full, i, forceRange, tEnd, tk],
  )
  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'whole runs',
              x: [...out.t.slice(1), Number.NaN, ...full.t.slice(1)],
              y: [...out.cost.slice(1), Number.NaN, ...full.cost.slice(1)],
              colour: tk.muted,
              width: 1,
            },
            { name: 'LQG', x: slice(out.t).slice(1), y: slice(out.cost).slice(1), colour: tk.tab0 },
            { name: 'full-state LQR', x: slice(full.t).slice(1), y: slice(full.cost).slice(1), colour: tk.tab2 },
          ]),
        ],
        {
          figure: fig,
          x: timeAxis,
          y: { label: 'mean cost / step', scale: 'log', limits: costRange },
          legend: false,
        },
      ),
    [out, full, i, costRange, tEnd, tk],
  )
  const buildPoles = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'unit circle', x: CIRCLE.x, y: CIRCLE.y, colour: tk.muted }]),
          points([
            { name: 'regulator A − BK', x: reg.re, y: reg.im, colour: tk.tab0 },
            { name: 'estimator A − LC', x: est.re, y: est.im, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          title: 'closed-loop poles',
          x: { label: 'Re z', limits: [-1.15, 1.15] },
          y: { label: 'Im z', limits: [-1.15, 1.15] },
          aspect: 'equal',
        },
      ),
    [reg, est, tk],
  )
  const modulus = (z: { re: readonly number[]; im: readonly number[] }) =>
    z.re.map((re, k) => fmt(Math.hypot(re, z.im[k] ?? 0))).join(', ')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="LQG: estimate, then control"
      purpose="With noisy measurements of part of the state, the optimal controller is the LQR gain applied to the Kalman filter's estimate. The two gains are designed separately: K depends only on the cost, L only on the noise, and the closed loop's poles are those of the regulator and of the estimator together (the separation principle)."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · noise" columns={3}>
            <NumberField
              label="log₁₀ process noise variance (velocity)"
              value={logW}
              onChange={(v) => set({ logW: v })}
              min={-4}
              max={0}
              step={0.1}
            />
            <NumberField
              label="log₁₀ measurement noise variance (position)"
              value={logV}
              onChange={(v) => set({ logV: v })}
              min={-4}
              max={1}
              step={0.1}
            />
            <NumberField
              label="noise seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              integer
              slider={false}
            />
          </ControlPanel>
          <ControlPanel title="2 · design" columns={3}>
            <NumberField
              label="log₁₀ force weight R"
              value={logR}
              onChange={(v) => set({ logR: v })}
              min={-3}
              max={1}
              step={0.1}
            />
            <NumberField
              label="log₁₀ (filter’s assumed V / true V)"
              value={logMismatch}
              onChange={(v) => set({ logMismatch: v })}
              min={-3}
              max={3}
              step={0.1}
            />
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={5000}
              integer
              ladder={[100, 300, 1000]}
              slider={false}
            />
          </ControlPanel>
          <ControlPanel title="3 · time t" columns={1}>
            <Player controller={playback} stamp={(k) => `t = ${(k * DT).toFixed(1)} s`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'LQR gain K (cost only)', value: result.K.map(fmt).join(', ') },
        { label: 'Kalman gain L (noise only)', value: result.L.map(fmt).join(', ') },
        { label: 'L tuned for the true noise', value: result.tunedL.map(fmt).join(', ') },
        { label: '|poles| regulator, estimator', value: `${modulus(reg)}; ${modulus(est)}` },
        {
          label: 'average cost per step (LQG, full-state LQR)',
          value: `${fmt(out.cost[out.cost.length - 1] ?? Number.NaN)}, ${fmt(full.cost[full.cost.length - 1] ?? Number.NaN)}`,
        },
        { label: 'RMS estimation error p, v', value: `${fmt(rms(out.p, out.pHat))}, ${fmt(rms(out.v, out.vHat))}` },
        { label: 'RMS measurement error', value: fmt(rms(out.p, out.y)) },
      ]}
      caption="The sampled double integrator (Δt = 0.1 s) starts at p = 3 and is regulated to the origin with Q = diag(1, 0.1) and force weight R. A random force (process noise) pushes the velocity; only the position is measured, with noise (dots). The LQG controller (first colour) feeds the Kalman filter's estimate (dashed) to the LQR gain: u = −Kx̂. On the same noise, the full-state LQR (third colour) uses the true state, which no real controller has; it is the lower bound on the cost. The velocity is never measured: the filter infers it from how the position moves. Raise the measurement noise and the filter trusts the model more (smaller L, slower estimator poles); raise the process noise and it trusts the measurements more. K does not change with either: the certainty-equivalent controller uses the same gain as if the estimate were the state. Tune the filter for the wrong measurement noise (the mismatch slider) and the cost rises although the regulator is unchanged. The pole plot shows the regulator poles (eigenvalues of A − BK) and the estimator poles (A − LC) inside the unit circle. Grey shows both whole runs; play to walk the loop. The bottom panel is the average cost per step so far."
    >
      <div className="grid gap-2 md:grid-cols-[1.4fr_1fr]">
        <div className="flex min-w-0 flex-col gap-1">
          <ResponsiveChart className="min-w-0" aspect={720 / 150} narrowAspect={2.6} build={buildPos} group="lqg" />
          <ResponsiveChart className="min-w-0" aspect={720 / 130} narrowAspect={3} build={buildVel} group="lqg" />
          <ResponsiveChart className="min-w-0" aspect={720 / 130} narrowAspect={3} build={buildForce} group="lqg" />
          <ResponsiveChart className="min-w-0" aspect={720 / 130} narrowAspect={3} build={buildCost} group="lqg" />
        </div>
        <ResponsiveChart className="min-w-0" aspect={720 / 360} narrowAspect={1} build={buildPoles} />
      </div>
    </FigureFrame>
  )
}
