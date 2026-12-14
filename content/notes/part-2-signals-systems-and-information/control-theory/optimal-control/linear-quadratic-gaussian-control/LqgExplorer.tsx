import { useCallback, useEffect, useMemo, useRef } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { control } from 'omai-engine/dynamics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { lsim, ss } from 'omai-engine/systems'
import { concat, eye, matmul, neg, sub, toArray, toFlat, type TensorLike, zeros } from 'omai-engine/tensor'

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
const IDENTITY = [
  [1, 0],
  [0, 1],
]
const STEPS = 100

type Noise = 'low' | 'medium' | 'high'
type Penalty = '0.01' | '0.1' | '1.0'
type Mismatch = '-1' | '0' | '1'

const NOISE_SCALES: { value: Noise; label: string }[] = [
  { value: 'low', label: 'Low noise (W = 10⁻³, V = 10⁻²)' },
  { value: 'medium', label: 'Moderate noise (W = 10⁻², V = 10⁻¹)' },
  { value: 'high', label: 'High noise (W = 10⁻¹, V = 1)' },
]

const R_SCALES: { value: Penalty; label: string }[] = [
  { value: '0.01', label: 'Aggressive (R = 0.01, high actuation force)' },
  { value: '0.1', label: 'Balanced (R = 0.1)' },
  { value: '1.0', label: 'Cautious (R = 1.0, penalises large force)' },
]

const MISMATCHES: { value: Mismatch; label: string }[] = [
  { value: '-1', label: '-1 (underestimate noise)' },
  { value: '0', label: '0 (matched filter)' },
  { value: '1', label: '1 (overestimate noise)' },
]

const block = (rows: TensorLike[][]) =>
  concat(
    rows.map((row) => concat(row, 1)),
    0,
  )

/**
 * The discrete LQG loop as one linear system driven by the noise: the plant x⁺ = Ax + Bu + w, y = Cx + v, the
 * predictor-form estimator x̂⁺ = Ax̂ + Bu + L(y − Cx̂), and u = −Kx̂ (or u = −Kx, the full-information LQR). The state
 * is (x, x̂), the inputs (w, v) and the outputs (p, v, p̂, y, u): position, velocity, estimated position, measurement
 * and input.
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
    [C, [[0, 0]]],
    feedback === 'estimate' ? [[[0, 0]], gain] : [gain, [[0, 0]]],
  ])
  const d = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 0],
  ]
  return ss(a, b, c, d, { dt: DT })
}

export function LqgExplorer() {
  const { values, set } = useParams({
    noise: 'medium' as Noise,
    penalty: '0.1' as Penalty,
    mismatch: '0' as Mismatch,
  })
  const tokens = useTokens()

  const simulation = useMemo(() => {
    const [logW, logV] = values.noise === 'low' ? [-3, -2] : values.noise === 'high' ? [-1, 0] : [-2, -1]
    const W = 10 ** logW
    const V = 10 ** logV
    const filterV = 10 ** (logV + Number(values.mismatch))
    const rWeight = Number(values.penalty)
    const R = [[rWeight]]
    const noise = [
      [W * 0.1, 0],
      [0, W],
    ]

    // LQR gain K of (A, B, Q, R) and the predictor-form Kalman gain L of (A, C, W, V̂), noise entering the state directly.
    const K = control.dlqr(A, B, Q, R).K
    const L = control.dlqe(A, IDENTITY, C, noise, [[filterV]]).L

    // One noise realisation for both loops: w = (√(0.1 W) z₁, √W z₂) and v = √V z₃ per sample.
    const z = toArray(new Generator(keyFromPath(0, 'lqg-sim-noise')).normal([STEPS + 1, 3])) as number[][]
    const inputs = z.map(([z1, z2, z3]) => [
      Math.sqrt(noise[0][0]) * z1,
      Math.sqrt(noise[1][1]) * z2,
      Math.sqrt(V) * z3,
    ])
    const run = (feedback: 'estimate' | 'state') => {
      const rows = toArray(lsim(closedLoop(K, L, feedback), inputs, undefined, { x0: [...X0, 0, 0] }).y) as number[][]
      let running = 0
      // The mean of the stage costs xᵀQx + R u² so far.
      const cost = rows.map(([p, v, , , u], i) => {
        running += p * p + 0.1 * v * v + rWeight * u * u
        return running / (i + 1)
      })
      return {
        t: rows.map((_, i) => i * DT),
        p: rows.map((r) => r[0]),
        pHat: rows.map((r) => r[2]),
        y: rows.map((r) => r[3]),
        u: rows.map((r) => r[4]),
        cost,
      }
    }
    return { K: toFlat(K), L: toFlat(L), estimateLoop: run('estimate'), trueLoop: run('state') }
  }, [values.noise, values.penalty, values.mismatch])

  const { K: kGain, L: lGain, estimateLoop, trueLoop } = simulation
  const numSteps = estimateLoop.t.length
  const pb = usePlayback(numSteps, { fps: 60 })
  // The original opened on the whole run: show the last step once, then leave the player to the reader.
  const opened = useRef(false)
  const { seek } = pb
  useEffect(() => {
    if (opened.current) return
    opened.current = true
    seek(numSteps - 1)
  }, [seek, numSteps])
  const currentStep = Math.min(pb.frame, Math.max(0, numSteps - 1))
  const shown = useMemo(() => {
    const upTo = (v: readonly number[]) => v.slice(0, currentStep + 1)
    return {
      t: upTo(estimateLoop.t),
      p: upTo(estimateLoop.p),
      pHat: upTo(estimateLoop.pHat),
      pTrue: upTo(trueLoop.p),
      y: upTo(estimateLoop.y),
      u: upTo(estimateLoop.u),
      cost: upTo(estimateLoop.cost),
    }
  }, [estimateLoop, trueLoop, currentStep])

  const buildState = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true p(t)', x: shown.t, y: shown.p, colour: tokens.tab0 },
            { name: 'estimate p̂(t)', x: shown.t, y: shown.pHat, colour: tokens.tab1 },
            { name: 'full-state LQR p(t)', x: shown.t, y: shown.pTrue, colour: tokens.tab2, width: 1, opacity: 0.45 },
          ]),
          points([{ name: 'measurements y', x: shown.t, y: shown.y, colour: tokens.tab3, size: 3, opacity: 0.45 }]),
        ],
        {
          figure: fig,
          title: 'State trajectories: true $p(t)$, estimated $\\hat p(t)$ & full-state LQR',
          x: { label: 'Time t (s)', limits: [0, STEPS * DT] },
          y: { label: 'Position p(t)', limits: [-1, 4] },
        },
      ),
    [shown, tokens],
  )
  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'u(t)', x: shown.t, y: shown.u, colour: tokens.tab0 },
            { name: 'mean cost J(t)', x: shown.t, y: shown.cost, colour: tokens.tab1 },
          ]),
        ],
        {
          figure: fig,
          title: 'Control input $u(t)$ and average quadratic cost $J(t)$',
          x: { label: 'Time t (s)', limits: [0, STEPS * DT] },
          y: { label: 'Control u(t) / Cost J', limits: [-4, 6] },
        },
      ),
    [shown, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Linear-Quadratic-Gaussian (LQG) Optimal Control"
      purpose="Simulate separation principle dynamics combining LQR state feedback and Kalman filter state estimation under process and measurement noise."
      caption="A double integrator starts at rest at position $p(0) = 3$ and is regulated to the origin under process noise set by $W$ and noisy position measurements $y = p + v$ with variance $V$ (faint dots). Top: the true position $p(t)$ (blue), the Kalman estimate $\hat p(t)$ (orange) and, as a faint green line, the same regulator acting on the true state. Bottom: the input $u(t)$ (blue) and the running mean quadratic cost $J(t)$ (orange). By the separation theorem the LQG controller applies the LQR gain $K$ to the Kalman estimate $\hat x$ as if it were the true state (certainty equivalence). Press play to run the simulation; the filter noise mismatch gives the Kalman filter a wrong measurement variance $\hat V$."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Disturbances & cost" columns={3}>
            <Select
              width="auto"
              label="Noise level"
              value={values.noise}
              options={NOISE_SCALES}
              onChange={(v) => set({ noise: v })}
            />
            <Select
              width="fill"
              label="Control penalty R"
              value={values.penalty}
              options={R_SCALES}
              onChange={(v) => set({ penalty: v })}
            />
            <Select
              width="auto"
              label="Filter noise mismatch log₁₀(V̂/V)"
              value={values.mismatch}
              options={MISMATCHES}
              onChange={(v) => set({ mismatch: v })}
            />
          </ControlPanel>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `t = ${formatNumber(f * DT)} s`} />
          </div>
        </div>
      }
      readouts={[
        {
          label: 'Position error |p - p̂|',
          value: formatNumber(Math.abs(estimateLoop.p[currentStep] - estimateLoop.pHat[currentStep])),
        },
        { label: 'Mean cost J', value: formatNumber(estimateLoop.cost[currentStep]) },
        { label: 'LQR gain K', value: `[${formatNumber(kGain[0])}, ${formatNumber(kGain[1])}]` },
        { label: 'Kalman gain L', value: `[${formatNumber(lGain[0])}, ${formatNumber(lGain[1])}]ᵀ` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={2.2} narrowAspect={1.4} build={buildState} />
        <ResponsiveChart aspect={2.2} narrowAspect={1.4} build={buildCost} />
      </div>
    </FigureFrame>
  )
}
