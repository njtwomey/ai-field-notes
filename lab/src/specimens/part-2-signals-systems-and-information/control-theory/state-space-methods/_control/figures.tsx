/**
 * State feedback on the linearised cart-pole and the double integrator: omai-engine's `control.lqr` (gain K, Riccati
 * solution S and closed-loop poles) and `control.acker`, and the closed loop ẋ = (A − BK)x simulated exactly by
 * `initial(ss(A − BK, B, C, 0), x0)` with the force u = −Kx read from the states.
 */
import { control } from 'omai-engine/dynamics'
import { initial, poles, ss } from 'omai-engine/systems'
import { add, matmul, mul, sub, toArray, toFlat, transpose, type TensorLike } from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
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

/** Several traces as one NaN-separated line: the whole run drawn faintly behind the part played so far. */
function ghost(t: readonly number[], ys: readonly (readonly number[])[]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (const v of ys) {
    x.push(...t, Number.NaN)
    y.push(...v, Number.NaN)
  }
  return { x, y }
}

const times = (dt: number, tEnd: number) => Array.from({ length: Math.round(tEnd / dt) + 1 }, (_, i) => i * dt)

/** The closed loop ẋ = (A − BK)x from x0, sampled at the times: states (rows), outputs (rows) and the force u = −Kx. */
function closedLoop(a: TensorLike, b: TensorLike, c: number[][], K: readonly number[], x0: number[], t: number[]) {
  const acl = sub(a, matmul(b, [K.slice()]))
  const d = c.map(() => [0])
  const r = initial(ss(acl, b, c, d), x0, { t })
  const x = toArray(r.x) as number[][]
  const y = c.length > 1 ? (toArray(r.y) as number[][]) : toFlat(r.y).map((v) => [v])
  const u = x.map((row) => -row.reduce((acc, v, i) => acc + (K[i] ?? 0) * v, 0))
  return { x, y, u }
}

/** The largest entry of the continuous Riccati residual AᵀS + SA − SBR⁻¹BᵀS + Q (R a scalar). */
function riccatiResidual(a: TensorLike, b: TensorLike, q: TensorLike, r: number, s: TensorLike): number {
  const sb = matmul(s, b)
  const res = add(add(matmul(transpose(a), s), matmul(s, a)), sub(q, mul(matmul(sb, transpose(sb)), 1 / r)))
  return Math.max(...toFlat(res).map(Math.abs))
}

const formatPole = (re: number, im: number) =>
  Math.abs(im) < 1e-9 ? fmt(re) : `${fmt(re)} ${im < 0 ? '−' : '+'} ${fmt(Math.abs(im))}i`

// ── The linearised cart-pole ─────────────────────────────────────────────────────────────────────────────────────────
// States (x, ẋ, θ, θ̇) about the upright position; input: the force on the cart (per unit cart mass).

const CART_A = [
  [0, 1, 0, 0],
  [0, 0, -0.98, 0],
  [0, 0, 0, 1],
  [0, 0, 21.56, 0],
]
const CART_B = [[0], [1], [0], [-2]]
const CART_C = [
  [1, 0, 0, 0],
  [0, 0, 1, 0],
]

const cartPoleQ = (angleWeight: number) => [
  [1, 0, 0, 0],
  [0, 0.1, 0, 0],
  [0, 0, angleWeight, 0],
  [0, 0, 0, 0.1],
]

/** Half-width and height of the drawn cart, and the drawn pole's length (m). */
const CART_W = 0.2
const CART_H = 0.12
const POLE = 0.6
const CART_T = times(0.02, 6)

export function LqrCartPoleSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ logQ: 1, logR: -0.3, theta0: 0.2 })
  const { logQ, logR, theta0 } = values
  const result = useMemo(() => {
    const q = cartPoleQ(10 ** logQ)
    const r = 10 ** logR
    const lqr = control.lqr(CART_A, CART_B, q, [[r]])
    return { K: toFlat(lqr.K), E: lqr.E, residual: riccatiResidual(CART_A, CART_B, q, r, lqr.S) }
  }, [logQ, logR])
  const run = useMemo(() => {
    const loop = closedLoop(CART_A, CART_B, CART_C, result.K, [0, 0, theta0, 0], CART_T)
    const cart = loop.y.map((row) => row[0] ?? Number.NaN)
    const angle = loop.y.map((row) => row[1] ?? Number.NaN)
    // The drawing's range: every cart position with the pole either side of it, held for the whole run.
    const lo = Math.min(...cart) - POLE - CART_W
    const hi = Math.max(...cart) + POLE + CART_W
    return { t: CART_T, cart, angle, force: loop.u, xRange: [lo, hi] as [number, number] }
  }, [result, theta0])
  const playback = usePlayback(CART_T.length, { fps: 60 })
  const i = Math.min(playback.frame, CART_T.length - 1)
  const { t, cart, angle, force } = run

  const states = useMemo(() => ghost(t, [cart, angle]), [t, cart, angle])
  const effort = useMemo(() => ghost(t, [force]), [t, force])
  const c = cart[i] ?? 0
  const th = angle[i] ?? 0
  const tip: [number, number] = [c + POLE * Math.sin(th), CART_H + POLE * Math.cos(th)]
  const K = result.K
  const slowest = Math.max(...result.E.re)
  const sRange = useHeldRange(padRange(extentOf([...cart, ...angle, theta0]) ?? [-1, 1], 0.05))
  const uRange = useHeldRange(padRange(extentOf(force) ?? [-1, 1], 0.05))
  const buildCart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'track', x: run.xRange, y: [0, 0], colour: tk.muted },
            {
              name: 'cart',
              x: [c - CART_W, c + CART_W, c + CART_W, c - CART_W, c - CART_W],
              y: [0, 0, CART_H, CART_H, 0],
              colour: tk.tab0,
            },
            { name: 'pole', x: [c, tip[0]], y: [CART_H, tip[1]], colour: tk.tab1 },
          ]),
          points([{ name: 'bob', x: [tip[0]], y: [tip[1]], colour: tk.tab1 }]),
        ],
        {
          figure: fig,
          x: { label: 'x (m)', limits: run.xRange },
          y: { limits: [-0.1, CART_H + POLE + 0.1] },
          aspect: 'equal',
          legend: false,
        },
      ),
    [run.xRange, c, tip[0], tip[1], tk],
  )
  const buildStates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'whole run', x: states.x, y: states.y, colour: tk.muted, width: 1 },
            { name: 'cart position x', x: t.slice(0, i + 1), y: cart.slice(0, i + 1), colour: tk.tab0 },
            { name: 'pole angle θ', x: t.slice(0, i + 1), y: angle.slice(0, i + 1), colour: tk.tab1 },
          ]),
          points([
            { name: 'cart position x', x: [t[i] ?? 0], y: [cart[i] ?? 0], colour: tk.tab0 },
            { name: 'pole angle θ', x: [t[i] ?? 0], y: [angle[i] ?? 0], colour: tk.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 't (s)', limits: [0, 6] }, y: { label: 'x (m), θ (rad)', limits: sRange } },
      ),
    [states, t, cart, angle, i, sRange, tk],
  )
  const buildForce = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'whole run', x: effort.x, y: effort.y, colour: tk.muted, width: 1 },
            { name: 'force u = −Kx', x: t.slice(0, i + 1), y: force.slice(0, i + 1), colour: tk.tab2 },
          ]),
          points([{ name: 'force u = −Kx', x: [t[i] ?? 0], y: [force[i] ?? 0], colour: tk.tab2 }]),
        ],
        { figure: fig, x: { label: 't (s)', limits: [0, 6] }, y: { label: 'u', limits: uRange } },
      ),
    [effort, t, force, i, uRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="LQR balances a cart-pole"
      purpose="The optimal gain K = R⁻¹BᵀP trades the angle error against control effort: a heavier angle weight or a cheaper force catches the pole faster with a larger push."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · cost" columns={2}>
            <NumberField
              label="log₁₀ angle weight q_θ"
              value={logQ}
              onChange={(v) => set({ logQ: v })}
              min={-1}
              max={3}
              step={0.1}
            />
            <NumberField
              label="log₁₀ force weight R"
              value={logR}
              onChange={(v) => set({ logR: v })}
              min={-2}
              max={2}
              step={0.1}
            />
          </ControlPanel>
          <ControlPanel title="2 · start" columns={1}>
            <NumberField
              label="initial angle θ₀ (rad)"
              value={theta0}
              onChange={(v) => set({ theta0: v })}
              min={-0.4}
              max={0.4}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="3 · time t" columns={1}>
            <Player controller={playback} stamp={(k) => `t = ${(t[k] ?? 0).toFixed(2)} s`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 't', value: `${fmt(t[i] ?? 0)} s` },
        { label: 'θ(t)', value: `${fmt(angle[i] ?? Number.NaN)} rad` },
        { label: 'u(t)', value: fmt(force[i] ?? Number.NaN) },
        { label: 'K', value: K.map(fmt).join(', ') },
        { label: 'peak |u|', value: fmt(Math.max(...force.map(Math.abs))) },
        { label: 'slowest closed-loop Re λ', value: fmt(slowest) },
        { label: 'Riccati residual (max entry)', value: result.residual.toExponential(1) },
      ]}
      caption="The linearised cart-pole (upright at θ = 0) under u = −Kx from rest at angle θ₀. Play to watch the loop catch the pole: left, the cart and pole at time t; right, the states and the force up to t over the whole run in grey. Drag the horizontal line on the states panel to change θ₀. The cart runs in the direction the pole leans, to bring its base back under the pole, then returns to the origin. Axes are held while the weights change."
    >
      <div className="grid gap-2 md:grid-cols-[1fr_1.4fr]">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={0.95} build={buildCart} />
        <div className="flex min-w-0 flex-col gap-1">
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / 190}
            narrowAspect={2.2}
            build={buildStates}
            group="lqr-cart-pole"
            overlay={
              <DraggableLine
                axis="y"
                value={theta0}
                onChange={(v) => set({ theta0: Math.round(Math.min(0.4, Math.max(-0.4, v)) * 100) / 100 })}
                min={-0.4}
                max={0.4}
                step={0.01}
                label="θ₀"
                colour={tk.tab1}
              />
            }
          />
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / 130}
            narrowAspect={3.2}
            build={buildForce}
            group="lqr-cart-pole"
          />
        </div>
      </div>
    </FigureFrame>
  )
}

// From expensive control (R = 10³) to cheap (R = 10⁻³), the order the player sweeps.
const R_SWEEP = Array.from({ length: 61 }, (_, i) => 3 - (6 * i) / 60)
/** The open-loop poles of the cart-pole: two at 0 and ±4.64. */
const OPEN = poles(ss(CART_A, CART_B, CART_C, [[0], [0]]))

export function LqrPolesSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ qTheta: 10 })
  const { qTheta } = values
  // Every R of the sweep solved once; the player walks through them.
  const sweep = useMemo(
    () => R_SWEEP.map((lr) => control.lqr(CART_A, CART_B, cartPoleQ(qTheta), [[10 ** lr]]).E),
    [qTheta],
  )
  const playback = usePlayback(R_SWEEP.length, { fps: 60 })
  const k = Math.min(playback.frame, R_SWEEP.length - 1)
  const locus = useMemo(() => ({ x: sweep.flatMap((p) => p.re), y: sweep.flatMap((p) => p.im) }), [sweep])
  const current = sweep[k] ?? { re: [], im: [] }
  // The axes are fitted to the whole locus of this q_θ, so they hold while the player sweeps.
  const reRange = padRange(extentOf([...locus.x, ...OPEN.re]) ?? [-1, 1], 0.05)
  const imRange = padRange(extentOf([...locus.y, ...OPEN.im]) ?? [-1, 1], 0.05)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'locus over R', x: locus.x, y: locus.y, colour: tk.muted, size: 4 },
            { name: 'open-loop poles', x: OPEN.re, y: OPEN.im, colour: tk.tab1, symbol: 'cross', size: 12 },
            { name: 'closed-loop poles', x: current.re, y: current.im, colour: tk.fg, size: 9 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'Re λ', limits: reRange },
          y: { label: 'Im λ', limits: imRange },
          aspect: 'equal',
        },
      ),
    [locus, current, reRange[0], reRange[1], imRange[0], imRange[1], tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="LQR poles as control gets cheaper"
      purpose="As the force weight R falls the closed-loop poles move from the stable mirror images of the open-loop poles out to infinity along asymptotes: the symmetric root locus."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · cost" columns={1}>
            <NumberField
              label="angle weight q_θ"
              value={qTheta}
              onChange={(v) => set({ qTheta: v })}
              min={1}
              max={100}
              step={1}
            />
          </ControlPanel>
          <ControlPanel title="2 · sweep log₁₀ R" columns={1}>
            <Player controller={playback} stamp={(j) => `log₁₀ R = ${(R_SWEEP[j] ?? 0).toFixed(1)}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'R', value: fmt(10 ** (R_SWEEP[k] ?? 0)) },
        {
          label: 'closed-loop poles',
          value: current.re.map((r, j) => formatPole(r, current.im[j] ?? 0)).join(', '),
        },
      ]}
      caption="Play to sweep the force weight R from 10³ down to 10⁻³ and watch the closed-loop poles (ink) travel along the locus (grey, every R of the sweep). Crosses: the open-loop poles of the cart-pole, two at 0 and ±4.64. Expensive control (large R) only reflects the unstable pole into the left half-plane; cheap control drives every pole far left."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}

// ── Pole placement on the double integrator ──────────────────────────────────────────────────────────────────────────

const DI_A = [
  [0, 1],
  [0, 0],
]
const DI_B = [[0], [1]]
const DI_C = [[1, 0]]
const DI_T = times(0.02, 8)

type Run = { x: number[]; v: number[]; u: number[] }

/** The closed-loop response of the double integrator from x = 1 at rest under u = −Kx: x, ẋ and u. */
function doubleIntegratorRun(K: readonly number[]): Run {
  const r = closedLoop(DI_A, DI_B, DI_C, K, [1, 0], DI_T)
  return { x: r.x.map((s) => s[0] ?? Number.NaN), v: r.x.map((s) => s[1] ?? Number.NaN), u: r.u }
}

export function PolePlacementSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ logR: 0, re: -1, im: 1.5 })
  const { logR, re, im } = values
  const K = useMemo(() => {
    try {
      return toFlat(
        control.acker(DI_A, DI_B, [
          { re, im },
          { re, im: -im },
        ]),
      )
    } catch {
      return null
    }
  }, [re, im])
  const optimal = useMemo(() => {
    const s = control.lqr(
      DI_A,
      DI_B,
      [
        [1, 0],
        [0, 1],
      ],
      [[10 ** logR]],
    )
    return { K: toFlat(s.K), E: s.E }
  }, [logR])
  const placed = useMemo(() => (K ? doubleIntegratorRun(K) : null), [K])
  const lq = useMemo(() => doubleIntegratorRun(optimal.K), [optimal])
  const t = DI_T
  const playback = usePlayback(t.length, { fps: 60 })
  const i = Math.min(playback.frame, t.length - 1)

  const phase = useMemo(() => {
    const runs = placed ? [placed, lq] : [lq]
    return { x: runs.flatMap((r) => [...r.x, Number.NaN]), y: runs.flatMap((r) => [...r.v, Number.NaN]) }
  }, [placed, lq])
  const response = useMemo(
    () =>
      ghost(
        t,
        (placed ? [placed, lq] : [lq]).flatMap((r) => [r.x, r.u]),
      ),
    [t, placed, lq],
  )
  const named = [
    { run: placed, name: 'pole placement', colour: tk.tab0 },
    { run: lq, name: 'LQR', colour: tk.tab2 },
  ]
  const Kp = K ?? [Number.NaN, Number.NaN]
  const cost = (r: Run | null) =>
    r
      ? r.x.reduce((acc, x, k) => acc + 0.02 * (x * x + (r.v[k] ?? 0) ** 2 + 10 ** logR * (r.u[k] ?? 0) ** 2), 0)
      : Number.NaN
  const fin = (v: readonly number[]) => v.filter(Number.isFinite)
  const pRangeX = useHeldRange(padRange(extentOf(fin(phase.x)) ?? [-1, 1], 0.05))
  const pRangeY = useHeldRange(padRange(extentOf(fin(phase.y)) ?? [-1, 1], 0.05))
  const rRange = useHeldRange(padRange(extentOf(fin(response.y)) ?? [-1, 1], 0.05))
  const buildPoles = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [0] }, { colour: tk.muted, dash: 'dashed' }),
          points([
            { name: 'pole placement', x: [re, re], y: [im, -im], colour: tk.tab0 },
            { name: 'LQR', x: optimal.E.re, y: optimal.E.im, colour: tk.tab2 },
          ]),
        ],
        { figure: fig, x: { label: 'Re λ', limits: [-4, 1] }, y: { label: 'Im λ', limits: [-3.2, 3.2] } },
      ),
    [re, im, optimal, tk],
  )
  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'whole run', x: phase.x, y: phase.y, colour: tk.muted, width: 1 },
            ...named.flatMap(({ run, name, colour }) =>
              run ? [{ name, x: run.x.slice(0, i + 1), y: run.v.slice(0, i + 1), colour }] : [],
            ),
          ]),
          points(
            named.flatMap(({ run, name, colour }) =>
              run ? [{ name, x: [run.x[i] ?? 0], y: [run.v[i] ?? 0], colour }] : [],
            ),
          ),
        ],
        { figure: fig, x: { label: 'x', limits: pRangeX }, y: { label: 'ẋ', limits: pRangeY }, legend: false },
      ),
    [phase, placed, lq, i, pRangeX, pRangeY, tk],
  )
  const buildResponse = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'whole run', x: response.x, y: response.y, colour: tk.muted, width: 1 },
            ...named.flatMap(({ run, name, colour }) =>
              run
                ? [
                    { name, x: t.slice(0, i + 1), y: run.x.slice(0, i + 1), colour },
                    {
                      name: `${name} u`,
                      x: t.slice(0, i + 1),
                      y: run.u.slice(0, i + 1),
                      colour,
                      dash: 'dashed' as const,
                    },
                  ]
                : [],
            ),
          ]),
        ],
        { figure: fig, x: { label: 't (s)', limits: [0, 8] }, y: { label: 'x, u', limits: rRange } },
      ),
    [response, placed, lq, t, i, rRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pole placement against LQR"
      purpose="Choosing the closed-loop poles fixes the gain K by Ackermann's formula; LQR chooses them for you by minimising ∫ xᵀx + R u² dt. Real parts set the decay rate and imaginary parts the oscillation."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · designs" columns={1}>
            <NumberField
              label="LQR log₁₀ R"
              value={logR}
              onChange={(v) => set({ logR: v })}
              min={-2}
              max={2}
              step={0.1}
            />
          </ControlPanel>
          <ControlPanel title="2 · time t" columns={1}>
            <Player controller={playback} stamp={(k) => `t = ${(t[k] ?? 0).toFixed(2)} s`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'pole placement K', value: Kp.map(fmt).join(', ') },
        { label: 'LQR K', value: optimal.K.map(fmt).join(', ') },
        {
          label: 'LQR poles',
          value: optimal.E.re.map((r, k) => formatPole(r, optimal.E.im[k] ?? 0)).join(', '),
        },
        { label: '∫ x² + ẋ² + Ru² (placement, LQR)', value: `${fmt(cost(placed))}, ${fmt(cost(lq))}` },
      ]}
      caption="The double integrator ẍ = u starts at x = 1 at rest under u = −Kx. Drag the upper pole of the pole-placement design in the complex plane (its conjugate follows); LQR's poles (Q = I, weight R on the force) are the second pair. Play to watch both designs bring the state to the origin: the phase plane (x, ẋ) and the responses x(t) (solid) and u(t) (dashed), with the whole runs in grey. LQR never costs more than pole placement by its own measure; poles in the right half-plane give a growing response."
    >
      <div className="grid gap-2 md:grid-cols-[1fr_1fr_1.3fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={0.8}
          build={buildPoles}
          overlay={
            <DraggablePoints
              points={[[re, im]]}
              constrain={inBox([-4, 0.8], [0, 3])}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ re: Math.round(q[0] * 100) / 100, im: Math.round(q[1] * 100) / 100 })
              }}
              colour={tk.tab0}
              labels={['pole']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={0.8} build={buildPhase} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1.05} build={buildResponse} />
      </div>
    </FigureFrame>
  )
}
