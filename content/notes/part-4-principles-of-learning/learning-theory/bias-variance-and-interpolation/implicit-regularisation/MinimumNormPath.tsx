import { useCallback, useMemo } from 'react'
import { lstsq } from 'omai-engine/numerics/linalg'
import { minimizer, sgd } from 'omai-engine/optim'
import { dot, mul, square, sub, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
const R = 4
const HANDLE = chain(onGrid(0.1), inBox([-R, R], [-R, R]))
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const fmtVec = (v: Vec) => `(${fmt(v[0])}, ${fmt(v[1])})`

/** Gradient descent on one squared-error equation in two unknowns, from the origin and from a chosen start. */
function descend(x: Vec, y: number, start: Vec, eta: number, steps: number): Vec[] {
  // Plain gradient descent (the engine's SGD without momentum) on ½(y − xᵀw)²; the path starts at `start`.
  const loss = (w: Value) => mul(square(sub(y, dot(x, w))), 0.5)
  const alg = minimizer((w) => loss(w as Value), tensor(start), sgd({ learningRate: eta }))
  const path: Vec[] = []
  for (const { state } of iterate(alg, { maxSteps: steps })) {
    const [w1, w2] = toFlat(state.params as Value)
    path.push([w1, w2])
  }
  return path
}

/**
 * Gradient descent on the single equation xᵀw = y in two unknowns. Every gradient is a multiple of x, so the iterates
 * move along x and keep the start's component along the line of solutions. From the origin they reach the
 * minimum-norm solution; from any other start they reach the start's projection onto the line.
 */
export function MinimumNormPath() {
  const tk = useTokens()
  const { values, set } = useParams({ x1: 1, x2: 2, w01: 2, w02: 0, y: 3, eta: 0.1, steps: 20 })
  const x: Vec = useMemo(() => [values.x1, values.x2], [values.x1, values.x2])
  const start: Vec = useMemo(() => [values.w01, values.w02], [values.w01, values.w02])

  const xx = x[0] * x[0] + x[1] * x[1]
  const ok = xx > 1e-6
  const minNorm: Vec = useMemo(() => {
    if (!ok) return [0, 0]
    const [w1, w2] = toFlat(lstsq([x], [values.y]))
    return [w1, w2]
  }, [x, values.y, ok])
  const fromZero = useMemo(
    () => (ok ? descend(x, values.y, [0, 0], values.eta, values.steps) : [[0, 0] as Vec]),
    [x, values.y, values.eta, values.steps, ok],
  )
  const fromStart = useMemo(
    () => (ok ? descend(x, values.y, start, values.eta, values.steps) : [start]),
    [x, values.y, start, values.eta, values.steps, ok],
  )
  const walk = usePlayback(Math.max(fromZero.length, 1), { fps: 60 })
  const t = Math.min(walk.frame, fromZero.length - 1, fromStart.length - 1)
  const a = fromZero[t]
  const b = fromStart[t]
  const stable = values.eta * xx < 2

  // The line of solutions {w : xᵀw = y}: through the minimum-norm point, perpendicular to x.
  const n = Math.sqrt(xx) || 1
  const along: Vec = [-x[1] / n, x[0] / n]
  const L = 4 * R
  const lineX = [minNorm[0] - L * along[0], minNorm[0] + L * along[0]]
  const lineY = [minNorm[1] - L * along[1], minNorm[1] + L * along[1]]
  const residual = (w: Vec) => values.y - (x[0] * w[0] + x[1] * w[1])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'solutions $x^\\top w = y$', x: lineX, y: lineY, colour: tk.muted, width: 1, opacity: 0.7 }]),
          vectorField([{ from: [0, 0], to: x, magnitude: 1 }], { colour: tk.fg, head: 10, width: 2 }),
          lines([
            {
              name: 'path from 0',
              x: fromZero.slice(0, t + 1).map((p) => p[0]),
              y: fromZero.slice(0, t + 1).map((p) => p[1]),
              colour: tk.tab0,
              width: 2,
              markers: true,
            },
            {
              name: 'path from $w_0$',
              x: fromStart.slice(0, t + 1).map((p) => p[0]),
              y: fromStart.slice(0, t + 1).map((p) => p[1]),
              colour: tk.tab1,
              width: 2,
              markers: true,
            },
          ]),
          points([
            {
              name: 'minimum-norm solution',
              x: [minNorm[0]],
              y: [minNorm[1]],
              colour: tk.fg,
              size: 9,
              symbol: 'diamond',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$w_1$', limits: [-R, R] },
          y: { label: '$w_2$', limits: [-R, R] },
        },
      ),
    [lineX, lineY, x, fromZero, fromStart, t, minNorm, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gradient descent finds the minimum-norm solution"
      caption="One training example $x$ (arrow) and target $y$: every weight vector on the grey line fits it exactly. Gradient descent on $\frac{1}{2}(y - x^\top w)^2$ moves only along $x$, so it keeps whatever component along the line it started with. From the origin (blue path) it stops at the minimum-norm solution (ink diamond), the point of the line nearest the origin. From the start $w_0$ (orange path) it stops at the projection of $w_0$ onto the line. Drag the tip of $x$ and the start $w_0$, and scrub the steps with the player. With $\eta\|x\|^2 \ge 2$ the iterates diverge."
      playback={walk}
      controls={
        <>
          <NumberField
            label="target $y$"
            value={values.y}
            onChange={(v) => set({ y: v })}
            min={0.5}
            max={6}
            step={0.1}
          />
          <NumberField
            label="step size $\eta$"
            value={values.eta}
            onChange={(v) => set({ eta: v })}
            min={0.001}
            max={2}
            ladder={[0.02, 0.1, 0.3]}
          />
          <NumberField
            label="steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={500}
            integer
            ladder={[10, 20, 100]}
          />
          <div className="w-full">
            <Player controller={walk} stamp={(f) => `step ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step $t$', value: String(t) },
        { label: 'minimum-norm $w^*$', value: fmtVec(minNorm) },
        { label: '$\\|w^*\\|$', value: fmt(Math.hypot(...minNorm)) },
        { label: 'from 0: $\\|w_t\\|$', value: fmt(Math.hypot(...a)) },
        { label: 'from $w_0$: $\\|w_t\\|$', value: fmt(Math.hypot(...b)) },
        { label: 'residual from $w_0$', value: fmt(residual(b)) },
        { label: 'contraction $1 - \\eta\\|x\\|^2$', value: stable ? fmt(1 - values.eta * xx) : 'unstable' },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <>
              <DraggablePoints
                points={[x]}
                constrain={HANDLE}
                colour={tk.tab2}
                labels={['x']}
                onChange={(p) => {
                  const q = p[0]
                  if (q) set({ x1: q[0], x2: q[1] })
                }}
              />
              <DraggablePoints
                points={[start]}
                constrain={HANDLE}
                colour={tk.tab1}
                labels={['w₀']}
                onChange={(p) => {
                  const q = p[0]
                  if (q) set({ w01: q[0], w02: q[1] })
                }}
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
