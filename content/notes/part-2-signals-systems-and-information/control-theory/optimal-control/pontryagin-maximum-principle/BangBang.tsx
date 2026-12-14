import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

/**
 * Time-optimal control of the double integrator ẋ₁ = x₂, ẋ₂ = u with |u| ≤ 1, solved in closed form: one arc with
 * u = ∓1 until the state meets the switching curve x₁ = −½x₂|x₂|, then one arc with u = ±1 along it to the origin.
 */
function solve(x1: number, x2: number) {
  const s = x1 + 0.5 * x2 * Math.abs(x2)
  // σ is the sign of the first arc's input: −1 above the switching curve, +1 below.
  const sigma = s > 0 ? -1 : 1
  const c = -sigma * x1 + 0.5 * x2 * x2
  const t1 = -sigma * x2 + Math.sqrt(Math.max(c, 0))
  const total = t1 + Math.sqrt(Math.max(c, 0))
  const n = 200
  const t: number[] = []
  const p: number[] = []
  const v: number[] = []
  const u: number[] = []
  for (let i = 0; i <= n; i++) {
    const tau = (total * i) / n
    let pos: number
    let vel: number
    let ui: number
    if (tau <= t1) {
      ui = sigma
      vel = x2 + sigma * tau
      pos = x1 + x2 * tau + 0.5 * sigma * tau * tau
    } else {
      const v1 = x2 + sigma * t1
      const p1 = x1 + x2 * t1 + 0.5 * sigma * t1 * t1
      const d = tau - t1
      ui = -sigma
      vel = v1 - sigma * d
      pos = p1 + v1 * d - 0.5 * sigma * d * d
    }
    t.push(tau)
    p.push(pos)
    v.push(vel)
    u.push(ui)
  }
  return { t, p, v, u, t1, total, sigma }
}

const CURVE_V = Array.from({ length: 121 }, (_, i) => -3 + (6 * i) / 120)
const CURVE_X = CURVE_V.map((v) => -0.5 * v * Math.abs(v))
/** The initial state as its two sliders kept it: inside the bounds on a grid of 0.05. */
const KEEP_STATE = chain(onGrid(0.05), inBox([-4, 4], [-3, 3]))

export function BangBang() {
  const { values, set } = useParams({ x1: 2, x2: 1 })
  const tokens = useTokens()
  const sol = useMemo(() => solve(values.x1, values.x2), [values.x1, values.x2])
  // The time axis only grows, so short manoeuvres stay comparable with long ones.
  const tMax = useHeldTop(sol.total)

  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'switching curve x₁ = −½x₂|x₂|',
              x: CURVE_X,
              y: CURVE_V,
              colour: tokens.muted,
              width: 1,
              opacity: 0.7,
            },
            { name: 'optimal trajectory', x: sol.p, y: sol.v, colour: tokens.tab0 },
          ]),
          points([{ name: 'origin', x: [0], y: [0], colour: tokens.fg }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'position x₁', limits: [-6, 6] },
          y: { label: 'velocity x₂', limits: [-4, 4] },
        },
      ),
    [sol, tokens],
  )
  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'u(t)', x: sol.t, y: sol.u, colour: tokens.tab1 }])], {
        figure: fig,
        x: { label: 'time t', limits: [0, tMax] },
        y: { label: 'input u', limits: [-1.5, 1.5] },
      }),
    [sol, tMax, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Time-optimal control is bang-bang"
      caption="The fastest way to bring a unit mass to rest at the origin with a force bounded by $|u| \le 1$. Drag the green initial state (position $x_1$, velocity $x_2$). The minimum principle allows only $u = +1$ or $u = -1$ with at most one switch. Each arc is a parabola; the switch happens where the first parabola meets the switching curve (grey), the only curve along which full thrust in one direction ends exactly at the origin."
      readouts={[
        { label: 'first arc', value: `u = ${sol.sigma > 0 ? '+1' : '−1'}` },
        { label: 'switch time', value: formatNumber(sol.t1) },
        { label: 'minimum time T', value: formatNumber(sol.total) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildPhase}
          overlay={
            <DraggablePoints
              points={[[values.x1, values.x2]]}
              labels={['initial state']}
              colour={tokens.tab2}
              constrain={KEEP_STATE}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ x1: p[0], x2: p[1] })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.4} narrowAspect={1.8} build={buildInput} />
      </div>
    </FigureFrame>
  )
}

/** The largest value seen so far: an axis limit that only grows. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}
