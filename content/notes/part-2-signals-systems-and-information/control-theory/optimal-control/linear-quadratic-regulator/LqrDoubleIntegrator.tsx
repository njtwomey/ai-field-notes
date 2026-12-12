import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  chain,
  Controls,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dlqr, eig2, formatComplex, matvec, type Mat } from '../../_shared/control'

const H = 0.1
const STEPS = 100
/** Double integrator (position, velocity) under a zero-order hold with sample time H. */
const A: Mat = [
  [1, H],
  [0, 1],
]
const B: Mat = [[(H * H) / 2], [H]]

export function LqrDoubleIntegrator() {
  // The weights are held as values; p0 and v0 are set on the chart only.
  const { values, set } = useParams({ q1: 1, q2: 0.1, r: 1, p0: 3, v0: 0 })
  const tokens = useTokens()

  const sol = useMemo(() => {
    const Q: Mat = [
      [values.q1, 0],
      [0, values.q2],
    ]
    const R: Mat = [[values.r]]
    const { P, K } = dlqr(A, B, Q, R)
    const Acl: Mat = A.map((row, i) => row.map((v, j) => v - B[i][0] * K[0][j]))
    return { Q, R, P, K: K[0], poles: eig2(Acl) }
  }, [values.q1, values.q2, values.r])

  const traj = useMemo(() => {
    let x = [values.p0, values.v0]
    const t: number[] = []
    const pos: number[] = []
    const vel: number[] = []
    const u: number[] = []
    let cost = 0
    for (let k = 0; k <= STEPS; k++) {
      const uk = -(sol.K[0] * x[0] + sol.K[1] * x[1])
      t.push(k * H)
      pos.push(x[0])
      vel.push(x[1])
      u.push(uk)
      cost += sol.Q[0][0] * x[0] ** 2 + sol.Q[1][1] * x[1] ** 2 + sol.R[0][0] * uk ** 2
      const ax = matvec(A, x)
      x = [ax[0] + B[0][0] * uk, ax[1] + B[1][0] * uk]
    }
    // The optimal infinite-horizon cost from x₀ is x₀ᵀPx₀; the sum above truncates it at 10 s.
    const predicted =
      sol.P[0][0] * values.p0 ** 2 + 2 * sol.P[0][1] * values.p0 * values.v0 + sol.P[1][1] * values.v0 ** 2
    return { t, pos, vel, u, cost, predicted }
  }, [sol, values.p0, values.v0])

  const peakU = Math.max(...traj.u.map(Math.abs))
  const upper = sol.poles.find((z) => z.im >= 0) ?? sol.poles[0]
  const yRange = useHeldRange([...traj.pos, ...traj.vel, ...traj.u])

  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'state trajectory', x: traj.pos, y: traj.vel, colour: tokens.tab0 }]),
          points([{ name: 'target', x: [0], y: [0], colour: tokens.muted }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'position', limits: [-4, 4] },
          y: { label: 'velocity', limits: [-4, 4] },
        },
      ),
    [traj, tokens],
  )
  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'position', x: traj.t, y: traj.pos, colour: tokens.tab0 },
            { name: 'velocity', x: traj.t, y: traj.vel, colour: tokens.tab1 },
            { name: 'control u', x: traj.t, y: traj.u, colour: tokens.tab2 },
          ]),
        ],
        { figure: fig, x: { label: 'time t (s)', limits: [0, STEPS * H] }, y: { label: 'value', limits: yRange } },
      ),
    [traj, yRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="LQR on a double integrator"
      caption="A unit mass on a frictionless track, pushed by a force u, sampled every 0.1 s. The regulator minimises Σ q₁·position² + q₂·velocity² + r·u². Drag the starting state in the phase plane (left). Raising q₁ relative to r buys a faster return to the origin with larger forces; raising r makes the controller frugal and slow; raising q₂ damps the motion. Whatever the weights, the closed loop is stable. The optimal cost x₀ᵀPx₀ equals the simulated sum once the state has settled within the 10 s shown."
      controls={
        <Controls>
          <NumberField
            label="position weight q₁"
            value={values.q1}
            onChange={(v) => set({ q1: v })}
            min={0.01}
            max={100}
            log
            ladder={LADDER}
          />
          <NumberField
            label="velocity weight q₂"
            value={values.q2}
            onChange={(v) => set({ q2: v })}
            min={0.01}
            max={100}
            log
            ladder={LADDER}
          />
          <NumberField
            label="control weight r"
            value={values.r}
            onChange={(v) => set({ r: v })}
            min={0.01}
            max={100}
            log
            ladder={LADDER}
          />
        </Controls>
      }
      readouts={[
        { label: 'gain K', value: `[${formatNumber(sol.K[0])}, ${formatNumber(sol.K[1])}]` },
        {
          label: 'closed-loop eigenvalues',
          value:
            formatComplex(upper, 3) +
            (Math.abs(upper.im) > 1e-9 ? ' and conjugate' : `, ${formatComplex(sol.poles[1], 3)}`),
        },
        { label: 'cost x₀ᵀPx₀', value: formatNumber(traj.predicted) },
        { label: 'simulated cost (10 s)', value: formatNumber(traj.cost) },
        { label: 'peak |u|', value: formatNumber(peakU) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildPhase}
          overlay={
            <DraggablePoints
              points={[[values.p0, values.v0]]}
              labels={['initial state']}
              colour={tokens.fg}
              constrain={KEEP_STATE}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ p0: p[0], v0: p[1] })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.1} narrowAspect={1.6} build={buildTime} />
      </div>
    </FigureFrame>
  )
}

/** Half-decade suggestions for the weights. */
const LADDER = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
/** The starting state as its sliders kept it: inside [−4, 4]² on a grid of 0.05. */
const KEEP_STATE = chain(onGrid(0.05), inBox([-4, 4], [-4, 4]))

/** An axis range that only grows: the union of every data range seen so far, made nice. */
function useHeldRange(values: readonly number[]): Range {
  const fit = niceRange(padRange(extentOf(values.filter(Number.isFinite)) ?? [0, 1], 0.04))
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}
