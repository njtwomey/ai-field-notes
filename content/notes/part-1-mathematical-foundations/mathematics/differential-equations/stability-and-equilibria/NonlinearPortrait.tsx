import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { classify2, directionField, formatEig, integrate, type Mat2 } from '../_shared/ode'

type System = 'pendulum' | 'double-well' | 'predator-prey'
type Spec = {
  label: string
  x: [number, number]
  y: [number, number]
  start: [number, number]
  f: (x: number, y: number) => [number, number]
  fixed: [number, number][]
  jac: (x: number, y: number) => Mat2
  duration: number
}

function spec(system: System, gamma: number): Spec {
  if (system === 'pendulum')
    return {
      label: 'damped pendulum',
      x: [-7, 7],
      y: [-3.5, 3.5],
      start: [-6, 3],
      f: (x, y) => [y, -Math.sin(x) - gamma * y],
      fixed: [-2 * Math.PI, -Math.PI, 0, Math.PI, 2 * Math.PI].map((x) => [x, 0]),
      jac: (x) => [
        [0, 1],
        [-Math.cos(x), -gamma],
      ],
      duration: 30,
    }
  if (system === 'double-well')
    return {
      label: 'gradient flow on a double well',
      x: [-2, 2],
      y: [-1.5, 1.5],
      start: [0.05, 1.4],
      f: (x, y) => [x - x ** 3, -y],
      fixed: [
        [-1, 0],
        [0, 0],
        [1, 0],
      ],
      jac: (x) => [
        [1 - 3 * x * x, 0],
        [0, -1],
      ],
      duration: 12,
    }
  return {
    label: 'predator and prey',
    x: [0, 3.2],
    y: [0, 3.2],
    start: [0.5, 0.5],
    f: (x, y) => [x * (1 - y), y * (x - 1)],
    fixed: [
      [0, 0],
      [1, 1],
    ],
    jac: (x, y) => [
      [1 - y, -x],
      [y, x - 1],
    ],
    duration: 20,
  }
}

// The player shows the trajectory in FRAMES − 1 equal slices of the system's duration.
const FRAMES = 241

const SYSTEMS: { value: System; label: string }[] = [
  { value: 'pendulum', label: 'pendulum' },
  { value: 'double-well', label: 'double well' },
  { value: 'predator-prey', label: 'predator–prey' },
]

export function NonlinearPortrait() {
  const tk = useTokens()
  const { values, set } = useParams({ system: 'pendulum' as System, gamma: 0.5 })
  const { system, gamma } = values
  const s = useMemo(() => spec(system, gamma), [system, gamma])
  // A dragged start belongs to the system it was dragged in; another system opens at its own default start.
  const [picked, setPicked] = useState<{ system: System; start: [number, number] } | null>(null)
  const start = picked?.system === system ? picked.start : s.start

  const field = useMemo(() => directionField(s.f, s.x, s.y, 17, 11), [s])
  const path = useMemo(
    () => integrate((_t, p) => s.f(p[0], p[1]), start, 0, s.duration, Math.round(s.duration * 30), 50),
    [s, start],
  )
  const kinds = useMemo(() => s.fixed.map(([x, y]) => classify2(s.jac(x, y))), [s])
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new trajectory (system, damping or start) opens at t = 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [path, pause, seek])
  // The solver takes 30 steps per time unit; it stops early if the state leaves the bound.
  const last = Math.min(Math.round((playback.frame / (FRAMES - 1)) * (path.xs.length - 1)), path.xs.length - 1)
  const traced = useMemo(() => path.xs.slice(0, last + 1), [path, last])
  const now = path.xs[last]

  const build = useCallback(
    (fig: Figure) => {
      const stable = s.fixed.filter((_, i) => isStable(kinds[i].kind))
      const other = s.fixed.filter((_, i) => !isStable(kinds[i].kind))
      return cartesian(
        [
          lines([
            {
              name: 'whole trajectory',
              x: path.xs.map((p) => p[0]),
              y: path.xs.map((p) => p[1]),
              colour: tk.tab0,
              opacity: 0.3,
            },
            { name: 'trajectory', x: traced.map((p) => p[0]), y: traced.map((p) => p[1]), colour: tk.tab0 },
          ]),
          points([
            { name: 'stable equilibria', x: stable.map((p) => p[0]), y: stable.map((p) => p[1]), colour: tk.tab1 },
            {
              name: 'unstable or neutral equilibria',
              x: other.map((p) => p[0]),
              y: other.map((p) => p[1]),
              colour: tk.tab2,
            },
            { name: 'start', x: [start[0]], y: [start[1]], colour: tk.fg },
            { name: 'state at time t', x: [now[0]], y: [now[1]], colour: tk.fg, symbol: 'diamond', size: 8 },
          ]),
          vectorField(field, { colour: tk.muted, head: 5, width: 1 }),
        ],
        {
          figure: fig,
          x: { label: system === 'pendulum' ? 'angle θ' : system === 'predator-prey' ? 'prey x' : 'x', limits: s.x },
          y: {
            label: system === 'pendulum' ? 'velocity ω' : system === 'predator-prey' ? 'predators y' : 'y',
            limits: s.y,
          },
        },
      )
    },
    [path, traced, now, s, kinds, start, field, system, tk],
  )

  // Show each distinct equilibrium type once; the pendulum repeats its two types every 2π.
  const shown = s.fixed
    .map((p, i) => ({ p, k: kinds[i] }))
    .filter(({ p }) => system !== 'pendulum' || (p[0] >= 0 && p[0] <= Math.PI))

  return (
    <FigureFrame
      title="Equilibria of nonlinear systems"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <>
          <Choice label="system" value={system} options={SYSTEMS} onChange={(v) => set({ system: v })} />
          {system === 'pendulum' && (
            <NumberField
              label="damping γ"
              value={gamma}
              onChange={(v) => set({ gamma: v })}
              min={0}
              max={1.5}
              step={0.05}
            />
          )}
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(f) => `$t$ = ${formatNumber(((f / (FRAMES - 1)) * (path.xs.length - 1)) / 30)}`}
            />
          </div>
        </>
      }
      readouts={shown.map(({ p, k }) => ({
        label: `(${formatNumber(p[0])}, ${formatNumber(p[1])})`,
        value: `${k.kind}; λ = ${formatEig(k.values[0], formatNumber)}, ${formatEig(k.values[1], formatNumber)}`,
      }))}
      caption="Arrows show the vector field. Drag the ink start point to launch a trajectory, and play to watch the state (ink diamond) travel along it. Equilibria are marked on the plot and listed below, each classified by the eigenvalues of the Jacobian there. In the pendulum, lower the damping to zero and the stable spirals become centres; in the double well, starts on either side of the y-axis fall into different minima."
    >
      <ResponsiveChart
        aspect={1.9}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggablePoints
            points={[start]}
            onChange={(next) => {
              const p = next[0]
              if (p !== undefined) setPicked({ system, start: [p[0], p[1]] })
            }}
            constrain={inBox(s.x, s.y)}
            colour="var(--wb-fg, #0a0a0a)"
            labels={['start']}
          />
        }
      />
    </FigureFrame>
  )
}

const isStable = (kind: string) => kind.startsWith('stable')
