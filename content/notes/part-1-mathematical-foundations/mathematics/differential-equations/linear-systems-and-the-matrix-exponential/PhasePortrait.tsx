import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, type Curve, lines, points, vectorField } from 'omai-render/charts'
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
import { expm } from 'omai-engine/numerics/linalg'
import { toArray } from 'omai-engine/tensor'
import { classify2, directionField, formatEig, integrate, type Mat2 } from '../_shared/ode'

type Preset = 'node' | 'saddle' | 'spiral' | 'centre'
const PRESETS: Record<Preset, Mat2> = {
  node: [
    [-1, 0.5],
    [0, -2],
  ],
  saddle: [
    [1, 1],
    [4, 1],
  ],
  spiral: [
    [0, 1],
    [-1, -0.5],
  ],
  centre: [
    [0, 1],
    [-1, 0],
  ],
}
const R = 3
const RANGE: [number, number] = [-R, R]
const RING = Array.from({ length: 10 }, (_, k) => (2 * Math.PI * (k + 0.5)) / 10)
const SPEC = { min: -3, max: 3, step: 0.1 }
// The player sweeps t over [0, T_END] in FRAMES − 1 equal steps.
const T_END = 6
const FRAMES = 241

const ENTRIES = [
  { key: 'a', label: 'a₁₁' },
  { key: 'b', label: 'a₁₂' },
  { key: 'c', label: 'a₂₁' },
  { key: 'd', label: 'a₂₂' },
] as const
type EntryKey = (typeof ENTRIES)[number]['key']

export function PhasePortrait() {
  const tk = useTokens()
  const { values, set } = useParams({ a: 0, b: 1, c: -1, d: -0.5, x0: 2, y0: 0 })
  const start = useMemo<[number, number]>(() => [values.x0, values.y0], [values.x0, values.y0])
  const m: Mat2 = useMemo(
    () => [
      [values.a, values.b],
      [values.c, values.d],
    ],
    [values.a, values.b, values.c, values.d],
  )
  const preset = (Object.keys(PRESETS) as Preset[]).find((k) => {
    const p = PRESETS[k]
    return p[0][0] === m[0][0] && p[0][1] === m[0][1] && p[1][0] === m[1][0] && p[1][1] === m[1][1]
  })
  const choose = (k: Preset | '') => {
    if (k === '') return
    const p = PRESETS[k]
    set({ a: p[0][0], b: p[0][1], c: p[1][0], d: p[1][1] })
  }

  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new matrix opens at t = 0; dragging x₀ keeps the time.
  useEffect(() => {
    pause()
    seek(0)
  }, [m, pause, seek])
  const time = (playback.frame * T_END) / (FRAMES - 1)

  const info = useMemo(() => classify2(m), [m])
  const f = useMemo(
    () => (_t: number, x: number[]) => [m[0][0] * x[0] + m[0][1] * x[1], m[1][0] * x[0] + m[1][1] * x[1]],
    [m],
  )
  const field = useMemo(() => directionField((x, y) => f(0, [x, y]) as [number, number], RANGE, RANGE, 13, 13), [f])

  const background = useMemo<Curve[]>(() => {
    const out: Curve[] = RING.map((th): Curve => {
      const path = integrate(f, [2.8 * Math.cos(th), 2.8 * Math.sin(th)], 0, 8, 240, 20)
      return { name: 'other trajectories', x: path.xs.map((p) => p[0]), y: path.xs.map((p) => p[1]), colour: tk.muted }
    })
    // Real eigenvectors are invariant lines: a start on one stays on it.
    const { values: eig } = info
    if (eig[0][1] === 0 && Math.abs(info.det) > 1e-9) {
      eig.forEach(([l], i) => {
        const row: [number, number] =
          Math.hypot(m[0][0] - l, m[0][1]) > 1e-9 ? [m[0][0] - l, m[0][1]] : [m[1][0], m[1][1] - l]
        const v = [-row[1], row[0]]
        const n = Math.hypot(v[0], v[1]) || 1
        out.push({
          name: `eigenvector λ${i === 0 ? '₁' : '₂'}`,
          x: [(-5 * v[0]) / n, (5 * v[0]) / n],
          y: [(-5 * v[1]) / n, (5 * v[1]) / n],
          dash: 'dashed',
          colour: [tk.tab2, tk.tab3][i],
        })
      })
    }
    return out
  }, [f, info, m, tk])

  const trajectory = useMemo(() => integrate(f, start, 0, 6, 360, 20), [f, start])
  const E = useMemo(() => toArray(expm(m.map((row) => row.map((v) => v * time)))) as number[][], [m, time])
  const xt = useMemo<[number, number]>(
    () => [E[0][0] * start[0] + E[0][1] * start[1], E[1][0] * start[0] + E[1][1] * start[1]],
    [E, start],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...background,
            {
              name: 'trajectory from x₀',
              x: trajectory.xs.map((p) => p[0]),
              y: trajectory.xs.map((p) => p[1]),
              colour: tk.tab0,
            },
          ]),
          points([
            { name: 'x(t) = eᴬᵗ x₀', x: [xt[0]], y: [xt[1]], colour: tk.tab1 },
            { name: 'x₀', x: [start[0]], y: [start[1]], colour: tk.fg },
          ]),
          vectorField(field, { colour: tk.muted, head: 5, width: 1 }),
        ],
        {
          figure: fig,
          x: { label: 'x₁', limits: RANGE },
          y: { label: 'x₂', limits: RANGE },
          aspect: 'equal',
        },
      ),
    [background, trajectory, xt, start, field, tk],
  )

  return (
    <FigureFrame
      title="Phase portrait of $\dot x = Ax$"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <>
          <Choice
            label="preset"
            value={preset ?? ''}
            onChange={choose}
            options={(Object.keys(PRESETS) as Preset[]).map((k) => ({ value: k, label: k }))}
          />
          {ENTRIES.map(({ key, label }) => (
            <NumberField
              key={key}
              label={label}
              value={values[key]}
              onChange={(v) => {
                const patch: Partial<Record<EntryKey, number>> = {}
                patch[key] = v
                set(patch)
              }}
              min={SPEC.min}
              max={SPEC.max}
              step={SPEC.step}
            />
          ))}
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber((f * T_END) / (FRAMES - 1))}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'type', value: info.kind },
        { label: 'trace', value: formatNumber(info.tr) },
        { label: 'det', value: formatNumber(info.det) },
        { label: 'λ₁', value: formatEig(info.values[0], formatNumber) },
        { label: 'λ₂', value: formatEig(info.values[1], formatNumber) },
        {
          label: 'eᴬᵗ',
          value: `[[${formatNumber(E[0][0])}, ${formatNumber(E[0][1])}], [${formatNumber(E[1][0])}, ${formatNumber(E[1][1])}]]`,
        },
      ]}
      caption="Arrows show the direction of $Ax$ at each point; grey curves are trajectories from a ring of starts, and dashed lines are real eigenvectors. Drag the ink point $x_0$. The coloured point is $e^{At}x_0$; play to watch it travel along the trajectory from $x_0$ as $t$ runs from 0 to 6. Change the entries of $A$, or pick a preset, and watch the portrait change type as the eigenvalues cross between real and complex or change sign."
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[start]}
              onChange={(next) => {
                const p = next[0]
                if (p !== undefined) set({ x0: p[0], y0: p[1] })
              }}
              constrain={inBox(RANGE, RANGE)}
              colour="var(--wb-fg, #0a0a0a)"
              labels={['x₀']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
