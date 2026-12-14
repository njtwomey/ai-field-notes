import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { directionField, integrate } from '../_shared/ode'

type Eq = 'linear' | 'logistic' | 'forced'
type Pt = [number, number]

const SPEC: Record<Eq, { t: [number, number]; x: [number, number]; starts: [Pt, Pt]; label: string }> = {
  linear: {
    t: [0, 4],
    x: [-3, 3],
    starts: [
      [0, 2],
      [0, -1],
    ],
    label: 'ẋ = a x',
  },
  logistic: {
    t: [0, 8],
    x: [-0.5, 1.5],
    starts: [
      [0, 0.1],
      [1, 1.4],
    ],
    label: 'ẋ = x(1 − x)',
  },
  forced: {
    t: [0, 10],
    x: [-2, 2],
    starts: [
      [0, 0],
      [0, 1.8],
    ],
    label: 'ẋ = −x + sin t',
  },
}

/** Right-hand side g(t, x) of ẋ = g(t, x) for each equation. */
function rate(eq: Eq, a: number): (t: number, x: number) => number {
  if (eq === 'linear') return (_t, x) => a * x
  if (eq === 'logistic') return (_t, x) => x * (1 - x)
  return (t, x) => -x + Math.sin(t)
}

/** Slope field of a first-order ODE with two draggable initial conditions and the solution through each. */
export function SlopeField() {
  const tk = useTokens()
  const { values, set } = useParams({ eq: 'linear' as Eq, a: -0.8 })
  const { eq, a } = values
  // Dragged starts belong to the equation they were dragged on; another equation opens at its own defaults.
  const [picked, setPicked] = useState<{ eq: Eq; starts: [Pt, Pt] }>({ eq: 'linear', starts: SPEC.linear.starts })
  const starts = picked.eq === eq ? picked.starts : SPEC[eq].starts
  const spec = SPEC[eq]

  const field = useMemo(() => {
    const g = rate(eq, a)
    return directionField((t, x) => [1, g(t, x)], SPEC[eq].t, SPEC[eq].x, 22, 14)
  }, [eq, a])

  const curves = useMemo(() => {
    const g = rate(eq, a)
    const f = (t: number, x: number[]) => [g(t, x[0])]
    const spec = SPEC[eq]
    return starts.map(([t0, x0]) => {
      const back = integrate(f, [x0], t0, spec.t[0], 200, 50)
      const fwd = integrate(f, [x0], t0, spec.t[1], 400, 50)
      const ts = [...back.ts.slice(1).reverse(), ...fwd.ts]
      const xs = [...back.xs.slice(1).reverse(), ...fwd.xs].map((v) => v[0])
      const complete = fwd.ts[fwd.ts.length - 1] >= spec.t[1] - 1e-9
      return { ts, xs, end: complete ? fwd.xs[fwd.xs.length - 1][0] : NaN }
    })
  }, [eq, a, starts])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(curves.map((c, i) => ({ name: `solution ${i + 1}`, x: c.ts, y: c.xs, colour: [tk.tab0, tk.tab1][i] }))),
          vectorField(field, { colour: tk.muted, head: 0, width: 1.2 }),
          points([
            { name: 'initial conditions', x: starts.map((s) => s[0]), y: starts.map((s) => s[1]), colour: tk.fg },
          ]),
        ],
        { figure: fig, x: { label: 't', limits: spec.t }, y: { label: 'x', limits: spec.x } },
      ),
    [curves, field, starts, spec, tk],
  )

  const drag = useCallback(
    (next: readonly (readonly [number, number])[]) =>
      setPicked((prev) => {
        const base = prev.eq === eq ? prev.starts : SPEC[eq].starts
        const moved: [Pt, Pt] = [
          next[0] === undefined ? base[0] : [next[0][0], next[0][1]],
          next[1] === undefined ? base[1] : [next[1][0], next[1][1]],
        ]
        return { eq, starts: moved }
      }),
    [eq],
  )

  return (
    <FigureFrame
      title="Slope field and solutions"
      width="fill"
      height="auto"
      controls={
        <>
          <Select
            label="equation"
            value={eq}
            options={(Object.keys(SPEC) as Eq[]).map((k) => ({ value: k, label: SPEC[k].label }))}
            onChange={(v) => set({ eq: v })}
          />
          {eq === 'linear' && (
            <NumberField label="rate a" value={a} onChange={(v) => set({ a: v })} min={-1.5} max={1.5} step={0.1} />
          )}
        </>
      }
      readouts={curves.map((c, i) => ({
        label: `solution ${i + 1} at t = ${spec.t[1]}`,
        value: Number.isFinite(c.end) ? formatNumber(c.end) : 'left the plot',
      }))}
      caption="Each short segment has the slope $\dot x$ that the equation assigns to that point $(t, x)$. A solution is a curve that is tangent to every segment it passes. Drag either ink point to move an initial condition; the curve through it is the unique solution with that starting value. Solutions never cross."
    >
      <ResponsiveChart
        aspect={1.9}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggablePoints
            points={starts}
            onChange={drag}
            constrain={inBox(spec.t, spec.x)}
            colour="var(--wb-fg, #0a0a0a)"
            labels={['start 1', 'start 2']}
          />
        }
      />
    </FigureFrame>
  )
}
