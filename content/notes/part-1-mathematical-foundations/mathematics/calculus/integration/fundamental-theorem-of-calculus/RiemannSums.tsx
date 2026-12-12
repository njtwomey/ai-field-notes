import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

type Rule = 'left' | 'midpoint' | 'right'
type Fn = { label: string; f: (x: number) => number; F: (x: number) => number; range: [number, number] }

const FUNCTIONS: Record<'square' | 'sine' | 'bump', Fn> = {
  square: { label: 'x²', f: (x) => x * x, F: (x) => (x * x * x) / 3, range: [0, 2] },
  sine: { label: 'sin x', f: Math.sin, F: (x) => 1 - Math.cos(x), range: [0, Math.PI] },
  bump: {
    label: '1 + x e⁻ˣ',
    f: (x) => 1 + x * Math.exp(-x),
    // ∫₀ˣ t e⁻ᵗ dt = 1 − (1 + x) e⁻ˣ, by parts.
    F: (x) => x + 1 - (1 + x) * Math.exp(-x),
    range: [0, 4],
  },
}

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * Riemann sums converging to the integral (left), and the accumulated area F(x) whose slope at the dragged point equals
 * f(x) there (right): the two halves of the fundamental theorem.
 */
export function RiemannSums() {
  const tokens = useTokens()
  const { values, set } = useParams({ name: 'square' as keyof typeof FUNCTIONS, rule: 'left' as Rule, n: 6 })
  const fn = FUNCTIONS[values.name]
  const [a, b] = fn.range
  const [x0, setX0] = useState(1)
  const x = Math.min(Math.max(x0, a), b)

  const r = useMemo(() => {
    const h = (b - a) / values.n
    const offset = values.rule === 'left' ? 0 : values.rule === 'right' ? 1 : 0.5
    // Each rectangle traced as one closed outline, so the whole set draws as a single shaded line.
    const rx: number[] = []
    const ry: number[] = []
    let sum = 0
    for (let i = 0; i < values.n; i++) {
      const lo = a + i * h
      const height = fn.f(lo + offset * h)
      sum += height * h
      rx.push(lo, lo, lo + h, lo + h)
      ry.push(0, height, height, 0)
    }
    const xs = toFlat(linspace(a, b, 300))
    return { h, sum, rx, ry, xs, fx: xs.map(fn.f), Fx: xs.map((t) => fn.F(t) - fn.F(a)), exact: fn.F(b) - fn.F(a) }
  }, [fn, a, b, values.n, values.rule])

  // The tangent to F at x has slope f(x): the first part of the theorem.
  const slope = fn.f(x)
  const span = (b - a) / 4
  const Fx = fn.F(x) - fn.F(a)

  const yLeft = useHeldRange(niceRange(padRange(extentOf([0, ...r.ry, ...r.fx]) ?? [0, 1], 0.04)))
  const yRight = useHeldRange(niceRange(padRange(extentOf(r.Fx) ?? [0, 1], 0.04)))
  const buildLeft = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `${values.rule} sum`, x: r.rx, y: r.ry, colour: tokens.tab1, area: true },
            { name: `f(x) = ${fn.label}`, x: r.xs, y: r.fx, colour: tokens.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [a, b] }, y: { label: 'f(x)', limits: yLeft } },
      ),
    [r, values.rule, fn.label, a, b, yLeft, tokens],
  )
  const buildRight = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'F(x) = area from a to x', x: r.xs, y: r.Fx, colour: tokens.tab0 },
            {
              name: 'tangent, slope f(x)',
              x: [x - span, x + span],
              y: [Fx - slope * span, Fx + slope * span],
              colour: tokens.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [a, b] }, y: { label: 'F(x)', limits: yRight } },
      ),
    [r, x, span, Fx, slope, a, b, yRight, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Area as a limit, and its rate of change"
      caption="Left: rectangles whose heights are taken at the left end, the midpoint or the right end of each piece. Their total area approaches the integral as n grows; the midpoint rule gets there fastest. Right: the accumulated area F(x). Drag the line labelled x; the dashed tangent has slope exactly f(x), the height of the curve on the left."
      controls={
        <>
          <Choice
            label="function"
            value={values.name}
            onChange={(v) => set({ name: v })}
            options={[
              { value: 'square', label: 'x²' },
              { value: 'sine', label: 'sin x' },
              { value: 'bump', label: '1 + x e⁻ˣ' },
            ]}
            width="auto"
          />
          <Choice
            label="rule"
            value={values.rule}
            onChange={(v) => set({ rule: v })}
            options={[
              { value: 'left', label: 'left' },
              { value: 'midpoint', label: 'midpoint' },
              { value: 'right', label: 'right' },
            ]}
            width="auto"
          />
          <NumberField
            label="pieces n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={60}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Riemann sum', value: formatNumber(r.sum) },
        { label: 'integral F(b) − F(a)', value: formatNumber(r.exact) },
        { label: 'error', value: formatNumber(r.sum - r.exact) },
        { label: 'f(x)', value: formatNumber(slope) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.3} build={buildLeft} />
        <ResponsiveChart
          aspect={1.3}
          build={buildRight}
          overlay={
            <DraggableLine
              axis="x"
              value={x}
              onChange={(v) => setX0(Math.min(Math.max(v, a), b))}
              min={a}
              max={b}
              label="x"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
