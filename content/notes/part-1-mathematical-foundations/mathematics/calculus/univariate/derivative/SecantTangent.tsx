import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  onGraph,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Fn = {
  label: string
  f: (x: number) => number
  /** The derivative, or undefined where it does not exist. */
  df: (x: number) => number | undefined
  /** Why the derivative fails to exist where `df` is undefined. */
  why?: string
  /** True where the tangent exists but is vertical (infinite slope). */
  vertical?: (x: number) => boolean
  range: [number, number]
}

const KINK = 1e-9

const FUNCTIONS = {
  square: { label: 'x²', f: (x) => x * x, df: (x) => 2 * x, range: [-1, 9] },
  cube: { label: 'x³', f: (x) => x * x * x, df: (x) => 3 * x * x, range: [-9, 9] },
  sin: { label: 'sin x', f: Math.sin, df: Math.cos, range: [-1.6, 1.6] },
  exp: { label: 'eˣ', f: Math.exp, df: Math.exp, range: [-1, 10] },
  abs: {
    label: '|x|',
    f: Math.abs,
    df: (x) => (Math.abs(x) < KINK ? undefined : Math.sign(x)),
    why: 'no limit: −1 from the left, +1 from the right',
    range: [-0.5, 3],
  },
  cbrt: {
    label: '∛x',
    f: Math.cbrt,
    df: (x) => (Math.abs(x) < KINK ? undefined : 1 / (3 * Math.cbrt(x) ** 2)),
    why: 'the quotient grows without bound: a vertical tangent',
    vertical: (x) => Math.abs(x) < KINK,
    range: [-1.8, 1.8],
  },
} satisfies Record<string, Fn>

type Name = keyof typeof FUNCTIONS

const DOMAIN: [number, number] = [-3, 3]
const H_MAX = 1
const XS = Array.from({ length: 301 }, (_, i) => DOMAIN[0] + ((DOMAIN[1] - DOMAIN[0]) * i) / 300)
/** Steps for the quotient panel; h = 0 is left out (the quotient is 0/0 there), which breaks the curve. */
const HS = Array.from({ length: 401 }, (_, i) => -H_MAX + (2 * H_MAX * i) / 400)

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/** A value kept on its slider's grid of `step`. */
const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(2))

/**
 * The secant through P = (a, f(a)) and Q = (a + h, f(a + h)) turning into the tangent as h shrinks. The right panel
 * plots the secant's slope against h: the derivative is the height that curve approaches at h = 0.
 */
export function SecantTangent() {
  // a and h are set on the chart only: drag P and Q on the left, or the h line on the right.
  const { values, set } = useParams({ name: 'square' as Name, a: 1, h: 1 })
  const tokens = useTokens()
  const fn: Fn = FUNCTIONS[values.name]
  const { a, h } = values
  const setA = (v: number) => set({ a: snap(clamp(v, -2, 2), 0.05) })
  const setH = (v: number) => set({ h: snap(clamp(v, -H_MAX, H_MAX), 0.01) })

  const fa = fn.f(a)
  const fq = fn.f(a + h)
  const zeroStep = Math.abs(h) < 1e-9
  const slope = zeroStep ? undefined : (fq - fa) / h
  const derivative = fn.df(a)
  const vertical = fn.vertical?.(a) ?? false

  const curve = useMemo(() => XS.map(fn.f), [fn])

  // The quotient as a function of h at this a, with a gap at h = 0 where it is undefined.
  const quotient = useMemo(() => HS.map((s) => (Math.abs(s) < 1e-9 ? NaN : (fn.f(a + s) - fn.f(a)) / s)), [fn, a])
  const qRange = useMemo((): [number, number] => {
    const finite = quotient.filter((q, i) => Number.isFinite(q) && Math.abs(HS[i]) >= 0.1)
    let lo = Math.min(...finite)
    let hi = Math.max(...finite)
    const d = fn.df(a)
    if (d !== undefined) {
      lo = Math.min(lo, d)
      hi = Math.max(hi, d)
    }
    const pad = Math.max(0.5, 0.15 * (hi - lo))
    return [lo - pad, hi + pad]
  }, [quotient, fn, a])

  const buildSecant = useCallback(
    (fig: Figure) => {
      const line = (m: number) => DOMAIN.map((x) => fa + m * (x - a))
      return cartesian(
        [
          lines([
            { name: `f(x) = ${fn.label}`, x: XS, y: curve, colour: tokens.fg },
            ...(slope !== undefined ? [{ name: 'secant', x: DOMAIN, y: line(slope), colour: tokens.tab0 }] : []),
            ...(derivative !== undefined
              ? [{ name: 'tangent', x: DOMAIN, y: line(derivative), colour: tokens.tab1, dash: 'dashed' as const }]
              : []),
            ...(vertical
              ? [{ name: 'tangent', x: [a, a], y: fn.range, colour: tokens.tab1, dash: 'dashed' as const, width: 2 }]
              : []),
            // The run h and the rise, one curve broken between the two legs.
            ...(!zeroStep
              ? [
                  {
                    name: 'run and rise',
                    x: [a, a + h, NaN, a + h, a + h],
                    y: [fa, fa, NaN, fa, fq],
                    colour: tokens.fg,
                    dash: 'dashed' as const,
                    width: 1,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'secant and tangent',
          x: { label: 'x', limits: DOMAIN },
          y: { label: 'y = f(x)', limits: fn.range },
        },
      )
    },
    [fn, curve, a, h, fa, fq, slope, derivative, vertical, zeroStep, tokens],
  )
  const buildQuotient = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'secant slope (f(a + h) − f(a)) / h', x: HS, y: quotient, colour: tokens.tab0 },
            ...(derivative !== undefined
              ? [{ x: [-H_MAX, H_MAX], y: [derivative, derivative], colour: tokens.tab1, dash: 'dashed' as const }]
              : []),
          ]),
          ...(derivative !== undefined
            ? [
                points([
                  {
                    x: [H_MAX],
                    y: [derivative],
                    symbol: 'none',
                    labels: ["f'(a)"],
                    labelPosition: 'left',
                    labelOffset: [0, -10],
                    labelColour: tokens.tab1,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'secant slope against h',
          x: { label: 'step h', limits: [-H_MAX, H_MAX] },
          y: { label: 'secant slope', limits: qRange },
        },
      ),
    [quotient, derivative, qRange, tokens],
  )

  const verdict = vertical
    ? 'does not exist (vertical tangent)'
    : derivative === undefined
      ? 'does not exist'
      : formatNumber(derivative)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From secant to tangent"
      caption="Left: the secant (solid) is the straight line through $P = (a, f(a))$ and $Q = (a + h, f(a + h))$. Its slope is rise over run, $(f(a + h) - f(a))/h$; the dashed legs show the run $h$ and the rise. Drag $P$ along the curve to move $a$, and drag $Q$ towards $P$ to shrink $h$. As $Q$ closes in on $P$ from either side, the secant turns into the tangent (dashed), whose slope is $f'(a)$. Right: the secant slope for every $h$ at this $a$; drag the line $h$ to set the step. It is undefined at $h = 0$ (a gap), and $f'(a)$ is the height the curve approaches there. For $|x|$ at $a = 0$ the two sides approach $-1$ and $+1$, so there is no limit; for $\sqrt[3]{x}$ at $a = 0$ both sides shoot up and the tangent is vertical."
      controls={
        <Select
          label="function f(x)"
          value={values.name}
          onChange={(v) => set({ name: v })}
          options={(Object.keys(FUNCTIONS) as Name[]).map((value) => ({ value, label: FUNCTIONS[value].label }))}
        />
      }
      readouts={[
        { label: 'secant slope', value: slope === undefined ? '0/0 (undefined at h = 0)' : formatNumber(slope) },
        { label: "f'(a)", value: verdict },
        {
          label: 'gap',
          value: slope === undefined || derivative === undefined ? '—' : formatNumber(Math.abs(slope - derivative)),
        },
        ...(derivative === undefined && fn.why ? [{ label: 'why', value: fn.why }] : []),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.1}
          narrowAspect={1.3}
          build={buildSecant}
          overlay={
            <>
              <DraggablePoints
                points={[[a + h, fq]]}
                labels={['Q']}
                colour={tokens.tab2}
                constrain={onGraph(fn.f)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p !== undefined) setH(p[0] - a)
                }}
              />
              <DraggablePoints
                points={[[a, fa]]}
                labels={['P']}
                colour={tokens.tab2}
                constrain={onGraph(fn.f, [-2, 2])}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p !== undefined) setA(p[0])
                }}
              />
            </>
          }
        />
        <ResponsiveChart
          aspect={1.1}
          narrowAspect={1.3}
          build={buildQuotient}
          overlay={
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={h}
              onChange={(v) => set({ h: v })}
              min={-H_MAX}
              max={H_MAX}
              step={0.01}
              label="h"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
