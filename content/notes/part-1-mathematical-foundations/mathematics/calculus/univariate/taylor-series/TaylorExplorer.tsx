import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lfactorial } from 'omai-engine/numerics/special'
import { linspace, toFlat } from 'omai-engine/tensor'

type Fn = {
  label: string
  f: (x: number) => number
  /** k-th derivative at a. */
  derivative: (k: number, a: number) => number
  domain: [number, number]
  a: [number, number]
}

type FnId = 'sin' | 'exp' | 'log' | 'geometric'

const MAX_ORDER = 15
/** k! for k = 0, …, MAX_ORDER + 1, from one vector call of log k!. */
const FACTORIAL = toFlat(lfactorial(Array.from({ length: MAX_ORDER + 2 }, (_, k) => k))).map(Math.exp)

const FUNCTIONS: Record<FnId, Fn> = {
  sin: {
    label: 'sin x',
    f: Math.sin,
    derivative: (k, a) => Math.sin(a + (k * Math.PI) / 2),
    domain: [-8, 8],
    a: [-4, 4],
  },
  exp: { label: 'eˣ', f: Math.exp, derivative: (_, a) => Math.exp(a), domain: [-4, 4], a: [-2, 2] },
  log: {
    label: 'log(1 + x)',
    f: (x) => (x > -1 ? Math.log1p(x) : NaN),
    // d^k/dx^k log(1 + x) = (−1)^{k−1} (k − 1)! / (1 + x)^k for k ≥ 1.
    derivative: (k, a) => (k === 0 ? Math.log1p(a) : ((-1) ** (k - 1) * FACTORIAL[k - 1]) / (1 + a) ** k),
    domain: [-0.99, 3],
    a: [-0.5, 1.5],
  },
  geometric: {
    label: '1 / (1 − x)',
    f: (x) => 1 / (1 - x),
    // d^k/dx^k (1 − x)^{−1} = k! / (1 − x)^{k+1}.
    derivative: (k, a) => FACTORIAL[k] / (1 - a) ** (k + 1),
    domain: [-2.5, 0.95],
    a: [-1.5, 0.5],
  },
}

const FN_IDS = Object.keys(FUNCTIONS) as FnId[]

/** A function and its Taylor polynomial of order n about a. */
export function TaylorExplorer() {
  const tokens = useTokens()
  const { values, set } = useParams({ name: 'sin' as FnId, order: 3 })
  // Each function keeps its own expansion point, on its own range.
  const [centres, setCentres] = useState<Record<FnId, number>>({ sin: 0, exp: 0, log: 0, geometric: 0 })
  const fn = FUNCTIONS[values.name]
  const centre = centres[values.name]
  const setCentre = (v: number) => setCentres((c) => ({ ...c, [values.name]: v }))

  const r = useMemo(() => {
    const coef = Array.from({ length: values.order + 1 }, (_, k) => fn.derivative(k, centre) / FACTORIAL[k])
    const taylor = (x: number) => coef.reduce((s, c, k) => s + c * (x - centre) ** k, 0)
    const xs = toFlat(linspace(fn.domain[0], fn.domain[1], 400))
    const fy = xs.map(fn.f)
    const finite = fy.filter(Number.isFinite)
    const lo = Math.min(...finite)
    const hi = Math.max(...finite)
    const pad = 0.3 * (hi - lo || 1)
    const at = centre + 0.5
    return {
      xs,
      fy,
      ty: xs.map(taylor),
      yRange: [lo - pad, hi + pad] as [number, number],
      errorAt: at,
      error: Math.abs(fn.f(at) - taylor(at)),
    }
  }, [fn, values.order, centre])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: fn.label, x: r.xs, y: r.fy, colour: tokens.tab0 },
            { name: `order ${values.order} Taylor polynomial`, x: r.xs, y: r.ty, colour: tokens.tab1, dash: 'dashed' },
          ]),
          points([{ name: 'expansion point', x: [centre], y: [fn.f(centre)], colour: tokens.fg }]),
        ],
        { figure: fig, x: { label: 'x', limits: fn.domain }, y: { label: 'y', limits: r.yRange } },
      ),
    [fn, r, values.order, centre, tokens],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Polynomials that hug a function"
      caption="The dashed curve matches the function's value and first $n$ derivatives at the expansion point. Raise the order and the match extends further. For $\log(1 + x)$ and $1/(1 - x)$ it never extends past the nearest singularity, however high the order. Drag the vertical line labelled $a$, or use the slider, to move the expansion point."
      controls={
        <>
          <Select
            label="function"
            value={values.name}
            onChange={(v) => set({ name: v })}
            options={FN_IDS.map((k) => ({ value: k, label: FUNCTIONS[k].label }))}
          />
          <NumberField
            label="expansion point a"
            value={centre}
            onChange={setCentre}
            min={fn.a[0]}
            max={fn.a[1]}
            step={0.05}
          />
          <NumberField
            label="order n"
            value={values.order}
            onChange={(v) => set({ order: v })}
            min={0}
            max={MAX_ORDER}
            step={1}
            integer
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[{ label: `error at a + 0.5 = ${formatNumber(r.errorAt)}`, value: formatNumber(r.error) }]}
    >
      <ResponsiveChart
        aspect={2.25}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab2}
            axis="x"
            value={centre}
            onChange={setCentre}
            min={fn.a[0]}
            max={fn.a[1]}
            step={0.05}
            label="a"
          />
        }
      />
    </FigureFrame>
  )
}
