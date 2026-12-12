import { useCallback, useMemo } from 'react'
import { grad } from 'omai-engine/autodiff'
import { softplus } from 'omai-engine/numerics/special'
import {
  add,
  div,
  exp,
  item,
  linspace,
  mul,
  sin,
  square,
  sub,
  sum,
  tensor,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Name = 'quadratic' | 'bump' | 'softplus' | 'wave'
type Shape = 'plain' | 'shifted'

const FUNCTIONS: readonly { value: Name; label: string }[] = [
  { value: 'quadratic', label: 'Quadratic a x² + b x + c' },
  { value: 'bump', label: 'Gaussian bump' },
  { value: 'softplus', label: 'Softplus' },
  { value: 'wave', label: 'Damped wave' },
]

/** Every function's parameters in one record: each function reads its own, so each keeps its values. */
const INITIAL = {
  fn: 'quadratic' as Name,
  amplitude: 1,
  x0: 0.8,
  a: 0.5,
  b: 0,
  c: -1,
  mu: 0,
  sigma: 0.6,
  beta: 1,
  shape: 'plain' as Shape,
  shift: 1,
  omega: 3,
  decay: 0.3,
  squared: false as boolean,
}
type Params = typeof INITIAL
type NumberKey = 'a' | 'b' | 'c' | 'mu' | 'sigma' | 'beta' | 'shift' | 'omega' | 'decay'

/** The number fields of each function, in order: key, label and range. */
const FIELDS: Record<Name, readonly { key: NumberKey; label: string; min: number; max: number }[]> = {
  quadratic: [
    { key: 'a', label: 'a', min: -2, max: 2 },
    { key: 'b', label: 'b', min: -2, max: 2 },
    { key: 'c', label: 'c', min: -2, max: 2 },
  ],
  bump: [
    { key: 'mu', label: 'mean μ', min: -2, max: 2 },
    { key: 'sigma', label: 'width σ', min: 0.1, max: 2 },
  ],
  softplus: [{ key: 'beta', label: 'sharpness β', min: 0.2, max: 5 }],
  wave: [
    { key: 'omega', label: 'frequency ω', min: 0.5, max: 6 },
    { key: 'decay', label: 'decay', min: 0, max: 1 },
  ],
}

/**
 * The function family, each written once with omai-engine tensor operations, so the derivative comes from `grad`.
 * `amplitude` is shared: every function has it, with one value.
 */
function family(p: Params): (x: Value) => Value {
  switch (p.fn) {
    case 'quadratic':
      return (x) => mul(p.amplitude, add(add(mul(p.a, square(x)), mul(p.b, x)), p.c))
    case 'bump':
      return (x) => mul(p.amplitude, exp(div(square(sub(x, p.mu)), -2 * p.sigma ** 2)))
    case 'softplus':
      return (x) => {
        const at = p.shape === 'shifted' ? sub(x, p.shift) : x
        return mul(p.amplitude / p.beta, softplus(mul(p.beta, at)))
      }
    case 'wave':
      return (x) => {
        const wave = mul(sin(mul(p.omega, x)), exp(mul(-p.decay, square(x))))
        return mul(p.amplitude, p.squared ? square(wave) : wave)
      }
  }
}

const RANGE: [number, number] = [-3, 3]
const XS = linspace(RANGE[0], RANGE[1], 301)

/** f and f′ = grad(f) for the chosen function, with a draggable x₀ and the tangent line there. */
export function FunctionFamilyFigure() {
  const t = useTokens()
  const { values: p, set } = useParams(INITIAL)
  const { series, y0, slope } = useMemo(() => {
    const f = family(p)
    // For an elementwise f, the gradient of Σ f(x) is f′ at every element.
    const df = grad((u: Value) => sum(f(u)))
    const y0 = item(f(tensor(p.x0)))
    const slope = item(grad(f)(tensor(p.x0)))
    const series = {
      x: toFlat(XS),
      f: toFlat(f(XS)),
      df: toFlat(df(XS)),
      tangent: { x: [p.x0 - 1, p.x0 + 1], y: [y0 - slope, y0 + slope] },
    }
    return { series, y0, slope }
  }, [p])
  const own = useMemo(() => {
    const keys: readonly (keyof Params)[] = [
      ...FIELDS[p.fn].map((f) => f.key),
      ...(p.fn === 'softplus' ? (['shape', 'shift'] as const) : []),
      ...(p.fn === 'wave' ? (['squared'] as const) : []),
    ]
    return Object.fromEntries([['function', p.fn], ...keys.map((k) => [k, p[k]]), ['amplitude', p.amplitude]])
  }, [p])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f(x)', x: series.x, y: series.f, colour: t.tab0 },
            { name: 'f′(x) = grad(f)', x: series.x, y: series.df, colour: t.tab1 },
            { name: 'tangent at x₀', x: series.tangent.x, y: series.tangent.y, colour: t.tab2, dash: 'dashed' },
          ]),
          points([{ name: 'x₀', x: [p.x0], y: [y0], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'x', limits: RANGE }, y: { label: 'value' } },
      ),
    [series, p.x0, y0, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Function family"
      purpose="Pick a function; the controls change to its parameters, and each function keeps its own values when you switch away and back."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="function" value={p.fn} options={FUNCTIONS} onChange={(fn) => set({ fn })} />
            <NumberField
              label="amplitude (shared)"
              value={p.amplitude}
              onChange={(amplitude) => set({ amplitude })}
              min={0.2}
              max={2}
            />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            {FIELDS[p.fn].map((field) => (
              <NumberField
                key={field.key}
                label={field.label}
                value={p[field.key]}
                onChange={(v) => set({ [field.key]: v })}
                min={field.min}
                max={field.max}
              />
            ))}
            {p.fn === 'softplus' && (
              <Choice
                label="shape"
                value={p.shape}
                options={['plain', 'shifted'] as const}
                onChange={(shape) => set({ shape })}
              />
            )}
            {/* Shown only when the shape is 'shifted'. */}
            {p.fn === 'softplus' && p.shape === 'shifted' && (
              <NumberField label="shift" value={p.shift} onChange={(shift) => set({ shift })} min={-2} max={2} />
            )}
            {p.fn === 'wave' && <Toggle label="square it" value={p.squared} onChange={(squared) => set({ squared })} />}
          </div>
        </div>
      }
      readouts={[
        { label: 'f(x₀)', value: formatNumber(y0) },
        { label: 'f′(x₀)', value: formatNumber(slope) },
        { label: 'state', value: JSON.stringify(own) },
      ]}
      caption="f′ comes from grad in omai-engine's autodiff, not a hand-written derivative. Drag the x₀ line to move the tangent. Choose Softplus and set its shape to 'shifted' to reveal the shift field. The state readout is the plain JSON a URL could hold."
    >
      <ResponsiveChart
        aspect={720 / 360}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={p.x0}
            onChange={(x0) => set({ x0 })}
            min={RANGE[0]}
            max={RANGE[1]}
            step={0.01}
            label="x₀"
          />
        }
      />
    </FigureFrame>
  )
}
