import { grad, gradCheck, hessian, hvp, jvp } from 'omai-engine/autodiff'
import { expit, lgamma, softplus } from 'omai-engine/numerics/special'
import {
  diag,
  dot,
  item,
  linspace,
  matmul,
  mul,
  sin,
  square,
  sum,
  tanh,
  tensor,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  Equation,
  FigureFrame,
  inBox,
  NumberField,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'

// ── A function and its derivatives ───────────────────────────────────────────────────────────────────────────────────

// Each function's x window is chosen so that, with equal units, the top panel is neither a sliver nor taller than the
// page: the whole curve's shape matters more than a wide range.
const FUNCTIONS = {
  'x sin x': { f: (x: Value) => mul(x, sin(x)), range: [-6, 6] },
  softplus: { f: (x: Value) => softplus(x), range: [-6, 6] },
  sigmoid: { f: (x: Value) => expit(x), range: [-4, 4] },
  'tanh(x)²': { f: (x: Value) => square(tanh(x)), range: [-2.5, 2.5] },
  'log Γ(x)': { f: (x: Value) => lgamma(x), range: [0.3, 5] },
} satisfies Record<string, { f: (x: Value) => Value; range: [number, number] }>
type FunctionName = keyof typeof FUNCTIONS

/** Below this |κ| the curve is treated as straight (an inflection) and no circle is drawn. */
const FLAT = 1e-3
/** Points on the drawn osculating circle. */
const CIRCLE_POINTS = 128

const FUNCTION_OPTIONS = (Object.keys(FUNCTIONS) as FunctionName[]).map((k) => ({ value: k, label: k }))

/** Readouts in titled groups, drawn under the chart. */
function ReadoutGroups(props: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="mt-3 flex flex-col gap-3">
      {props.groups.map((g) => (
        <div key={g.title}>
          <div className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

export function DerivativeSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ name: 'x sin x' as FunctionName, x0: 2, equalUnits: true as boolean })
  const { name, equalUnits } = values
  const { f, range } = FUNCTIONS[name]
  const { xs, ys, d1, d2, yRange } = useMemo(() => {
    const x = linspace(range[0], range[1], 241)
    // For an elementwise f, the gradient of Σ f(x) is f′ at every element; nesting grad gives f″.
    const first = grad((v: Value) => sum(f(v)))
    const second = grad((v: Value) => sum(first(v)))
    const ys = toFlat(f(x))
    const [lo, hi] = [Math.min(...ys), Math.max(...ys)]
    const pad = 0.1 * (hi - lo || 1)
    return {
      xs: toFlat(x),
      ys,
      d1: toFlat(first(x)),
      d2: toFlat(second(x)),
      // Fixed to the function's view, so neither the circle nor the tangent rescales the axes.
      yRange: [lo - pad, hi + pad] as [number, number],
    }
  }, [f, range])
  const at = Math.min(Math.max(values.x0, range[0]), range[1])
  const y0 = item(f(tensor(at)))
  const p = item(grad(f)(tensor(at)))
  const q = item(grad(grad(f))(tensor(at)))
  const check = useMemo(() => gradCheck(f, tensor(at)), [f, at])
  // Curvature of the graph y = f(x): κ = f″ / (1 + f′²)^{3/2}; the osculating circle has radius 1/|κ| and its centre
  // lies on the normal, on the concave side.
  const lift = 1 + p * p
  const kappa = q / lift ** 1.5
  const flat = Math.abs(kappa) < FLAT
  const radius = 1 / Math.abs(kappa)
  const cx = at - (p * lift) / q
  const cy = y0 + lift / q

  // The tangent, circle, radius and centre follow x₀.
  const span = range[1] - range[0]
  const buildTop = useCallback(
    (fig: Figure) => {
      const t = Array.from({ length: CIRCLE_POINTS + 1 }, (_, i) => (2 * Math.PI * i) / CIRCLE_POINTS)
      return cartesian(
        [
          lines([
            { name, x: xs, y: ys, colour: tk.tab0 },
            {
              name: 'tangent at x₀',
              x: [at - span, at + span],
              y: [y0 - p * span, y0 + p * span],
              colour: tk.fg,
              width: 1,
            },
            ...(flat
              ? []
              : [
                  {
                    name: 'osculating circle',
                    x: t.map((a) => cx + radius * Math.cos(a)),
                    y: t.map((a) => cy + radius * Math.sin(a)),
                    colour: tk.tab3,
                    width: 1,
                  },
                  { x: [at, cx], y: [y0, cy], colour: tk.tab3, width: 1, dash: 'dashed' as const },
                ]),
          ]),
          ...(flat ? [] : [points([{ x: [cx], y: [cy], colour: tk.tab3 }])]),
          points([{ x: [at], y: [y0], colour: tk.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: range },
          y: { label: 'f(x)', limits: yRange },
          aspect: equalUnits ? 'equal' : 'auto',
        },
      )
    },
    [name, xs, ys, at, span, y0, p, flat, cx, cy, radius, range, yRange, equalUnits, tk],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f′ = grad(f)', x: xs, y: d1, colour: tk.tab1 },
            { name: 'f″ = grad(grad(f))', x: xs, y: d2, colour: tk.tab2, dash: 'dashed' },
          ]),
          points([{ x: [at], y: [p], colour: tk.tab1 }]),
        ],
        { figure: fig, x: { label: 'x', limits: range }, y: { label: 'derivatives' } },
      ),
    [xs, d1, d2, at, p, range, tk],
  )
  const handle = (
    <DraggableLine
      axis="x"
      value={at}
      onChange={(v) => set({ x0: v })}
      min={range[0]}
      max={range[1]}
      step={0.01}
      label="x₀"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="f with its tangent and osculating circle, and f′, f″ from grad"
      purpose="grad(f) is f′ and grad(grad(f)) is f″, from each primitive's own derivative rule; at x₀ they fix the tangent's slope and the osculating circle's curvature."
      controls={
        <ControlPanel columns={3}>
          <Select label="f" value={name} options={FUNCTION_OPTIONS} onChange={(v) => set({ name: v })} />
          <NumberField label="x₀" value={values.x0} onChange={(v) => set({ x0: v })} min={-6} max={6} step={0.01} />
          <Toggle label="equal units" value={equalUnits} onChange={(v) => set({ equalUnits: v })} />
        </ControlPanel>
      }
      caption="Drag the vertical line on either panel to move x₀. The osculating circle has radius 1/|κ| and matches the curve's value, slope and second derivative at x₀; it is hidden near an inflection, where κ ≈ 0. With equal units (the default) the circle is round. Switch equal units off and the axes fit the panel: the circle is then drawn as an ellipse, which still has second-order contact with the curve stretched the same way."
    >
      <div className="mb-3">
        <Equation>
          {flat
            ? tex`\kappa = \frac{f''(x_0)}{(1 + f'(x_0)^2)^{3/2}} = \frac{${live(q, { digits: 3 })}}{(1 + ${live(p, { digits: 3 })}^2)^{3/2}} \approx 0 \quad \text{(inflection)}`
            : tex`\kappa = \frac{f''(x_0)}{(1 + f'(x_0)^2)^{3/2}} = \frac{${live(q, { digits: 3 })}}{(1 + ${live(p, { digits: 3 })}^2)^{3/2}} = ${live(kappa, { digits: 3, strong: true })}, \quad R = 1/|\kappa| = ${live(radius, { digits: 3 })}`}
        </Equation>
      </div>
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart aspect={2.25} narrowAspect={1.4} build={buildTop} overlay={handle} />
        <ResponsiveChart aspect={4.5} narrowAspect={2.6} build={buildBottom} overlay={handle} />
      </div>
      <ReadoutGroups
        groups={[
          {
            title: 'at x₀',
            items: [
              { label: 'x₀', value: formatValue(at) },
              { label: 'f(x₀)', value: formatValue(y0) },
              { label: 'f′(x₀)', value: formatValue(p) },
              { label: 'f″(x₀)', value: formatValue(q) },
            ],
          },
          { title: 'check', items: [{ label: 'gradCheck relative error', value: formatValue(check.maxRelError) }] },
        ]}
      />
    </FigureFrame>
  )
}

// ── Hessian-vector product on a quadratic ────────────────────────────────────────────────────────────────────────────

const RING = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
const V_BOX = inBox([-8, 8], [-8, 8])

export function HvpSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ angle: 0.5, condition: 4, x1: 0.3, x2: -0.2, vx: 2, vy: 0.8 })
  const { angle, condition, x1, x2 } = values
  const v = useMemo((): [number, number] => [values.vx, values.vy], [values.vx, values.vy])
  // Q = R diag(κ, 1) Rᵀ, and q(x) = ½ xᵀQx, whose Hessian is Q at every x.
  const Q = useMemo(() => {
    const [c, s] = [Math.cos(angle), Math.sin(angle)]
    const R = tensor([
      [c, -s],
      [s, c],
    ])
    return matmul(matmul(R, diag(tensor([condition, 1]))), transpose(R))
  }, [angle, condition])
  const q = useMemo(() => (z: Value) => mul(0.5, dot(z, matmul(Q, z))), [Q])
  const x = useMemo(() => tensor([x1, x2]), [x1, x2])
  const hv = useMemo(() => toFlat(hvp(q, x, tensor(v))), [q, x, v])
  const qv = useMemo(() => toFlat(matmul(Q, tensor(v))), [Q, v])
  const H = useMemo(() => hessian(q)(x), [q, x])
  const directional = useMemo(() => toFlat(jvp(grad(q), x, tensor(v)).tangent), [q, x, v])
  // The unit circle's image under Q, for scale.
  const image = useMemo(() => {
    const pts = RING.map((t) => toFlat(matmul(Q, tensor([Math.cos(t), Math.sin(t)]))))
    return { x: pts.map((p) => p[0] ?? 0), y: pts.map((p) => p[1] ?? 0) }
  }, [Q])
  const hx = hv[0] ?? 0
  const hy = hv[1] ?? 0
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'Q·(unit circle)', x: image.x, y: image.y, colour: tk.tab0, width: 1 }]),
          vectorField([{ from: [0, 0], to: v, magnitude: 1 }], { colour: tk.tab1, width: 2, head: 10 }),
          vectorField([{ from: [0, 0], to: [hx, hy], magnitude: 1 }], { colour: tk.tab2, width: 2, head: 10 }),
          points([
            {
              x: [v[0], hx],
              y: [v[1], hy],
              symbol: 'none',
              labels: ['v', 'H·v'],
              labelOffset: [6, -10],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'first coordinate', limits: [-8, 8] },
          y: { label: 'second coordinate', limits: [-8, 8] },
          aspect: 'equal',
        },
      ),
    [image, v, hx, hy, tk],
  )
  const hRows = H.shape[0] === 2 ? [toFlat(H).slice(0, 2), toFlat(H).slice(2, 4)] : []
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="v and H·v for q(x) = ½ xᵀQx"
        purpose="hvp(q, x, v) computes H·v without forming H; for a quadratic H = Q at every x, so H·v is Q·v wherever x is."
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · the quadratic" columns={2}>
              <NumberField
                label="rotation"
                value={angle}
                onChange={(a) => set({ angle: a })}
                min={0}
                max={Math.PI}
                step={0.01}
              />
              <NumberField
                label="condition κ"
                value={condition}
                onChange={(c) => set({ condition: c })}
                min={1}
                max={10}
                step={0.01}
              />
            </ControlPanel>
            <ControlPanel title="2 · the point x (changes nothing)" columns={2}>
              <NumberField label="x₁" value={x1} onChange={(a) => set({ x1: a })} min={-2} max={2} step={0.01} />
              <NumberField label="x₂" value={x2} onChange={(a) => set({ x2: a })} min={-2} max={2} step={0.01} />
            </ControlPanel>
          </div>
        }
        readouts={[{ label: 'jvp of grad q along v', value: directional.map((d) => formatValue(d)).join(', ') }]}
        caption="Drag the tip of v. H·v stretches v most along Q's leading eigenvector (the long axis of Q·(unit circle)); raise κ to stretch it further. Moving x changes nothing, because a quadratic's Hessian is constant."
      >
        <div className="mb-3">
          <Equation>
            {tex`\operatorname{hvp}(q, x, v) = (${live(hx, { digits: 4, strong: true })}, ${live(hy, { digits: 4, strong: true })}) \quad Q v = (${live(qv[0] ?? 0, { digits: 4 })}, ${live(qv[1] ?? 0, { digits: 4 })})`}
          </Equation>
        </div>
        <div className="mx-auto w-full max-w-lg">
          <ResponsiveChart
            square
            build={build}
            overlay={
              <DraggablePoints
                points={[v]}
                labels={['v']}
                colour={tk.tab1}
                constrain={V_BOX}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p !== undefined) set({ vx: p[0], vy: p[1] })
                }}
              />
            }
          />
        </div>
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="hessian(q)(x), equal to Q"
        purpose="hessian(q) differentiates grad(q) once more; for the quadratic it returns Q itself, the same at every x."
        exportFormats={[]}
      >
        <table className="mx-auto font-mono text-sm tabular-nums">
          <tbody>
            {hRows.map((r, i) => (
              <tr key={i}>
                {r.map((c, j) => (
                  <td key={j} className="border border-border px-3 py-1 text-right">
                    {formatValue(c)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </FigureFrame>
    </>
  )
}
