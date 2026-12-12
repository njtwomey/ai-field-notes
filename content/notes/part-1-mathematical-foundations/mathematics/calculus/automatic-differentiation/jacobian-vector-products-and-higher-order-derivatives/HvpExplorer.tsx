import { useCallback, useMemo, useState } from 'react'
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
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useTokens,
} from 'omai-render/react'

const fmt = (v: number | null | undefined, digits = 3) =>
  v !== null && v !== undefined && Number.isFinite(v) ? String(Number(v.toPrecision(digits))) : '—'

// ── 1. Hessian-Vector Product Explorer ─────────────────────────────────────────────────────────────────────────────

const RING = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)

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

export function HvpExplorer() {
  const [angle, setAngle] = useState(0.5)
  const [condition, setCondition] = useState(4.0)
  const [x1, setX1] = useState(0.3)
  const [x2, setX2] = useState(-0.2)
  const [v, setV] = useState<[number, number]>([2.0, 0.8])
  const tokens = useTokens()

  // Q = R diag(κ, 1) Rᵀ, and q(x) = ½ xᵀ Q x, whose Hessian is Q at every x.
  const Q = useMemo(() => {
    const [c, s] = [Math.cos(angle), Math.sin(angle)]
    const R = tensor([
      [c, -s],
      [s, c],
    ])
    return matmul(matmul(R, diag(tensor([condition, 1]))), transpose(R))
  }, [angle, condition])

  const q = useMemo(() => (z: Value) => mul(0.5, dot(z, matmul(Q, z))), [Q])
  const xTen = useMemo(() => tensor([x1, x2]), [x1, x2])
  const vTen = useMemo(() => tensor(v), [v])

  // Forward-over-reverse Hessian-vector product
  const hv = useMemo(() => toFlat(hvp(q, xTen, vTen)), [q, xTen, vTen])
  // Direct matrix product Q v
  const qv = useMemo(() => toFlat(matmul(Q, vTen)), [Q, vTen])
  // Full Hessian matrix evaluation
  const H = useMemo(() => toFlat(hessian(q)(xTen)), [q, xTen])
  // Forward-mode directional derivative of gradient (JVP of grad)
  const directional = useMemo(() => toFlat(jvp(grad(q), xTen, vTen).tangent), [q, xTen, vTen])

  // Unit circle mapped through Q, showing stretching along eigenvectors
  const image = useMemo(() => {
    const pts = RING.map((t) => toFlat(matmul(Q, tensor([Math.cos(t), Math.sin(t)]))))
    return { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
  }, [Q])

  const diffNorm = Math.hypot(hv[0] - qv[0], hv[1] - qv[1])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'Q · (Unit Circle)', x: image.x, y: image.y, colour: tokens.tab0, width: 1 }]),
          vectorField([{ from: [0, 0], to: v, magnitude: 1 }], { colour: tokens.tab1, width: 2, head: 10 }),
          vectorField([{ from: [0, 0], to: [hv[0], hv[1]], magnitude: 1 }], {
            colour: tokens.tab2,
            width: 2,
            head: 10,
          }),
          points([
            {
              x: [v[0], hv[0]],
              y: [v[1], hv[1]],
              symbol: 'none',
              labels: ['v', 'H · v'],
              labelPosition: 'top',
              labelOffset: [0, -8],
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'First Coordinate', limits: [-8, 8] },
          y: { label: 'Second Coordinate', limits: [-8, 8] },
          aspect: 'equal',
        },
      ),
    [image, v, hv, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hessian-Vector Product: Action of H without Materializing Matrices"
      purpose="hvp(q, x, v) computes the action of the Hessian H · v via a forward-over-reverse pass in O(n) operations, without computing or storing the O(n²) Hessian matrix."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Quadratic Geometry (Q)" columns={2}>
            <NumberField
              label="Principal Rotation Angle θ"
              value={angle}
              onChange={setAngle}
              min={0}
              max={Math.PI}
              step={0.1}
              ladder={[0, 0.5, 1.0, 1.57]}
            />
            <NumberField
              label="Condition Number κ (Eigenvalue Ratio)"
              value={condition}
              onChange={setCondition}
              min={1}
              max={10}
              step={0.5}
              ladder={[1, 2, 4, 8]}
            />
          </ControlPanel>
          <ControlPanel title="2 · Base Point x and Direction Vector v" columns={2}>
            <NumberField label="Point x₁" value={x1} onChange={setX1} min={-2} max={2} step={0.1} ladder={[-1, 0, 1]} />
            <NumberField label="Point x₂" value={x2} onChange={setX2} min={-2} max={2} step={0.1} ladder={[-1, 0, 1]} />
            <NumberField
              label="Vector v₁"
              value={v[0]}
              onChange={(val) => setV([val, v[1]])}
              min={-6}
              max={6}
              step={0.2}
              ladder={[-2, 0, 2]}
            />
            <NumberField
              label="Vector v₂"
              value={v[1]}
              onChange={(val) => setV([v[0], val])}
              min={-6}
              max={6}
              step={0.2}
              ladder={[-1, 0.8, 2]}
            />
          </ControlPanel>
        </div>
      }
      caption="Drag the tip of vector v on the chart. hvp(q, x, v) stretches v predominantly along the dominant eigenvector of Q (the major axis of the ellipse Q · unit circle). Increasing the condition number κ magnifies this directional elongation. Notice that shifting x has zero effect on the result, as the Hessian of a quadratic function is constant everywhere."
    >
      <ResponsiveChart
        aspect={1.5}
        narrowAspect={1}
        build={build}
        overlay={
          <DraggablePoints
            points={[v]}
            labels={['v']}
            colour={tokens.tab1}
            onChange={(pts) => {
              const p = pts[0]
              if (p !== undefined) setV([p[0], p[1]])
            }}
          />
        }
      />
      <ReadoutGroups
        groups={[
          {
            title: 'Hessian-Vector Product Comparisons',
            items: [
              { label: 'Input Vector v', value: `(${fmt(v[0])}, ${fmt(v[1])})` },
              { label: 'hvp(q, x, v)', value: `(${fmt(hv[0])}, ${fmt(hv[1])})` },
              { label: 'Direct Q · v', value: `(${fmt(qv[0])}, ${fmt(qv[1])})` },
              { label: 'jvp(grad(q), x, v)', value: `(${fmt(directional[0])}, ${fmt(directional[1])})` },
              { label: 'Absolute Difference ‖hvp − Qv‖', value: fmt(diffNorm, 2) },
            ],
          },
          {
            title: 'Hessian Matrix Entries H = Q',
            items: [
              { label: 'H₁₁', value: fmt(H[0]) },
              { label: 'H₁₂ = H₂₁', value: fmt(H[1]) },
              { label: 'H₂₂', value: fmt(H[3]) },
            ],
          },
        ]}
      />
    </FigureFrame>
  )
}

// ── 2. Higher-Order Derivatives & Curvature Explorer ───────────────────────────────────────────────────────────────

const FUNCTIONS = {
  'x sin x': { f: (x: Value) => mul(x, sin(x)), range: [-6, 6] as [number, number] },
  softplus: { f: (x: Value) => softplus(x), range: [-6, 6] as [number, number] },
  sigmoid: { f: (x: Value) => expit(x), range: [-4, 4] as [number, number] },
  'tanh(x)²': { f: (x: Value) => square(tanh(x)), range: [-2.5, 2.5] as [number, number] },
  'log Γ(x)': { f: (x: Value) => lgamma(x), range: [0.3, 5] as [number, number] },
}
type FunctionName = keyof typeof FUNCTIONS

const FUNCTION_OPTIONS = [
  { value: 'x sin x', label: 'x · sin(x)' },
  { value: 'softplus', label: 'Softplus ln(1 + eˣ)' },
  { value: 'sigmoid', label: 'Sigmoid σ(x)' },
  { value: 'tanh(x)²', label: 'tanh(x)²' },
  { value: 'log Γ(x)', label: 'Log-Gamma ln Γ(x)' },
]

const FLAT_THRESHOLD = 1e-3
const CIRCLE_POINTS = 120

export function HigherOrderDerivativesExplorer() {
  const tokens = useTokens()
  const [funcName, setFuncName] = useState<FunctionName>('x sin x')
  const [x0, setX0] = useState(2.0)
  const [equalUnits, setEqualUnits] = useState(true)

  const { f, range } = FUNCTIONS[funcName]

  const { xs, ys, d1, d2, yRange } = useMemo(() => {
    const x = linspace(range[0], range[1], 241)
    const first = grad((v: Value) => sum(f(v)))
    const second = grad((v: Value) => sum(first(v)))
    const yVals = toFlat(f(x))
    const [lo, hi] = [Math.min(...yVals), Math.max(...yVals)]
    const pad = 0.1 * (hi - lo || 1)
    return {
      xs: toFlat(x),
      ys: yVals,
      d1: toFlat(first(x)),
      d2: toFlat(second(x)),
      yRange: [lo - pad, hi + pad] as [number, number],
    }
  }, [f, range])

  const at = Math.min(Math.max(x0, range[0]), range[1])
  const atTen = tensor(at)
  const y0 = item(f(atTen))
  const p = item(grad(f)(atTen))
  const q = item(grad(grad(f))(atTen))
  const check = useMemo(() => gradCheck(f, tensor(at)), [f, at])

  // Curvature: κ = f″ / (1 + (f′)²)^(3/2)
  const lift = 1 + p * p
  const kappa = q / lift ** 1.5
  const isFlat = Math.abs(kappa) < FLAT_THRESHOLD
  const radius = 1 / Math.max(Math.abs(kappa), 1e-6)
  const cx = at - (p * lift) / q
  const cy = y0 + lift / q

  const span = (range[1] - range[0]) * 0.3

  const buildTop = useCallback(
    (fig: Figure) => {
      const t = Array.from({ length: CIRCLE_POINTS + 1 }, (_, i) => (2 * Math.PI * i) / CIRCLE_POINTS)
      return cartesian(
        [
          lines([
            { name: funcName, x: xs, y: ys, colour: tokens.tab0, width: 2 },
            {
              name: 'Tangent',
              x: [at - span, at + span],
              y: [y0 - p * span, y0 + p * span],
              colour: tokens.fg,
              width: 1.5,
            },
            ...(isFlat
              ? []
              : [
                  {
                    name: 'Osculating Circle',
                    x: t.map((a) => cx + radius * Math.cos(a)),
                    y: t.map((a) => cy + radius * Math.sin(a)),
                    colour: tokens.tab3,
                    width: 1.5,
                  },
                  {
                    name: 'Radius Vector',
                    x: [at, cx],
                    y: [y0, cy],
                    colour: tokens.tab3,
                    dash: 'dashed' as const,
                    width: 1,
                  },
                ]),
          ]),
          ...(isFlat
            ? []
            : [points([{ name: 'Center of Curvature', x: [cx], y: [cy], colour: tokens.tab3, size: 8 }])]),
          points([{ name: 'Point (x₀, f(x₀))', x: [at], y: [y0], colour: tokens.fg, size: 11 }]),
        ],
        {
          figure: fig,
          title: 'f(x) with Tangent Line and Osculating Circle',
          x: { label: 'x', limits: range },
          y: { label: 'f(x)', limits: yRange },
          aspect: equalUnits ? 'equal' : 'auto',
        },
      )
    },
    [funcName, xs, ys, at, span, y0, p, isFlat, cx, cy, radius, range, yRange, equalUnits, tokens],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f′ = grad(f)', x: xs, y: d1, colour: tokens.tab1, width: 2 },
            { name: 'f″ = grad(grad(f))', x: xs, y: d2, colour: tokens.tab2, dash: 'dashed', width: 2 },
          ]),
          points([
            { name: 'Current f′', x: [at], y: [p], colour: tokens.tab1, size: 9 },
            { name: 'Current f″', x: [at], y: [q], colour: tokens.tab2, size: 9 },
          ]),
        ],
        {
          figure: fig,
          title: 'First & Second Autodiff Derivatives',
          x: { label: 'x', limits: range },
          y: { label: 'Derivatives', limits: { kind: 'auto', nice: true } },
          tooltip: 'axis',
        },
      ),
    [xs, d1, d2, at, p, q, range, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Higher-Order Autodiff: Tangents, Curvature, and Osculating Circles"
      purpose="grad(f) computes the first derivative f′, and nesting grad(grad(f)) computes the second derivative f″. Together they determine the tangent slope and the osculating circle of curvature 1/|κ|."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Smooth Function Selection" columns={3}>
            <Select
              label="Function f(x)"
              value={funcName}
              onChange={(v) => {
                const next = v as FunctionName
                setFuncName(next)
                setX0((FUNCTIONS[next].range[0] + FUNCTIONS[next].range[1]) / 2)
              }}
              options={FUNCTION_OPTIONS}
            />
            <NumberField
              label="Evaluation Coordinate x₀"
              value={at}
              onChange={setX0}
              min={range[0]}
              max={range[1]}
              step={0.1}
              ladder={[-2, 0, 1.5, 2].filter((s) => s >= range[0] && s <= range[1])}
            />
            <Toggle label="Equal Unit Aspect Ratio" value={equalUnits} onChange={setEqualUnits} />
          </ControlPanel>
        </div>
      }
      caption="Drag the handle at x₀ along the curve. The osculating circle of radius R = 1/|κ| matches f in value, tangent slope, and second-order curvature. At inflection points where f″ ≈ 0, curvature vanishes and radius diverges to infinity. The lower plot displays f′ and f″ computed purely via algorithmic differentiation."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={2.25}
          narrowAspect={1.4}
          build={buildTop}
          overlay={<DraggableLine axis="x" value={at} onChange={setX0} min={range[0]} max={range[1]} label="x₀" />}
        />
        <ResponsiveChart aspect={4.5} narrowAspect={2.6} build={buildBottom} />
      </div>
      <ReadoutGroups
        groups={[
          {
            title: 'Autodiff Derivative Values at x₀',
            items: [
              { label: 'x₀', value: fmt(at) },
              { label: 'f(x₀)', value: fmt(y0) },
              { label: 'f′(x₀) = grad(f)', value: fmt(p) },
              { label: 'f″(x₀) = grad(grad(f))', value: fmt(q) },
            ],
          },
          {
            title: 'Differential Geometry (Curvature & Radius)',
            items: [
              { label: 'Curvature κ', value: isFlat ? '≈ 0 (Inflection)' : fmt(kappa) },
              { label: 'Osculating Radius R = 1/|κ|', value: isFlat ? '∞' : fmt(radius) },
              { label: 'gradCheck Relative Error', value: fmt(check.maxRelError, 2) },
            ],
          },
        ]}
      />
    </FigureFrame>
  )
}
