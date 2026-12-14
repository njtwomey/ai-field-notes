import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onGraph,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

type FamilyId = 'bernoulli' | 'poisson' | 'exponential'

type Family = {
  label: string
  /** Natural parameter range shown on the axis. */
  range: [number, number]
  initial: number
  A: (eta: number) => number
  /** A′(η) = E[T(X)]. */
  mean: (eta: number) => number
  /** A″(η) = var[T(X)]. */
  variance: (eta: number) => number
  /** The usual parameter, as text. */
  usual: (eta: number) => string
}

const FAMILIES: Record<FamilyId, Family> = {
  bernoulli: {
    label: 'Bernoulli',
    range: [-6, 6],
    initial: 1,
    A: (eta) => Math.log1p(Math.exp(eta)),
    mean: (eta) => 1 / (1 + Math.exp(-eta)),
    variance: (eta) => {
      const p = 1 / (1 + Math.exp(-eta))
      return p * (1 - p)
    },
    usual: (eta) => `p = ${formatNumber(1 / (1 + Math.exp(-eta)))}`,
  },
  poisson: {
    label: 'Poisson',
    range: [-3, 3],
    initial: 1,
    A: (eta) => Math.exp(eta),
    mean: (eta) => Math.exp(eta),
    variance: (eta) => Math.exp(eta),
    usual: (eta) => `λ = ${formatNumber(Math.exp(eta))}`,
  },
  exponential: {
    label: 'exponential',
    range: [-5, -0.2],
    initial: -1,
    A: (eta) => -Math.log(-eta),
    mean: (eta) => -1 / eta,
    variance: (eta) => 1 / (eta * eta),
    usual: (eta) => `λ = ${formatNumber(-eta)}`,
  },
}

const OPTIONS: { value: FamilyId; label: string }[] = (Object.keys(FAMILIES) as FamilyId[]).map((id) => ({
  value: id,
  label: FAMILIES[id].label,
}))
const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))

/** The log-partition function A(η) of a one-parameter family, with its tangent: the slope is the mean of T(X). */
export function LogPartition() {
  const tk = useTokens()
  // One η per family, so switching family keeps each family's own value inside its own range.
  const { values: state, set } = useParams({
    family: 'bernoulli' as FamilyId,
    bernoulli: FAMILIES.bernoulli.initial,
    poisson: FAMILIES.poisson.initial,
    exponential: FAMILIES.exponential.initial,
  })
  const id = state.family
  const f = FAMILIES[id]
  const [lo, hi] = f.range
  const setEta = (v: number) => {
    const x = Math.min(hi, Math.max(lo, snap(v)))
    set(id === 'bernoulli' ? { bernoulli: x } : id === 'poisson' ? { poisson: x } : { exponential: x })
  }

  const { xs, ys, yRange } = useMemo(() => {
    const xs = toFlat(linspace(f.range[0], f.range[1], 200))
    const ys = xs.map(f.A)
    const yRange: [number, number] = [Math.min(...ys) - 0.5, Math.max(...ys) + 0.5]
    return { xs, ys, yRange }
  }, [f])
  const e = state[id]
  const slope = f.mean(e)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$A(\\eta)$', x: xs, y: ys, colour: tk.tab0 },
            {
              name: 'tangent, slope $\\mathbb{E}[T(X)]$',
              x: xs,
              y: xs.map((x) => f.A(e) + slope * (x - e)),
              dash: 'dashed',
              colour: tk.tab1,
            },
          ]),
        ],
        { figure: fig, x: { label: '$\\eta$', limits: f.range }, y: { label: '$A(\\eta)$', limits: yRange } },
      ),
    [f, xs, ys, yRange, e, slope, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The log-partition function generates the moments"
      caption="$A(\eta)$ is convex. Its slope at $\eta$ is the mean of the sufficient statistic, and its curvature is the variance. Drag the point along the curve, or use the field. For the Poisson, $A = A' = A'' = e^\eta$, so the mean equals the variance."
      controls={
        <>
          <Choice label="family" value={id} options={OPTIONS} onChange={(v) => set({ family: v })} />
          <NumberField
            key={id}
            label="natural parameter $\eta$"
            value={e}
            onChange={setEta}
            min={lo}
            max={hi}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'usual parameter', value: f.usual(e) },
        { label: "$A'(\\eta) = \\mathbb{E}[T(X)]$", value: formatNumber(slope) },
        { label: "$A''(\\eta) = \\operatorname{var}[T(X)]$", value: formatNumber(f.variance(e)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggablePoints
            colour={tk.tab2}
            points={[[e, f.A(e)]]}
            labels={['η']}
            constrain={onGraph(f.A, f.range)}
            onChange={(pts) => {
              const p = pts[0]
              if (p) setEta(p[0])
            }}
          />
        }
      />
    </FigureFrame>
  )
}
