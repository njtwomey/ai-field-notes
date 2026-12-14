import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { relu } from 'omai-engine/nn'
import { expit } from 'omai-engine/numerics/special'
import { expandDims, linspace, matmul, mul, sub, tensor, toFlat } from 'omai-engine/tensor'

type Target = 'sine' | 'bump' | 'kink'
type Units = 'sigmoid' | 'relu'

const TARGETS: Record<Target, (x: number) => number> = {
  sine: (x) => Math.sin(2 * Math.PI * x),
  bump: (x) => Math.exp(-((x - 0.4) ** 2) / 0.01),
  kink: (x) => Math.abs(x - 0.6) - 0.3 * x,
}
const TARGET_OPTIONS: { value: Target; label: string }[] = [
  { value: 'sine', label: 'sine' },
  { value: 'bump', label: 'bump' },
  { value: 'kink', label: 'kink' },
]
const UNIT_OPTIONS: { value: Units; label: string }[] = [
  { value: 'sigmoid', label: 'sigmoid' },
  { value: 'relu', label: 'ReLU' },
]

const XS = toFlat(linspace(0, 1, 801))
const X_COLUMN = expandDims(tensor(XS), 1)
const X_RANGE: [number, number] = [0, 1]

/**
 * One hidden layer with n units approximating f on [0, 1] from its values at n + 1 evenly spaced knots t_j, evaluated
 * on XS as hidden activations [801, n] times output weights. Sigmoid units: a staircase, one steep sigmoid at each
 * midpoint between knots, of height f(t_j) − f(t_{j−1}). ReLU units: the piecewise-linear interpolant, one ReLU per
 * knot whose weight is the change of slope there.
 */
function network(f: (x: number) => number, n: number, units: Units, steepness: number): number[] {
  const t = toFlat(linspace(0, 1, n + 1))
  const ft = t.map(f)
  if (units === 'sigmoid') {
    const mids = t.slice(1).map((v, j) => (t[j] + v) / 2)
    const heights = ft.slice(1).map((v, j) => v - ft[j])
    const hidden = expit(mul(sub(X_COLUMN, tensor([mids])), steepness * n))
    return toFlat(matmul(hidden, tensor(heights))).map((y) => y + ft[0])
  }
  const slope = ft.slice(1).map((v, j) => (v - ft[j]) * n)
  const weights = slope.map((s, j) => (j === 0 ? s : s - slope[j - 1]))
  const hidden = relu(sub(X_COLUMN, tensor([t.slice(0, n)])))
  return toFlat(matmul(hidden, tensor(weights))).map((y) => y + ft[0])
}

export function StepApproximation() {
  const tk = useTokens()
  const { values, set } = useParams({ target: 'sine' as Target, units: 'sigmoid' as Units, n: 10, steepness: 20 })
  const { target, units, n, steepness } = values

  const { truth, approx, error } = useMemo(() => {
    const f = TARGETS[target]
    const y = XS.map(f)
    const g = network(f, n, units, steepness)
    return { truth: y, approx: g, error: Math.max(...y.map((v, i) => Math.abs(v - g[i]))) }
  }, [target, units, n, steepness])
  const yRange = useHeldRange(fitRange([...truth, ...approx]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'target $f$', x: XS, y: truth, colour: tk.tab0 },
            {
              name: `network, ${n} ${units === 'relu' ? 'ReLU' : 'sigmoid'} units`,
              x: XS,
              y: approx,
              colour: tk.tab1,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'f(x)', limits: yRange } },
      ),
    [truth, approx, n, units, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One hidden layer approximating a continuous function"
      caption="The network has $n$ hidden units and a linear output. Sigmoid units build a staircase: each is a steep step placed between two knots, with height equal to the change of $f$ between them. ReLU units build the piecewise-linear interpolant: each adds a change of slope at a knot. Increase $n$ and the largest error falls; for sigmoids it falls like $1/n$, for ReLUs on a smooth target like $1/n^2$. The steepness slider sets the sigmoid slope in units of $n$."
      controls={
        <>
          <Choice label="target $f$" value={target} options={TARGET_OPTIONS} onChange={(v) => set({ target: v })} />
          <Choice label="hidden units" value={units} options={UNIT_OPTIONS} onChange={(v) => set({ units: v })} />
          <NumberField
            label="number of units $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={60}
            step={1}
            integer
          />
          {units === 'sigmoid' && (
            <NumberField
              label="steepness ($\times n$)"
              value={steepness}
              onChange={(v) => set({ steepness: v })}
              min={1}
              max={200}
              step={1}
              integer
            />
          )}
        </>
      }
      readouts={[{ label: 'largest error on [0, 1]', value: formatNumber(error) }]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
