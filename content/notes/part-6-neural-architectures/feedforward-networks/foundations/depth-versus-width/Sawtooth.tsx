import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { relu } from 'omai-engine/nn'
import { interp } from 'omai-engine/numerics/interpolate'
import { linspace, mul, sub, tensor, toFlat, type Value } from 'omai-engine/tensor'

/** The tent map as a width-2 ReLU layer, 2 relu(x) − 4 relu(x − ½), composed `depth` times over the points. */
function sawtooth(xs: readonly number[], depth: number): number[] {
  let y: Value = tensor([...xs])
  for (let i = 0; i < depth; i++) y = sub(mul(relu(y), 2), mul(relu(sub(y, 0.5)), 4))
  return toFlat(y)
}

const X_RANGE: [number, number] = [0, 1]
const Y_RANGE: [number, number] = [-0.1, 1.1]
const FINE = toFlat(linspace(0, 1, 2049))

export function Sawtooth() {
  const tk = useTokens()
  const { values, set } = useParams({ depth: 4, width: 8 })
  const { depth, width } = values

  const { exact, deep, knots, shallow, error } = useMemo(() => {
    // Every breakpoint of the depth-k sawtooth lies on the grid j / 2^k, so this grid draws it exactly.
    const e = toFlat(linspace(0, 1, 2 ** depth + 1))
    // A one-hidden-layer ReLU network with m units and evenly spaced knots: the interpolant at m + 1 points.
    const k = toFlat(linspace(0, 1, width + 1))
    const atKnots = sawtooth(k, depth)
    const between = toFlat(interp(FINE, k, atKnots))
    const truth = sawtooth(FINE, depth)
    return {
      exact: e,
      deep: sawtooth(e, depth),
      knots: k,
      shallow: atKnots,
      error: Math.max(...truth.map((v, i) => Math.abs(v - between[i]))),
    }
  }, [depth, width])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `deep: ${depth} layers × 2 units`, x: exact, y: deep, colour: tk.tab0 },
            { name: `shallow: 1 layer × ${width} units`, x: knots, y: shallow, colour: tk.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'output', limits: Y_RANGE } },
      ),
    [exact, deep, knots, shallow, depth, width, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A sawtooth that depth builds cheaply and width does not"
      caption="The deep line is the tent map composed with itself $k$ times. It is computed exactly by $k$ hidden layers of 2 ReLU units and has $2^k$ linear pieces. The shallow line is a one-hidden-layer ReLU network with $m$ units and evenly spaced knots, which has at most $m + 1$ pieces. Each extra layer doubles the units the shallow network needs; with fewer than $2^k$ units its largest error is large."
      controls={
        <>
          <NumberField
            label="depth $k$ of the deep network"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="width $m$ of the shallow network"
            value={width}
            onChange={(v) => set({ width: v })}
            min={1}
            max={256}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'pieces of the sawtooth', value: `${2 ** depth}` },
        { label: 'deep units', value: `${2 * depth}` },
        { label: 'shallow units needed', value: `${2 ** depth - 1}` },
        { label: 'largest error of the shallow network', value: formatNumber(error) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
