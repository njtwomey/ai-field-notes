import { useCallback } from 'react'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const P = toFlat(linspace(0.005, 1, 200))
const LOG = P.map((p) => -Math.log(p))
const BRIER = P.map((p) => (1 - p) ** 2)

/**
 * The penalty each score gives one case, as a function of the probability q assigned to the class that occurred: the
 * log score −log q is unbounded as q → 0; the (binary) Brier score (1 − q)² is at most 1.
 */
export function PenaltyCurves() {
  const tk = useTokens()
  const { values, set } = useParams({ q: 0.1 })
  const { q } = values

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log loss $-\\ln q$', x: P, y: LOG, colour: tk.tab0, width: 2 },
            { name: 'Brier $(1 - q)^2$', x: P, y: BRIER, colour: tk.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'probability $q$ given to the true outcome', limits: [0, 1] },
          y: { label: 'penalty', limits: [0, 5] },
        },
      ),
    [tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How much one prediction costs"
      caption="Each curve is the penalty for one case as a function of $q$, the probability the model gave to the outcome that happened. Drag the $q$ line towards 0: a confident wrong prediction costs a bounded 1 under the Brier score, and an unbounded amount under log loss."
      readouts={[
        { label: 'q', value: formatNumber(q) },
        { label: 'log loss −ln q', value: formatNumber(-Math.log(q)) },
        { label: 'Brier (1 − q)²', value: formatNumber((1 - q) ** 2) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          aspect={576 / 300}
          narrowAspect={1.3}
          build={build}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={q}
              onChange={(v) => set({ q: v })}
              min={0.005}
              max={1}
              step={0.005}
              label="$q$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
