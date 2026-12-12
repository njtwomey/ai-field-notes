import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const S = toFlat(linspace(0.001, 0.999, 250))

/**
 * The beta calibration family μ(s) = 1 / (1 + 1 / (e^c s^a / (1 − s)^b)), parametrised by a, b and the midpoint m
 * where μ(m) = 1/2, so that c = b ln(1 − m) − a ln m. a = b = 1, m = 1/2 is the identity.
 */
export function BetaFamily() {
  const { values, set } = useParams({ a: 1, b: 1, m: 0.5 })
  const { a, b, m } = values

  const c = b * Math.log(1 - m) - a * Math.log(m)
  const curve = useMemo(() => S.map((s) => 1 / (1 + 1 / (Math.exp(c) * s ** a * (1 - s) ** -b))), [a, b, c])
  const shape =
    Math.abs(a - 1) < 1e-9 && Math.abs(b - 1) < 1e-9 && Math.abs(m - 0.5) < 1e-9
      ? 'identity'
      : a === b
        ? a > 1
          ? 'sigmoid'
          : a < 1
            ? 'inverse sigmoid'
            : 'shifted identity'
        : 'asymmetric'
  // The midpoint is a point on the curve with an obvious place on the chart: drag it along the line μ = 1/2.

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'identity', x: [0, 1], y: [0, 1], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'μ = 1/2', x: [0, 1], y: [0.5, 0.5], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'beta calibration map', x: S, y: curve, colour: t.tab0, width: 2 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'score s', limits: [0, 1] },
          y: { label: 'calibrated probability μ(s)', limits: [0, 1] },
        },
      ),
    [curve, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The beta calibration family"
      caption="Each curve maps a classifier's score s to a calibrated probability. The parameters a and b weight ln s and −ln(1 − s); the midpoint m is where the curve crosses 1/2 (drag the vertical line). a = b > 1 gives sigmoids, a = b < 1 inverse sigmoids, a ≠ b skewed curves. At a = b = 1 and m = 1/2 the map is the identity, which the logistic family cannot produce."
      controls={
        <>
          <NumberField label="a" value={a} onChange={(v) => set({ a: v })} min={0} max={5} step={0.05} slider={false} />
          <NumberField label="b" value={b} onChange={(v) => set({ b: v })} min={0} max={5} step={0.05} slider={false} />
          <NumberField
            label="midpoint m"
            value={m}
            onChange={(v) => set({ m: v })}
            min={0.02}
            max={0.98}
            step={0.005}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'c', value: formatNumber(c) },
        { label: 'shape', value: shape },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggableLine
              axis="x"
              value={m}
              onChange={(v) => set({ m: v })}
              min={0.02}
              max={0.98}
              step={0.005}
              label="midpoint m"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
