import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { FORRESTER_MIN, FORRESTER_X_MIN, forresterAt, forresterCurve, forresterLow } from '../../_shared/forrester'

const XS = Array.from({ length: 401 }, (_, i) => i / 400)
/** The full-fidelity function on the grid. */
const HIGH = forresterCurve(XS)

/**
 * The Forrester function and its cheap approximation a f(x) + b (x − 0.5) − c: correlated, but with the minimum in
 * the wrong place, so optimising the cheap version alone finds the wrong configuration.
 */
export function ForresterFidelities() {
  const { values: state, set } = useParams({ a: 0.5, b: 10, c: -5 })
  const { a, b, c } = state

  const result = useMemo(() => {
    const low = forresterLow({ a, b, c })
    const xLow = low.minimiser
    return {
      high: HIGH,
      low: low.curve(XS),
      xHigh: FORRESTER_X_MIN,
      xLow,
      fHigh: FORRESTER_MIN,
      fLow: low.minimum,
      highAtLow: forresterAt(xLow),
    }
  }, [a, b, c])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'full fidelity f', x: XS, y: result.high, colour: t.fg, width: 2 },
            { name: 'low fidelity', x: XS, y: result.low, colour: t.tab1, width: 2 },
          ]),
          points([
            { name: 'full-fidelity minimum', x: [result.xHigh], y: [result.fHigh], colour: t.fg, size: 8 },
            { name: 'low-fidelity minimum', x: [result.xLow], y: [result.fLow], colour: t.tab1, size: 8 },
            { name: 'f at the cheap minimiser', x: [result.xLow], y: [result.highAtLow], colour: t.tab1, size: 8 },
          ]),
          referenceLines(
            { x: [{ value: result.xLow, label: 'cheap minimiser' }] },
            { colour: t.muted, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          x: { label: 'hyperparameter x', limits: [0, 1] },
          y: { label: 'loss', limits: [-10, 20] },
        },
      ),
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A cheap approximation with its minimum in the wrong place"
      caption="The Forrester function $f(x) = (6x - 2)^2 \sin(12x - 4)$ stands for the full-fidelity validation loss (ink). Its low-fidelity version $a f(x) + b(x - 0.5) - c$ (orange) is what a cheap evaluation returns: correlated with $f$, but scaled, tilted and shifted. With the default $a = 0.5$, $b = 10$, $c = -5$ its minimum sits at $x = 0.092$ (grey dashed line), far from the full-fidelity minimum at $x = 0.757$, and evaluating the cheap minimiser at full fidelity gives a loss of −0.52 against the optimum −6.02. Set $b = 0$ and the two minima coincide: a scale and an offset do not move the minimiser, a tilt does. A multi-fidelity model learns the relation between the fidelities from a few expensive evaluations instead of trusting the cheap one."
      controls={
        <>
          <NumberField label="scale a" value={a} onChange={(v) => set({ a: v })} min={0.1} max={1.5} step={0.05} />
          <NumberField label="tilt b" value={b} onChange={(v) => set({ b: v })} min={-20} max={20} step={0.5} />
          <NumberField label="offset c" value={c} onChange={(v) => set({ c: v })} min={-10} max={10} step={0.5} />
        </>
      }
      readouts={[
        { label: 'full-fidelity minimum', value: `${formatNumber(result.fHigh)} at x = ${formatNumber(result.xHigh)}` },
        { label: 'low-fidelity minimum', value: `${formatNumber(result.fLow)} at x = ${formatNumber(result.xLow)}` },
        { label: 'full-fidelity loss at the cheap minimiser', value: formatNumber(result.highAtLow) },
        { label: 'regret of trusting the cheap version', value: formatNumber(result.highAtLow - result.fHigh) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
