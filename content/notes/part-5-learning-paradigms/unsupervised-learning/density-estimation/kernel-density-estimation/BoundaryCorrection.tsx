import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { integrate } from '../_shared/bimodal'
import { boundaryEstimates, EXPONENTIAL, exponentialSample } from '../_shared/boundary'

const X_LIMITS: [number, number] = [-1, 4]
const GRID = Array.from(toFlat(linspace(X_LIMITS[0], X_LIMITS[1], 251)))
const TRUTH = Array.from(toFlat(EXPONENTIAL.prob(GRID))).map((f, i) => (GRID[i] < 0 ? 0 : f))
const BELOW = GRID.map((x) => x <= 0)
const ZERO = GRID.findIndex((x) => x >= 0)

/**
 * A Gaussian kernel density estimate of an exponential sample, which has a boundary at 0, without correction, with
 * the kernels reflected at 0, and with each kernel's mass inside [0, ∞) renormalised.
 */
export function BoundaryCorrection() {
  const t = useTokens()
  const { values, set } = useParams({ h: 0.3, n: 300, seed: 4 })
  const { h, n, seed } = values
  const data = useMemo(() => exponentialSample(n, seed), [n, seed])
  const est = useMemo(() => boundaryEstimates(data, h, GRID), [data, h])
  const leaked = integrate(
    GRID.filter((_, i) => BELOW[i]),
    est.none.filter((_, i) => BELOW[i]),
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true density', x: GRID, y: TRUTH, colour: t.fg, width: 1.5, dash: 'dashed' },
            { name: 'no correction', x: GRID, y: est.none, colour: t.tab0, width: 2 },
            { name: 'reflection', x: GRID, y: est.reflection, colour: t.tab1, width: 2 },
            { name: 'renormalisation', x: GRID, y: est.renormalisation, colour: t.tab2, width: 2, dash: 'dashed' },
          ]),
          points([{ name: 'sample', x: data, y: data.map(() => -0.04), colour: t.muted, size: 4, opacity: 0.5 }]),
        ],
        { figure: fig, x: { label: 'x', limits: X_LIMITS }, y: { label: 'density', limits: [-0.08, 1.2] } },
      ),
    [data, est, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bias at a boundary"
      caption="A sample from the exponential distribution with rate 1 (true density ink and dashed, zero below 0), estimated with a Gaussian kernel. Without correction (blue), the kernels of points near 0 spill mass below 0, and the estimate at 0 falls to about half the true value. Reflection (orange) adds each kernel's mirror image across 0; renormalisation (green, dashed) divides by the share of a kernel that lies above 0. Both restore the level at 0 to within a term of order $h$ times the slope there, which for this density pulls the estimate down by about $0.8h$. Widen the bandwidth to see the boundary error grow."
      controls={
        <>
          <NumberField label="bandwidth $h$" value={h} onChange={(v) => set({ h: v })} min={0.03} max={1} step={0.01} />
          <NumberField
            label="sample size $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={2000}
            step={10}
            integer
            ladder={[50, 300, 2000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'estimate at 0, no correction', value: formatNumber(est.none[ZERO]) },
        { label: 'estimate at 0, reflection', value: formatNumber(est.reflection[ZERO]) },
        { label: 'estimate at 0, renormalisation', value: formatNumber(est.renormalisation[ZERO]) },
        { label: 'true density at 0', value: '1' },
        { label: 'mass below 0, no correction', value: formatNumber(leaked) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
