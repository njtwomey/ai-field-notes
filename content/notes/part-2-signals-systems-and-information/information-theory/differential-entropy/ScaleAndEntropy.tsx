import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'

const log2 = (x: number) => Math.log(x) / Math.LN2
const SQRT12 = Math.sqrt(12)
/** Differential entropies in bits of a Gaussian and a uniform with standard deviation s. */
const hGauss = (s: number) => 0.5 * log2(2 * Math.PI * Math.E * s * s)
const hUniform = (s: number) => log2(SQRT12 * s)

const S_GRID = toFlat(linspace(0.05, 3, 150))
const X_GRID = toFlat(linspace(-6, 6, 481))

const H_GAUSS = S_GRID.map(hGauss)
const H_UNIFORM = S_GRID.map(hUniform)

/**
 * A Gaussian and a uniform with the same standard deviation s. Both differential entropies fall by one bit each time
 * s halves, pass below zero for small s, and the Gaussian always has the larger entropy.
 */
export function ScaleAndEntropy() {
  const { values, set } = useParams({ s: 1 })
  const tokens = useTokens()
  const { s } = values
  const width = SQRT12 * s
  const setS = (v: number) => set({ s: v })

  const densities = useMemo(() => {
    const g = toFlat(normal(0, s).prob(X_GRID))
    const u = X_GRID.map((x) => (Math.abs(x) <= width / 2 ? 1 / width : 0))
    return { g, u }
  }, [s, width])

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Gaussian', x: X_GRID, y: densities.g, colour: tokens.tab0 },
            { name: 'uniform', x: X_GRID, y: densities.u, colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-6, 6] }, y: { label: 'density', limits: [0, 3] } },
      ),
    [densities, tokens],
  )
  // s is the horizontal position on the entropy curves, so dragging along the axis sets it.
  const buildEntropies = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Gaussian', x: S_GRID, y: H_GAUSS, colour: tokens.tab0 },
            { name: 'uniform', x: S_GRID, y: H_UNIFORM, colour: tokens.tab1 },
            { x: [0, 3], y: [0, 0], colour: tokens.muted, width: 1, opacity: 0.7, dash: 'dashed' },
          ]),
          points([{ name: 'current s', x: [s, s], y: [hGauss(s), hUniform(s)], colour: tokens.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'standard deviation s', limits: [0, 3] },
          y: { label: 'differential entropy (bits)', limits: [-3, 4] },
        },
      ),
    [s, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Differential entropy depends on scale"
      caption="A Gaussian and a uniform distribution with the same standard deviation $s$. Left: their densities. Right: their differential entropies in bits against $s$. Halving $s$ lowers both by exactly one bit, so for small $s$ they become negative: a narrow density exceeds 1 and its log is positive. At every $s$ the Gaussian has the higher entropy, by 0.25 bits, because it is the maximum-entropy distribution for a given variance. Drag $s$ or use the slider."
      controls={<NumberField label="standard deviation s" value={s} onChange={setS} min={0.05} max={3} step={0.01} />}
      readouts={[
        { label: 'h(Gaussian)', value: `${formatNumber(hGauss(s))} bits` },
        { label: 'h(uniform)', value: `${formatNumber(hUniform(s))} bits` },
        { label: 'uniform width', value: formatNumber(width) },
        { label: 'difference', value: `${formatNumber(hGauss(s) - hUniform(s))} bits` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildDensities} />
        <ResponsiveChart
          aspect={1.2}
          narrowAspect={1.5}
          build={buildEntropies}
          overlay={
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={s}
              onChange={setS}
              min={0.05}
              max={3}
              step={0.01}
              label="s"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
