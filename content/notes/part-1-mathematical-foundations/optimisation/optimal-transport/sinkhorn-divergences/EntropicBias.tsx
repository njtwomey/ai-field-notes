import { useCallback, useMemo, useState } from 'react'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { sinkhorn } from '../_shared/ot'

const N = 24
const ITERS = 200
const SCALES = toFlat(linspace(0.2, 1.5, 27))
const W = new Array(N).fill(1 / N)
const ALPHA = (() => {
  const r = new Generator(5)
  return Array.from({ length: N }, () => item(r.normal([]))).sort((a, b) => a - b)
})()
const MEAN_SQ = ALPHA.reduce((s, x) => s + x * x, 0) / N

const cost1d = (x: number[], y: number[]) => x.map((xi) => y.map((yj) => (xi - yj) ** 2))
const otEps = (x: number[], y: number[], eps: number) => sinkhorn(W, W, cost1d(x, y), eps, ITERS, 1e-7).dual

/** A range that covers every range shown so far and never shrinks, so the axis holds still while ε moves. */
function useHeld(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const SCALE = { min: 0.2, max: 1.5, step: 0.05 }

/**
 * A fixed sample α and its rescaled copy β = s·α. The entropic cost OT_ε(α, β) is smallest for a shrunken β; the
 * Sinkhorn divergence, which subtracts the self-transport terms, is smallest at s = 1 for every ε.
 */
export function EntropicBias() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ eps: 0.3, scale: 1 })
  const { eps, scale } = state

  const curves = useMemo(() => {
    const selfA = otEps(ALPHA, ALPHA, eps)
    const ot: number[] = []
    const div: number[] = []
    for (const s of SCALES) {
      const beta = ALPHA.map((x) => s * x)
      const v = otEps(ALPHA, beta, eps)
      ot.push(v)
      div.push(v - 0.5 * selfA - 0.5 * otEps(beta, beta, eps))
    }
    const argmin = (ys: number[]) => SCALES[ys.indexOf(Math.min(...ys))]
    return { ot, div, selfA, argOt: argmin(ot), argDiv: argmin(div) }
  }, [eps])

  const exact = useMemo(() => SCALES.map((s) => (1 - s) ** 2 * MEAN_SQ), [])
  const costRange = useHeld(niceRange(padRange(extentOf([...exact, ...curves.ot, ...curves.div]) ?? [0, 1], 0.04)))
  const buildCosts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact $W_2^2$', x: SCALES, y: exact, colour: tokens.tab2 },
            {
              name: 'entropic cost $\\mathrm{OT}_\\varepsilon(\\alpha, \\beta)$',
              x: SCALES,
              y: curves.ot,
              colour: tokens.tab0,
            },
            {
              name: 'Sinkhorn divergence $S_\\varepsilon(\\alpha, \\beta)$',
              x: SCALES,
              y: curves.div,
              colour: tokens.tab1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'scale $s$ of $\\beta$', limits: [SCALE.min, SCALE.max] },
          y: { label: 'cost', limits: costRange },
        },
      ),
    [exact, curves, costRange, tokens],
  )

  const buildSamples = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: '$\\alpha$', x: ALPHA, y: ALPHA.map(() => 1), colour: tokens.tab0 },
            {
              name: '$\\beta = s \\alpha$',
              x: ALPHA.map((x) => scale * x),
              y: ALPHA.map(() => 0),
              colour: tokens.tab1,
            },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [-4, 4] }, y: { limits: [-0.5, 1.5] } },
      ),
    [scale, tokens],
  )

  const i = Math.round((scale - SCALES[0]) / 0.05)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The entropic bias and its correction"
      caption="$\beta$ is the sample $\alpha$ scaled by $s$. Change $\varepsilon$, and drag the vertical line (or use the slider) to pick $s$. The entropic cost $\mathrm{OT}_\varepsilon$ is not zero at $s = 1$ and is minimised by a shrunken $\beta$, more so for larger $\varepsilon$. The Sinkhorn divergence $S_\varepsilon$ is zero at $s = 1$ and minimised there for every $\varepsilon$, like the exact cost $W_2^2$."
      controls={
        <>
          <NumberField
            label="$\varepsilon$"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.1}
            max={3}
            log
            ladder={[0.1, 0.3, 1, 3]}
          />
          <NumberField label="scale $s$" value={scale} onChange={(v) => set({ scale: v })} {...SCALE} />
        </>
      }
      readouts={[
        { label: '$\\mathrm{OT}_\\varepsilon(\\alpha, \\alpha)$', value: formatNumber(curves.selfA) },
        { label: 'argmin of $\\mathrm{OT}_\\varepsilon$', value: `s = ${formatNumber(curves.argOt)}` },
        { label: 'argmin of $S_\\varepsilon$', value: `s = ${formatNumber(curves.argDiv)}` },
        { label: '$S_\\varepsilon$ at this $s$', value: formatNumber(curves.div[i] ?? NaN) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          aspect={1.4}
          build={buildCosts}
          overlay={
            <DraggableLine
              colour={tokens.tab3}
              axis="x"
              value={scale}
              onChange={(v) => set({ scale: v })}
              min={SCALE.min}
              max={SCALE.max}
              step={SCALE.step}
              label="$s$"
            />
          }
        />
        <ResponsiveChart aspect={0.95} build={buildSamples} />
      </div>
    </FigureFrame>
  )
}
