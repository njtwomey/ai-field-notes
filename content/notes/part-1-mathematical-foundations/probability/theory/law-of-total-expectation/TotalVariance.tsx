import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const XS = toFlat(linspace(20, 120, 400))

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * Two groups with Gaussian scores. The total variance of a random student's score splits into the average variance
 * within the groups plus the variance of the group means.
 */
export function TotalVariance() {
  const tk = useTokens()
  const { values: state, set } = useParams({ weightA: 0.3, meanA: 60, meanB: 80, sdA: 5, sdB: 4 })

  const result = useMemo(() => {
    const weightB = 1 - state.weightA
    const mean = state.weightA * state.meanA + weightB * state.meanB
    const within = state.weightA * state.sdA ** 2 + weightB * state.sdB ** 2
    const between = state.weightA * (state.meanA - mean) ** 2 + weightB * (state.meanB - mean) ** 2
    const a = XS.map((x) => (state.weightA * item(normalPdf((x - state.meanA) / state.sdA))) / state.sdA)
    const b = XS.map((x) => (weightB * item(normalPdf((x - state.meanB) / state.sdB))) / state.sdB)
    const curves = [
      { name: 'group A (weighted)', x: XS, y: a, colour: tk.tab0, area: 0.25 },
      { name: 'group B (weighted)', x: XS, y: b, colour: tk.tab1, area: 0.25 },
      { name: 'all students', x: XS, y: a.map((v, i) => v + b[i]), dash: 'dashed' as const, colour: tk.tab2 },
    ]
    const top = Math.max(...curves[2].y, ...a, ...b)
    return { mean, within, between, curves, top }
  }, [state.weightA, state.meanA, state.meanB, state.sdA, state.sdB, tk])

  const yRange = useHeldRange(niceRange([0, result.top * 1.04]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(result.curves)], {
        figure: fig,
        x: { label: 'score x', limits: [20, 120] },
        y: { label: 'density', limits: yRange },
      }),
    [result, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Within-group and between-group variance"
      caption="Each group's scores are Gaussian. The dashed curve is the distribution of a randomly chosen student's score, a mixture of the two groups. Its variance is the average within-group variance plus the variance of the group means. Move the means apart and the between-group term grows; shrink the spreads and only the between-group term is left."
      controls={
        <>
          <NumberField
            label="share in group A"
            value={state.weightA}
            onChange={(v) => set({ weightA: v })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="group A mean"
            value={state.meanA}
            onChange={(v) => set({ meanA: v })}
            min={40}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="group B mean"
            value={state.meanB}
            onChange={(v) => set({ meanB: v })}
            min={40}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="group A standard deviation"
            value={state.sdA}
            onChange={(v) => set({ sdA: v })}
            min={1}
            max={12}
            step={0.5}
          />
          <NumberField
            label="group B standard deviation"
            value={state.sdB}
            onChange={(v) => set({ sdB: v })}
            min={1}
            max={12}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'E[X]', value: formatNumber(result.mean) },
        { label: 'E[var(X | Y)] (within)', value: formatNumber(result.within) },
        { label: 'var(E[X | Y]) (between)', value: formatNumber(result.between) },
        { label: 'var(X) (total)', value: formatNumber(result.within + result.between) },
        {
          label: 'share between groups',
          value: `${Math.round((100 * result.between) / (result.within + result.between))}%`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
