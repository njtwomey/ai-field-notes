import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { makeBags, proportionFits, scoreFit, type Weights } from '../_shared/llp'

const X_RANGE: [number, number] = [-4, 4]
const Y_RANGE: [number, number] = [-4, 4]

/** The line w₁x₁ + w₂x₂ + b = 0 across the plot, or nothing when the weights are all zero. */
function boundary(name: string, w: Weights, colour: string) {
  if (Math.abs(w[1]) < 1e-9 && Math.abs(w[0]) < 1e-9) return []
  if (Math.abs(w[1]) < 1e-9) {
    const x = -w[2] / w[0]
    return [{ name, x: [x, x], y: [X_RANGE[0], X_RANGE[1]], colour }]
  }
  const y = (x: number) => -(w[0] * x + w[2]) / w[1]
  return [{ name, x: [...X_RANGE], y: X_RANGE.map(y), colour }]
}

/**
 * Logistic regression fitted three ways on the same bags: with the proportion loss on bag-mean predictions, with each
 * instance given its bag's proportion as a soft label, and with the true instance labels.
 */
export function ProportionLoss() {
  const t = useTokens()
  const { values, set } = useParams({ size: 16, spread: 0.4, seed: 2 })
  const { size, spread, seed } = values

  const data = useMemo(() => makeBags(size, spread, seed), [size, spread, seed])

  const r = useMemo(() => {
    const fits = proportionFits(data)
    const score = {
      proportion: scoreFit(data, fits.proportion),
      inherit: scoreFit(data, fits.inherit),
      oracle: scoreFit(data, fits.oracle),
    }
    return { bags: data.pi.length, ...fits, score }
  }, [data])

  const errors = data.x1.filter(
    (_, i) => (r.proportion[0] * data.x1[i] + r.proportion[1] * data.x2[i] + r.proportion[2] > 0 ? 1 : 0) !== data.y[i],
  ).length

  const build = useCallback(
    (fig: Figure) => {
      const cls = (c: number) => ({
        name: `true class ${c}`,
        x: data.x1.filter((_, i) => data.y[i] === c),
        y: data.x2.filter((_, i) => data.y[i] === c),
        colour: c === 0 ? t.tab0 : t.tab1,
        symbol: c === 0 ? 'circle' : 'rect',
        size: 8,
      })
      return cartesian(
        [
          points([cls(0), cls(1)]),
          lines([
            ...boundary('proportion loss', r.proportion, t.tab2),
            ...boundary('bag proportion as soft label', r.inherit, t.tab3),
            ...boundary('true labels (oracle)', r.oracle, t.tab4),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      )
    },
    [t, data, r],
  )
  const { score } = r

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Recovering instance labels from bag proportions"
      controls={
        <>
          <NumberField
            label="bag size"
            value={size}
            onChange={(v) => set({ size: v })}
            min={4}
            max={96}
            step={4}
            integer
          />
          <NumberField
            label="spread of proportions $\delta$"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0}
            max={0.5}
            step={0.05}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      caption="Two Gaussian classes are split into bags of equal size. Each bag reveals only its fraction of class 1. Three logistic regressions are fitted to convergence: one matches each bag's mean predicted probability to its proportion (the proportion loss, green boundary), one gives every instance its bag's proportion as a soft label (yellow), and one sees the true labels (pink). The points are coloured by their true class. When the proportions differ across bags, the proportion loss recovers the oracle's boundary and nearly its Brier score. The soft-label fit finds a similar direction here, because the classes are symmetric, but its probabilities are pulled towards the bag proportions, so its Brier score is worse. As the spread of proportions shrinks, the bags carry less information and the proportion-loss fit weakens; at zero spread every bag says one half, the loss is flat at the starting point and no boundary is learnt."
      readouts={[
        { label: 'bags', value: String(r.bags) },
        {
          label: 'accuracy (proportion loss / soft labels / oracle)',
          value: `${formatNumber(score.proportion.accuracy)} / ${formatNumber(score.inherit.accuracy)} / ${formatNumber(score.oracle.accuracy)}`,
        },
        {
          label: 'Brier score',
          value: `${formatNumber(score.proportion.brier)} / ${formatNumber(score.inherit.brier)} / ${formatNumber(score.oracle.brier)}`,
        },
        { label: 'misclassified by proportion loss', value: String(errors) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
