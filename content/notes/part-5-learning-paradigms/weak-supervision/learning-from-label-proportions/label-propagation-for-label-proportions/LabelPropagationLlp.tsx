import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { CONFIGS, type Config, lpLlp, xorBags } from '../_shared/llp'

const RANGE: [number, number] = [-4, 14]
const CONFIG_OPTIONS: { value: Config; label: string }[] = [
  { value: 'A', label: 'A' },
  { value: 'B', label: 'B' },
]
const SHAPES = ['circle', 'rect', 'triangle']
const AXES = { aspect: 'equal' as const, x: { label: '$x_1$', limits: RANGE }, y: { label: '$x_2$', limits: RANGE } }

const accuracy = (f: number[], y: number[]) => f.filter((v, i) => (v > 0.5 ? 1 : 0) === y[i]).length / y.length

/**
 * LP-LLP of Poyiadzi, Santos-Rodriguez and Twomey (2018): propagate soft labels (each point starts at its bag's
 * proportion) through (1 − α)(I − αS)⁻¹, then project onto the bag-mass constraints and the box [0, 1] by alternating
 * projections, and repeat.
 */
export function LabelPropagationLlp() {
  const t = useTokens()
  const { values, set } = useParams({ config: 'B' as Config, size: 120, alpha: 0.5, gamma: 0.2, seed: 1 })
  const { config, size, alpha, gamma, seed } = values

  const data = useMemo(() => xorBags(size, config, seed), [size, config, seed])

  const r = useMemo(() => {
    const { labels, propagated } = lpLlp(data, CONFIGS[config], alpha, gamma)
    // Bag-majority baseline: every point takes its bag's majority label.
    const majority = data.bag.map((k) => (CONFIGS[config][k] > 0.5 ? 1 : 0))
    return {
      f: labels,
      acc: accuracy(labels, data.y),
      unc: accuracy(propagated, data.y),
      maj: accuracy(majority, data.y),
    }
  }, [data, alpha, gamma, config])

  const buildBags = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2]
      return cartesian(
        [
          points(
            CONFIGS[config].map((p, k) => ({
              name: `bag ${k + 1} ($\\pi = ${p}$)`,
              x: data.x1.filter((_, i) => data.bag[i] === k),
              y: data.x2.filter((_, i) => data.bag[i] === k),
              colour: slots[k],
              symbol: SHAPES[k],
              size: 8,
            })),
          ),
        ],
        { figure: fig, ...AXES },
      )
    },
    [t, data, config],
  )
  const buildLabels = useCallback(
    (fig: Figure) => {
      const predicted = r.f.map((v) => (v > 0.5 ? 1 : 0))
      return cartesian(
        [
          points(
            [0, 1].map((c) => ({
              name: `predicted ${c}`,
              x: data.x1.filter((_, i) => predicted[i] === c),
              y: data.x2.filter((_, i) => predicted[i] === c),
              colour: c === 0 ? t.tab0 : t.tab1,
              symbol: SHAPES[c],
              size: 8,
            })),
          ),
        ],
        { figure: fig, ...AXES },
      )
    },
    [t, data, r],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label propagation with bag-mass constraints on XOR data"
      controls={
        <>
          <Choice
            label="bag proportions"
            value={config}
            options={CONFIG_OPTIONS}
            onChange={(v) => set({ config: v })}
          />
          <NumberField
            label="points $n$"
            value={size}
            onChange={(v) => set({ size: v })}
            min={60}
            max={300}
            step={60}
            integer
          />
          <NumberField
            label="$\alpha$ (neighbours vs. own bag)"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="kernel $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.02}
            max={2}
            step={0.02}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      caption="Three bags of XOR data, following the synthetic set-up of the LP-LLP paper: class 1 sits at corners (0, 0) and (10, 10), class 0 at the other two, and each bag reveals only its proportion of class 1 (configuration A: 0.6, 0.4, 0.5; B: 0.85, 0.25, 0.4). Left: bag membership, which is unrelated to position. Right: the labels LP-LLP assigns after ten rounds of propagation and projection. Configuration B, whose proportions differ more, is recovered almost perfectly; A, whose proportions all lie near one half, is harder. The readouts compare propagation alone, without the projection step, and the bag-majority rule. The figure is a sketch of the method, not a reproduction of the paper's tables."
      readouts={[
        { label: 'LP-LLP accuracy', value: formatNumber(r.acc) },
        { label: 'propagation only', value: formatNumber(r.unc) },
        { label: 'bag majority', value: formatNumber(r.maj) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildBags} />
        <ResponsiveChart className="min-w-0" square build={buildLabels} />
      </div>
    </FigureFrame>
  )
}
