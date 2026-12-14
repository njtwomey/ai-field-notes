import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const N = 4000
const THRESHOLDS = toFlat(linspace(0.001, 0.999, 250))

/**
 * Expected cost per decision against the decision threshold, for a calibrated classifier on simulated data. Correct
 * decisions cost nothing (c₀₀ = c₁₁ = 0), so the optimal threshold is p* = c₁₀ / (c₁₀ + c₀₁).
 */
export function CostCurve() {
  const { values: state, set } = useParams({ fp: 5, fn: 100, base: 0.05, separation: 2.5, threshold: 0.5 })

  // Simulated examples: a latent score is N(±d/2, 1) by class, and the probability reported for each example is the
  // exact posterior P(j = 1 | score) under that model, so the classifier is calibrated by construction.
  const data = useMemo(() => {
    const g = new Generator(7)
    const d = state.separation
    const pi = state.base
    const labels: boolean[] = []
    const probs: number[] = []
    for (let i = 0; i < N; i++) {
      const positive = item(g.uniform([])) < pi
      const s = (positive ? d / 2 : -d / 2) + item(g.normal([]))
      // Likelihood ratio of N(d/2, 1) to N(−d/2, 1) at s is exp(d s).
      const odds = (pi / (1 - pi)) * Math.exp(d * s)
      labels.push(positive)
      probs.push(odds / (1 + odds))
    }
    return { labels, probs }
  }, [state.base, state.separation])

  const pStar = state.fp / (state.fp + state.fn)

  const evaluate = useMemo(
    () => (t: number) => {
      let tp = 0
      let fpCount = 0
      let fnCount = 0
      let tn = 0
      for (let i = 0; i < N; i++) {
        const flag = data.probs[i] >= t
        if (data.labels[i]) {
          if (flag) tp++
          else fnCount++
        } else if (flag) fpCount++
        else tn++
      }
      return { tp, fp: fpCount, fn: fnCount, tn, cost: (fpCount * state.fp + fnCount * state.fn) / N }
    },
    [data, state.fp, state.fn],
  )

  const curve = useMemo(() => THRESHOLDS.map((t) => evaluate(t).cost), [evaluate])
  const top = Math.max(...curve) * 1.08
  const at = evaluate(state.threshold)
  const atStar = evaluate(pStar)
  const atHalf = evaluate(0.5)

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'expected cost', x: THRESHOLDS, y: curve, colour: t.tab0, width: 2 },
            {
              name: 'optimal threshold $p^*$',
              x: [pStar, pStar],
              y: [0, top],
              colour: t.tab1,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'decision threshold on $p$', limits: [0, 1] },
          y: { label: 'expected cost per decision', limits: [0, top] },
        },
      ),
    [curve, pStar, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Expected cost against the threshold"
      caption="Each simulated example gets a calibrated probability $p$ of being positive and is flagged when $p$ is at least the threshold. The blue curve is the average cost per decision; correct decisions cost nothing. The orange dashed line is Elkan's optimal threshold $p^* = c_{10} / (c_{10} + c_{01})$, which sits at the bottom of the curve whatever the base rate or the classifier's quality. Drag the threshold line, or change the costs and watch $p^*$ move."
      controls={
        <>
          <NumberField
            label="false-positive cost $c_{10}$"
            value={state.fp}
            onChange={(v) => set({ fp: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="false-negative cost $c_{01}$"
            value={state.fn}
            onChange={(v) => set({ fn: v })}
            min={1}
            max={200}
            step={1}
            integer
          />
          <NumberField
            label="base rate $P(j = 1)$"
            value={state.base}
            onChange={(v) => set({ base: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="class separation"
            value={state.separation}
            onChange={(v) => set({ separation: v })}
            min={0.5}
            max={5}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'p*', value: formatNumber(pStar) },
        { label: 'cost at threshold', value: formatNumber(at.cost) },
        { label: 'cost at p*', value: formatNumber(atStar.cost) },
        { label: 'cost at 0.5', value: formatNumber(atHalf.cost) },
        { label: 'TP, FP, FN, TN', value: `${at.tp}, ${at.fp}, ${at.fn}, ${at.tn}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={state.threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.001}
            max={0.999}
            step={0.001}
            label="threshold"
          />
        }
      />
    </FigureFrame>
  )
}
