import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { agreementStudy } from '../_shared/lf-simulation'

export function AgreementIdentity() {
  const t = useTokens()
  const { values, set } = useParams({ functions: 5, duplicates: 0, minAccuracy: 0.6, maxAccuracy: 0.9, seed: 1 })
  const { functions, duplicates, minAccuracy, maxAccuracy, seed } = values
  const lowAccuracy = Math.min(minAccuracy, maxAccuracy)

  const r = useMemo(
    () => agreementStudy({ functions, duplicates, minAccuracy: lowAccuracy, maxAccuracy, seed }),
    [functions, duplicates, lowAccuracy, maxAccuracy, seed],
  )

  const buildMoments = useCallback(
    (fig: Figure) => {
      const independent = r.pairs.filter((p) => !p.copy)
      const copies = r.pairs.filter((p) => p.copy)
      const top = Math.max(0.1, ...r.pairs.flatMap((p) => [p.predicted, p.observed])) + 0.03
      const lo = Math.min(0, ...r.pairs.flatMap((p) => [p.predicted, p.observed])) - 0.03
      const sets = [
        {
          name: 'pair of independent functions',
          x: independent.map((p) => p.predicted),
          y: independent.map((p) => p.observed),
          colour: t.tab0,
          size: 7,
        },
        {
          name: 'pair of copies',
          x: copies.map((p) => p.predicted),
          y: copies.map((p) => p.observed),
          colour: t.fg,
          size: 9,
          symbol: 'diamond' as const,
        },
      ].filter((s) => s.x.length > 0)
      return cartesian(
        [
          lines([
            { name: 'observed = predicted', x: [lo, top], y: [lo, top], colour: t.muted, width: 1, dash: 'dashed' },
          ]),
          points(sets),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'predicted $a_i a_j$ from true accuracy and coverage', limits: [lo, top] },
          y: { label: 'observed mean of $\\lambda_i \\lambda_j$', limits: [lo, top] },
        },
      )
    },
    [r, t],
  )

  const buildAccuracies = useCallback(
    (fig: Figure) => {
      const index = r.accuracy.map((_, j) => j + 1)
      return cartesian(
        [
          points([
            { name: 'true accuracy', x: index, y: r.accuracy, colour: t.fg, symbol: 'diamond', size: 9 },
            { name: 'label model estimate', x: index, y: r.estimated, colour: t.tab2, size: 7 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'labelling function (copies last)', limits: [0.5, index.length + 0.5], ticks: { interval: 1 } },
          y: { label: 'accuracy when voting', limits: [0.45, 1] },
        },
      )
    },
    [r, t],
  )

  const f = (v: number) => formatNumber(Number(v.toFixed(3)))
  const worst = r.pairs.reduce((s, p) => Math.max(s, Math.abs(p.observed - p.predicted)), 0)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Agreements reveal accuracies, until two functions copy each other"
      caption="Two thousand balanced binary items labelled by the engine's labellingFunctions generator: each function votes with a coverage drawn uniformly from 0.2 to 0.8 and, when it votes, is right with an accuracy drawn uniformly from the chosen range; copies repeat the first function's votes. Left: for every pair of functions, the observed mean of $\lambda_i \lambda_j$ (votes on the $\pm 1$ scale, abstentions 0) against the product $a_i a_j$ that conditional independence predicts, with $a_i = \beta_i(2\alpha_i - 1)$ from the true coverage $\beta_i$ and accuracy $\alpha_i$. Independent pairs (blue) sit on the dashed diagonal up to sampling noise. Pairs of copies (ink diamonds) agree far more than the product predicts. Right: the label model's accuracy estimates (green), fitted to the agreements alone, against the truth (ink diamonds). With copies present it rates the copied function near-perfect, and its labels fall back towards majority vote."
      controls={
        <>
          <NumberField
            label="labelling functions"
            value={functions}
            onChange={(v) => set({ functions: v })}
            min={3}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="copies of function 1"
            value={duplicates}
            onChange={(v) => set({ duplicates: v })}
            min={0}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="lowest accuracy"
            value={minAccuracy}
            onChange={(v) => set({ minAccuracy: v })}
            min={0.5}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="highest accuracy"
            value={maxAccuracy}
            onChange={(v) => set({ maxAccuracy: v })}
            min={0.55}
            max={0.99}
            step={0.01}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={50} step={1} integer />
        </>
      }
      readouts={[
        { label: 'majority vote', value: f(r.majority) },
        { label: 'label model', value: f(r.labelModel) },
        { label: 'exact posterior (true model)', value: f(r.posterior) },
        { label: 'largest |observed − predicted|', value: f(worst) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildMoments} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildAccuracies} />
      </div>
    </FigureFrame>
  )
}
