import { useCallback, useMemo } from 'react'
import { cartesian, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { associationRules, fpGrowth } from 'omai-engine/patterns'
import { ITEMS, simulateBaskets } from '../_shared/baskets'

/** The floor support every rule is mined at; the thresholds on the chart filter above it. */
const FLOOR = 0.005
const COFFEE = ITEMS.indexOf('coffee')
const BAG = ITEMS.indexOf('carrier bag')

/** Every rule mined from simulated baskets, placed by support and confidence and coloured by the three filters. */
export function RuleSpace() {
  const t = useTokens()
  const { values: state, set } = useParams({
    baskets: 1000,
    seed: 7,
    minSupport: 0.05,
    minConfidence: 0.6,
    minLift: 1.2,
  })
  const { baskets, seed, minSupport, minConfidence, minLift } = state

  const rules = useMemo(() => {
    const tx = simulateBaskets(baskets, seed)
    return associationRules(fpGrowth(tx, { minSupport: FLOOR, maxLength: 3 }), tx.length, {
      metric: 'support',
      minThreshold: 0,
    })
  }, [baskets, seed])

  const view = useMemo(() => {
    const kept: number[] = []
    const liftFails: number[] = []
    const below: number[] = []
    let bagFails = 0
    rules.forEach((r, i) => {
      if (r.support < minSupport || r.confidence < minConfidence) below.push(i)
      else if (r.lift < minLift) {
        liftFails.push(i)
        if (r.consequent.length === 1 && r.consequent[0] === BAG) bagFails++
      } else kept.push(i)
    })
    const coffee = rules.find(
      (r) =>
        r.antecedent.length === 1 && r.antecedent[0] === COFFEE && r.consequent.length === 1 && r.consequent[0] === BAG,
    )
    return { kept, liftFails, below, bagFails, coffee }
  }, [rules, minSupport, minConfidence, minLift])

  const build = useCallback(
    (fig: Figure) => {
      const groups: [string, number[], string, number][] = [
        ['below a threshold', view.below, t.muted, 5],
        [`passes support and confidence, lift < ${formatNumber(minLift)}`, view.liftFails, t.tab1, 7],
        ['passes all three', view.kept, t.tab0, 7],
      ]
      const sets: PointSet[] = groups
        .filter(([, idx]) => idx.length > 0)
        .map(([name, idx, colour, size]) => ({
          name,
          x: idx.map((i) => rules[i].support),
          y: idx.map((i) => rules[i].confidence),
          colour,
          size,
        }))
      const coffee = view.coffee
      return cartesian(
        [
          points(sets),
          ...(coffee
            ? [
                points([
                  {
                    name: 'coffee ⇒ carrier bag',
                    x: [coffee.support],
                    y: [coffee.confidence],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 11,
                    labels: ['coffee ⇒ bag'],
                    labelOffset: [6, 0],
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'support', limits: [0, 0.4] },
          // Headroom above confidence 1 holds the support handle and its label clear of the rules.
          y: { label: 'confidence', limits: [0, 1.3], format: (v) => (v > 1 ? '' : formatNumber(v)) },
        },
      )
    },
    [rules, view, minLift, t],
  )

  const coffee = view.coffee
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Support, confidence and lift on mined rules"
      caption={`Every rule with at most three items that FP-growth (omai-engine's fpGrowth and associationRules) finds in simulated baskets at a support of at least 0.5%. The simulator plants three positive associations (bread and butter, pasta and pasta sauce, cereal and milk), a pair of substitutes (cola and lemonade), and a carrier bag that 90% of baskets contain independently of everything else. Drag the dashed lines to set the minimum support and the minimum confidence. Most rules that pass both thresholds at the defaults have the carrier bag as their consequent: their confidence is near 0.9 only because the bag is everywhere, and the lift filter removes them.`}
      controls={
        <>
          <NumberField
            label="baskets"
            value={baskets}
            onChange={(v) => set({ baskets: v })}
            min={100}
            max={5000}
            integer
            ladder={[200, 500, 1000, 2000, 5000]}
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
          <NumberField
            label="minimum support"
            value={minSupport}
            onChange={(v) => set({ minSupport: v })}
            min={0.01}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="minimum confidence"
            value={minConfidence}
            onChange={(v) => set({ minConfidence: v })}
            min={0.1}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="minimum lift"
            value={minLift}
            onChange={(v) => set({ minLift: v })}
            min={0.5}
            max={4}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'rules mined', value: String(rules.length) },
        { label: 'pass support and confidence', value: String(view.kept.length + view.liftFails.length) },
        { label: 'of which removed by lift', value: `${view.liftFails.length} (${view.bagFails} with ⇒ carrier bag)` },
        {
          label: 'coffee ⇒ carrier bag',
          value: coffee
            ? `confidence ${formatNumber(coffee.confidence, { digits: 3 })}, lift ${formatNumber(coffee.lift, { digits: 3 })}`
            : 'not mined',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={minSupport}
              onChange={(v) => set({ minSupport: v })}
              min={0.01}
              max={0.3}
              step={0.01}
              label="min support"
            />
            <DraggableLine
              colour={t.tab2}
              axis="y"
              value={minConfidence}
              onChange={(v) => set({ minConfidence: v })}
              min={0.1}
              max={0.95}
              step={0.05}
              label="min confidence"
            />
          </>
        }
      />
    </FigureFrame>
  )
}
