import { useCallback, useMemo } from 'react'
import { cartesian, contours, type Curve, heatmap, type Layer, lines, type PointSet, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { nearestIndex, ReadoutGroups, useLastResult } from '../_shared/figure-helpers'
import { asGrid, boxCentre, boxSegments, boxText, MOONS_X, MOONS_Y, segmentCurve } from '../_shared/rule-boxes'
import type { HarvestInput, HarvestResult } from './harvest.stage'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')

/**
 * Rules from a random forest on two moons: the forest's class-1 probability with the rules of the summarised list at
 * the chosen coverage threshold, and the list's fidelity, accuracy and size against the threshold.
 */
export function ForestRuleList() {
  const t = useTokens()
  const { values, set } = useParams({
    threshold: 0.05,
    trees: 100,
    depth: 5,
    maxLength: 3,
    decay: 0.05,
    noise: 0.3,
    seed: 1,
  })
  const { threshold, trees, depth, maxLength, decay, noise, seed } = values

  const stages = useMemo(() => {
    const input: HarvestInput = { trees, depth, maxLength, decay, noise, seed }
    return [
      contentStage<undefined, HarvestResult>({
        name: 'harvesting rules from the forest',
        module: 'rule-extraction-from-tree-ensembles/harvest',
        fn: 'harvestForest',
        input: () => input,
      }),
    ]
  }, [trees, depth, maxLength, decay, noise, seed])
  const job = useJob<HarvestResult>({ stages, inputs: [trees, depth, maxLength, decay, noise, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const lists = result ? result.lists : []
  const k =
    lists.length > 0
      ? nearestIndex(
          lists.map((l) => l.threshold),
          threshold,
        )
      : -1
  const list = k >= 0 ? lists[k] : undefined
  const thresholds = lists.map((l) => l.threshold)
  const maxThreshold = thresholds.length > 0 ? thresholds[thresholds.length - 1] : 0.3

  const field = useMemo(() => (result ? asGrid(result.prob, result.gx.length, result.gy.length) : null), [result])

  const buildMap = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (result && field) {
        layers.push(
          heatmap(field, {
            x: result.gx,
            y: result.gy,
            ramp: [t.tab0, t.tab1],
            range: [0, 1],
            colourBar: false,
            opacity: stale ? 0.15 : 0.3,
          }),
          contours(field, { x: result.gx, y: result.gy, levels: [0.5], colour: t.fg, labels: false, width: 1 }),
        )
      }
      const sets: PointSet[] = []
      if (result) {
        for (const c of [0, 1]) {
          const idx = result.train.y.flatMap((v, i) => (v === c ? [i] : []))
          if (idx.length > 0)
            sets.push({
              name: `class ${c}`,
              x: idx.map((i) => result.train.x[i][0]),
              y: idx.map((i) => result.train.x[i][1]),
              colour: c === 1 ? t.tab1 : t.tab0,
              size: 4,
              opacity: 0.6,
            })
        }
      }
      const curves: Curve[] = []
      if (list) {
        for (const c of [0, 1]) {
          const segs = list.rules.filter((r) => r.label === c).flatMap((r) => boxSegments(r, MOONS_X, MOONS_Y))
          if (segs.length > 0)
            curves.push({
              name: `rules for class ${c}`,
              ...segmentCurve(segs),
              colour: c === 1 ? t.tab1 : t.tab0,
              width: 1.8,
            })
        }
        const visible = list.rules.flatMap((r, i) =>
          boxSegments(r, MOONS_X, MOONS_Y).length > 0 ? [{ c: boxCentre(r, MOONS_X, MOONS_Y), i }] : [],
        )
        if (visible.length > 0)
          sets.push({
            name: 'rule number',
            x: visible.map((v) => v.c[0]),
            y: visible.map((v) => v.c[1]),
            symbol: 'none',
            labels: visible.map((v) => String(v.i + 1)),
            labelPosition: 'inside',
            labelColour: t.fg,
            labelWeight: 'bold',
          })
      }
      if (sets.length > 0) layers.push(points(sets))
      if (curves.length > 0) layers.push(lines(curves))
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: MOONS_X },
        y: { label: 'x₂', limits: MOONS_Y },
      })
    },
    [result, field, list, stale, t],
  )

  const buildScores = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { name: 'fidelity to the forest', x: thresholds, y: lists.map((l) => l.fidelity), colour: t.tab2, width: 2 },
        { name: 'accuracy', x: thresholds, y: lists.map((l) => l.accuracy), colour: t.tab3, width: 2 },
        ...(result
          ? [
              {
                name: 'accuracy of the forest',
                x: [0, maxThreshold],
                y: [result.forestAccuracy, result.forestAccuracy],
                colour: t.fg,
                dash: 'dashed' as const,
              },
            ]
          : []),
      ]
      const low = Math.min(0.8, ...lists.map((l) => Math.min(l.fidelity, l.accuracy)))
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'minimum coverage of a rule among the rows left', limits: [0, maxThreshold] },
        y: { label: 'share of held-out points', limits: [Math.floor(low * 20) / 20, 1] },
      })
    },
    [lists, thresholds, maxThreshold, result, t],
  )

  const buildSize = useCallback(
    (fig: Figure) => {
      const top = Math.max(4, ...lists.map((l) => l.conditions))
      return cartesian(
        [
          lines([
            {
              name: 'rules (without the default)',
              x: thresholds,
              y: lists.map((l) => l.rules.length),
              colour: t.tab0,
              width: 2,
              step: 'end',
            },
            {
              name: 'conditions',
              x: thresholds,
              y: lists.map((l) => l.conditions),
              colour: t.tab6,
              width: 2,
              step: 'end',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'minimum coverage of a rule among the rows left', limits: [0, maxThreshold] },
          y: { label: 'count', limits: [0, top + 1] },
        },
      )
    },
    [lists, thresholds, maxThreshold, t],
  )

  const overlay = list ? (
    <DraggableLine
      axis="x"
      value={list.threshold}
      onChange={(x) => set({ threshold: thresholds[nearestIndex(thresholds, x)] })}
      min={0}
      max={maxThreshold}
      label="threshold"
    />
  ) : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A short rule list from a random forest"
      caption={`A random forest is fitted to 300 noisy two-moons points; its probability of class 1 shades the map and its decision boundary is the ink curve. Every node of every tree down to the chosen depth gives a condition. Each condition takes the majority class of the forest's own predictions on the training rows it covers, and its error is the share of those rows the forest predicts otherwise. Leave-one-out pruning drops a literal when the error rises by less than the decay threshold (relative to the error before), duplicates are merged, and the conditions are summarised into an ordered list: the rule with the smallest error on the rows not yet covered goes next (ties to the larger cover, then the shorter rule) until the default class is as good. A rule may enter only if it covers at least the threshold's share of all rows among those still uncovered. The map shows the list's rules as numbered boxes in the colour of their class; earlier rules take precedence where boxes overlap. Right: fidelity to the forest and accuracy on 2000 held-out points, and the list's size, against the threshold. Drag a vertical line, or type a threshold.${stale ? ` (Computing: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="coverage threshold"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0}
            max={0.3}
            step={0.005}
            ladder={[0, 0.05, 0.1]}
          />
          <NumberField
            label="trees"
            value={trees}
            onChange={(v) => set({ trees: v })}
            min={5}
            max={300}
            integer
            ladder={[20, 100, 200]}
          />
          <NumberField
            label="tree depth"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={2}
            max={10}
            integer
            ladder={[3, 5, 8]}
          />
          <NumberField
            label="harvest depth"
            value={maxLength}
            onChange={(v) => set({ maxLength: v })}
            min={1}
            max={6}
            integer
            ladder={[2, 3, 4]}
          />
          <NumberField
            label="pruning decay"
            value={decay}
            onChange={(v) => set({ decay: v })}
            min={0}
            max={2}
            step={0.01}
            ladder={[0, 0.05, 0.5]}
          />
          <NumberField
            label="moons noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={0.5}
            step={0.01}
            ladder={[0.2, 0.3, 0.4]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={1.45} build={buildMap} />
          <div className="flex min-w-0 flex-col gap-2">
            <ResponsiveChart className="min-w-0" aspect={720 / 330} build={buildScores} overlay={overlay} />
            <ResponsiveChart className="min-w-0" aspect={720 / 330} build={buildSize} overlay={overlay} />
          </div>
        </div>
        <ReadoutGroups
          groups={[
            {
              title: 'forest and harvest',
              items: [
                { label: 'nodes in the forest', value: result ? String(result.nodes) : '—' },
                { label: 'conditions harvested', value: result ? String(result.harvested) : '—' },
                { label: 'distinct after pruning', value: result ? String(result.distinct) : '—' },
                { label: 'accuracy of the forest', value: fmt(result?.forestAccuracy) },
              ],
            },
            {
              title: list
                ? `list at threshold ${list.threshold}: fidelity ${fmt(list.fidelity)}, accuracy ${fmt(list.accuracy)}`
                : 'list',
              items: list
                ? [
                    ...list.rules.map((r, i) => ({
                      label: `${i + 1}. ${i === 0 ? 'if' : 'else if'} ${boxText(r)}`,
                      value: `class ${r.label}; captures ${Math.round(100 * r.captured)}%, error ${formatNumber(r.error, { digits: 2 })}`,
                    })),
                    { label: `${list.rules.length + 1}. else`, value: `class ${list.defaultLabel}` },
                  ]
                : [],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
