import { useCallback, useMemo, useState } from 'react'
import { ArrowDown, ArrowUp, RotateCcw } from 'lucide-react'
import { cartesian, contours, type Curve, heatmap, lines, type PointSet, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useOverlay,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { argmaxOf, coverageOf, fitCovering, predictCounts, type RuleModel } from 'omai-engine/rules'
import {
  asGrid,
  boxSegments,
  intervalsOf,
  intervalText,
  moonRows,
  MOONS_X,
  MOONS_Y,
  predictionGrid,
} from '../_shared/rule-figures'

const NX = 61
const NY = 41
const GRID = predictionGrid(MOONS_X, MOONS_Y, NX, NY)
const GRID_DATA = Float64Array.from(GRID.rows.flat())

type Mode = 'list' | 'vote'

/**
 * The class of each row: the first rule that fires (a list), or the largest sum of the class counts of the rules that
 * fire (a set voting); the default when none fires.
 */
function predictLabels(model: RuleModel, data: Float64Array, mode: Mode): number[] {
  const counts = predictCounts(mode === 'list' ? model : { ...model, kind: 'set' }, data)
  const k = model.classes.length
  return Array.from(
    { length: counts.length / k },
    (_, i) => model.classes[argmaxOf(counts.subarray(i * k, (i + 1) * k))],
  )
}

/** Box edges as one curve, each segment ended by a NaN break. */
function segmentCurve(segs: readonly { from: readonly [number, number]; to: readonly [number, number] }[]) {
  const x: number[] = []
  const y: number[] = []
  for (const s of segs) {
    x.push(s.from[0], s.to[0], Number.NaN)
    y.push(s.from[1], s.to[1], Number.NaN)
  }
  return { x, y }
}

/** A click on the chart, reported in data coordinates. */
function ClickToSelect({ onSelect }: { onSelect: (p: [number, number]) => void }) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      cursor="pointer"
      onPointerDown={(e) => {
        const [x, y] = dataOf(e)
        onSelect([x, y])
      }}
    />
  )
}

const MODES = [
  { value: 'list', label: 'decision list (first match)' },
  { value: 'vote', label: 'unordered set (covered counts vote)' },
] as const

/**
 * A decision list learned on two moons, its rules reorderable: the regions, the accuracy and the conflicts under
 * first-match and under voting.
 */
export function DecisionListOrder() {
  const tokens = useTokens()
  const { values, set } = useParams({ noise: 0.2, rules: 6, seed: 1, mode: 'list' as Mode })
  const { noise, rules: maxRules, seed, mode } = values

  const train = useMemo(() => {
    const m = moonRows(`dl-${seed}`, 300, noise)
    return { ...m, data: Float64Array.from(m.rows.flat()) }
  }, [seed, noise])
  const test = useMemo(() => {
    const m = moonRows(`dl-test-${seed}`, 2000, noise)
    return { ...m, data: Float64Array.from(m.rows.flat()) }
  }, [seed, noise])
  // Ordered CN2 by the Laplace estimate: beam 3, at most two thresholds (7 cuts per feature), five rows per rule, and
  // every rule kept (no significance test).
  const learned = useMemo(
    () =>
      fitCovering(
        { x: train.rows, y: train.y },
        {
          mode: 'ordered',
          heuristic: 'laplace',
          beamWidth: 3,
          maxLength: 2,
          minCovered: 5,
          maxRules,
          alpha: 1,
          maxThresholds: 7,
        },
      ),
    [train, maxRules],
  )

  // The order of the rules, kept with the learned list it belongs to so a new list starts in learned order.
  const key = `${seed}/${noise}/${maxRules}`
  const [order, setOrder] = useState<{ key: string; perm: number[]; selected: number }>({ key, perm: [], selected: 0 })
  const perm =
    order.key === key && order.perm.length === learned.rules.length ? order.perm : learned.rules.map((_, i) => i)
  const selected = order.key === key ? Math.min(order.selected, Math.max(0, perm.length - 1)) : 0
  const current: RuleModel = useMemo(() => ({ ...learned, rules: perm.map((i) => learned.rules[i]) }), [learned, perm])

  const evaluate = (data: Float64Array, y: number[], r: RuleModel) => {
    const p = predictLabels(r, data, mode)
    return p.reduce((a, v, i) => a + (v === y[i] ? 1 : 0), 0) / y.length
  }
  const field = useMemo(() => asGrid(predictLabels(current, GRID_DATA, mode), NX, NY), [current, mode])
  const stats = useMemo(() => {
    const masks = current.rules.map((r) => coverageOf(r.literals, train.data, 2))
    let conflicts = 0
    let uncovered = 0
    for (let i = 0; i < train.rows.length; i++) {
      const labels = new Set(current.rules.filter((_, k) => masks[k][i]).map((r) => r.label))
      if (labels.size === 0) uncovered++
      if (labels.size > 1) conflicts++
    }
    return {
      train: evaluate(train.data, train.y, current),
      test: evaluate(test.data, test.y, current),
      learnedTest: evaluate(test.data, test.y, learned),
      conflicts: conflicts / train.rows.length,
      uncovered: uncovered / train.rows.length,
    }
  }, [current, learned, train, test, mode]) // eslint-disable-line react-hooks/exhaustive-deps

  const move = (k: number, by: number) => {
    const j = k + by
    if (j < 0 || j >= perm.length) return
    const next = perm.slice()
    ;[next[k], next[j]] = [next[j], next[k]]
    setOrder({ key, perm: next, selected: j })
  }
  const select = (p: [number, number]) => {
    const k = current.rules.findIndex((r) => coverageOf(r.literals, Float64Array.of(p[0], p[1]), 2)[0] === 1)
    if (k >= 0) setOrder({ key, perm, selected: k })
  }

  const chosen = current.rules[selected]
  const defaultLabel = current.classes[argmaxOf(current.defaultCounts)]

  const surface = useMemo(
    () => [
      heatmap(field, {
        x: GRID.gx,
        y: GRID.gy,
        smooth: 'cells',
        ramp: [tokens.tab0, tokens.tab1],
        range: [0, 1],
        colourBar: false,
        opacity: 0.3,
      }),
      contours(field, { x: GRID.gx, y: GRID.gy, levels: [0.5], colour: tokens.fg, labels: false, width: 1 }),
    ],
    [field, tokens],
  )
  const build = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = [0, 1].flatMap((c) => {
        const sel = train.y.map((_, i) => i).filter((i) => train.y[i] === c)
        return sel.length === 0
          ? []
          : [
              {
                name: `class ${c}`,
                x: sel.map((i) => train.x1[i]),
                y: sel.map((i) => train.x2[i]),
                colour: c === 1 ? tokens.tab1 : tokens.tab0,
                size: 5,
              },
            ]
      })
      const boxes: Curve[] = []
      if (current.rules.length > 1)
        boxes.push({
          name: 'other rules',
          ...segmentCurve(
            current.rules.flatMap((r, k) =>
              k === selected ? [] : boxSegments(intervalsOf(r.literals), MOONS_X, MOONS_Y),
            ),
          ),
          colour: tokens.muted,
          width: 1,
        })
      if (chosen)
        boxes.push({
          name: 'selected rule',
          ...segmentCurve(boxSegments(intervalsOf(chosen.literals), MOONS_X, MOONS_Y)),
          colour: tokens.fg,
          width: 2.5,
        })
      return cartesian(
        [...surface, ...(sets.length > 0 ? [points(sets)] : []), ...(boxes.length > 0 ? [lines(boxes)] : [])],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: MOONS_X },
          y: { label: 'x₂', limits: MOONS_Y },
        },
      )
    },
    [surface, train, current, selected, chosen, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reordering a decision list"
      caption="A decision list learned by sequential covering on 300 two-moons points: each rule is a box of at most two thresholds, learned on the points the rules above it left uncovered, and the last line predicts the majority class of what is left. The shading is the predicted class; the ink box is the selected rule, the grey boxes the others. Click the plot to select the rule that fires there, and move it with the arrows. Moving a later rule up lets it capture points an earlier rule handled, and test accuracy (2000 fresh points) usually drops, because each rule was chosen for the points that reached it. As an unordered set, every covering rule adds the class counts it covered when it was learned (shown after each rule) and the largest total wins, so order no longer matters, but overlapping rules with different classes have to be reconciled by the vote."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="moons noise"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.45}
              step={0.01}
            />
            <NumberField
              label="rules learned"
              value={maxRules}
              onChange={(v) => set({ rules: v })}
              min={1}
              max={12}
              integer
              ladder={[3, 6, 9]}
            />
            <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
            <Select label="how rules combine" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          </div>
          <div className="flex w-full flex-col gap-1 text-sm">
            {current.rules.map((r, k) => (
              <div
                key={`${perm[k]}`}
                className={`flex items-center gap-2 rounded px-1 ${k === selected ? 'bg-muted' : ''}`}
              >
                <span className="w-6 text-right text-muted-foreground tabular-nums">{k + 1}.</span>
                <button
                  type="button"
                  className="flex-1 truncate text-left font-mono text-xs"
                  onClick={() => setOrder({ key, perm, selected: k })}
                >
                  {mode === 'list' ? (k === 0 ? 'if ' : 'else if ') : 'if '}
                  {intervalText(intervalsOf(r.literals))} then class {current.classes[r.label]} ({r.counts.join(' : ')})
                </button>
                <Button
                  size="icon"
                  variant="ghost"
                  aria-label="Move rule up"
                  disabled={k === 0}
                  onClick={() => move(k, -1)}
                >
                  <ArrowUp />
                </Button>
                <Button
                  size="icon"
                  variant="ghost"
                  aria-label="Move rule down"
                  disabled={k === current.rules.length - 1}
                  onClick={() => move(k, 1)}
                >
                  <ArrowDown />
                </Button>
              </div>
            ))}
            <div className="flex items-center gap-2 px-1">
              <span className="w-6" />
              <span className="flex-1 font-mono text-xs">
                {mode === 'list' ? 'else' : 'no rule covers'} class {defaultLabel}
              </span>
              <Button
                size="sm"
                variant="outline"
                aria-label="Restore the learned order"
                onClick={() => setOrder({ key, perm: learned.rules.map((_, i) => i), selected: 0 })}
              >
                <RotateCcw /> learned order
              </Button>
            </div>
          </div>
        </div>
      }
      readouts={[
        { label: 'training accuracy', value: formatNumber(stats.train) },
        { label: 'test accuracy', value: formatNumber(stats.test) },
        { label: 'test accuracy, learned order', value: formatNumber(stats.learnedTest) },
        { label: 'points covered by rules of both classes', value: formatNumber(stats.conflicts) },
        { label: 'points no rule covers', value: formatNumber(stats.uncovered) },
      ]}
    >
      <div className="mx-auto w-full max-w-[480px]">
        <ResponsiveChart aspect={1.45} build={build} overlay={<ClickToSelect onSelect={select} />} />
      </div>
    </FigureFrame>
  )
}
