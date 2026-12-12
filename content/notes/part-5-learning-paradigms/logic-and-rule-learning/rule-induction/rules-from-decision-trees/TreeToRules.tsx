import { type ReactNode, useCallback, useEffect, useMemo } from 'react'
import { cartesian, contours, type Curve, heatmap, lines, type PointSet, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  type ReadoutItem,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { treeRuleSet } from 'omai-engine/rules'
import { toFlat } from 'omai-engine/tensor'
import { decisionTreeClassifier } from 'omai-engine/trees'
import { c45Rules, type TreeRulesStep } from '../_shared/c45-rules'
import { applyClassRules, type ClassRule, ruleText } from '../_shared/rule-conditions'
import { asGrid, boxSegments, intervalsOf, moonRows, MOONS_X, MOONS_Y, predictionGrid } from '../_shared/rule-figures'

const NX = 61
const NY = 41
const GRID = predictionGrid(MOONS_X, MOONS_Y, NX, NY)

const KIND: Record<TreeRulesStep['kind'], string> = {
  paths: 'one rule per leaf',
  generalise: 'delete a condition (pessimistic error does not rise)',
  merge: 'merge duplicate rules',
  select: "keep the subset of a class's rules with the shortest description",
  order: 'order the classes by false positives; add the default',
}

const accuracy = (pred: ArrayLike<number>, y: number[]) =>
  y.reduce((a, v, i) => a + (pred[i] === v ? 1 : 0), 0) / y.length

/** Readouts in titled groups, drawn under the charts. */
function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex w-full flex-col gap-3">
      {groups.map((g, k) => (
        <div key={k} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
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

/** C4.5rules on two moons: a tree's leaves become rules, which are generalised, selected and ordered, stepped. */
export function TreeToRules() {
  const tokens = useTokens()
  const { values, set } = useParams({ depth: 9, cf: 0.25, noise: 0.3, seed: 15 })
  const { depth, cf, noise, seed } = values

  const train = useMemo(() => moonRows(`c45-${seed}`, 300, noise), [seed, noise])
  const test = useMemo(() => moonRows(`c45-test-${seed}`, 2000, noise), [seed, noise])
  const tree = useMemo(
    () => decisionTreeClassifier({ maxDepth: depth, criterion: 'entropy' }).fit({ x: train.rows, y: train.y }),
    [train, depth],
  )
  // One rule per leaf (omai's literals as interval conditions), predicting the leaf's majority class.
  const paths: ClassRule[] = useMemo(
    () =>
      treeRuleSet(tree.params).rules.map((r) => ({
        conditions: intervalsOf(r.literals),
        label: r.counts[1] > r.counts[0] ? 1 : 0,
      })),
    [tree],
  )
  const result = useMemo(() => c45Rules(train.rows, train.y, paths, { cf }), [train, paths, cf])
  const scores = useMemo(() => {
    const treeLabels = (rows: number[][]) => {
      if (!tree.predictProba) throw new Error('the decision tree classifier has no class probabilities')
      const p = toFlat(tree.predictProba(rows))
      return rows.map((_, i) => (p[2 * i + 1] > p[2 * i] ? 1 : 0))
    }
    return {
      treeTrain: accuracy(treeLabels(train.rows), train.y),
      treeTest: accuracy(treeLabels(test.rows), test.y),
      rulesTrain: accuracy(applyClassRules(result.rules, result.defaultLabel, train.rows), train.y),
      rulesTest: accuracy(applyClassRules(result.rules, result.defaultLabel, test.rows), test.y),
    }
  }, [tree, result, train, test])
  const field = useMemo(() => asGrid(applyClassRules(result.rules, result.defaultLabel, GRID.rows), NX, NY), [result])

  const settings = `${depth}/${cf}/${noise}/${seed}`
  const steps = result.trace
  const playback = usePlayback(Math.max(1, steps.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [settings, pause, seek])
  const at = Math.min(playback.frame, steps.length - 1)
  const s = steps[at]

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
      if (!s) return cartesian([], { figure: fig })
      const rules = s.rules
      const focus = s.kind === 'generalise' ? s.index : -1
      const boxes = (label: number) =>
        rules.flatMap((r, k) => (r.label === label && k !== focus ? boxSegments(r.conditions, MOONS_X, MOONS_Y) : []))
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
      const b0 = boxes(0)
      const b1 = boxes(1)
      const curves: Curve[] = [
        ...(b0.length > 0 ? [{ name: 'rules for class 0', ...segmentCurve(b0), colour: tokens.tab0, width: 1.2 }] : []),
        ...(b1.length > 0 ? [{ name: 'rules for class 1', ...segmentCurve(b1), colour: tokens.tab1, width: 1.2 }] : []),
        ...(focus >= 0
          ? [
              {
                name: 'rule being generalised',
                ...segmentCurve(boxSegments(rules[focus].conditions, MOONS_X, MOONS_Y)),
                colour: tokens.fg,
                width: 2.5,
              },
            ]
          : []),
      ]
      return cartesian(
        [
          ...(s.kind === 'order' ? surface : []),
          ...(sets.length > 0 ? [points(sets)] : []),
          ...(curves.length > 0 ? [lines(curves)] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: MOONS_X },
          y: { label: 'x₂', limits: MOONS_Y },
        },
      )
    },
    [s, train, surface, tokens],
  )

  if (!s) return null
  const rules = s.rules
  const conditions = rules.reduce((a, r) => a + r.conditions.length, 0)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From a tree to a rule set"
      caption="C4.5rules on 300 noisy two-moons points. Step 0 shows one rule per leaf of an entropy tree of the chosen depth, as boxes coloured by the class they predict. Each later step deletes one condition from one rule (ink box) when the rule's pessimistic error, the upper end of a one-sided binomial confidence interval at level CF, does not rise, so boxes grow and start to overlap; then duplicates merge, each class keeps the subset of its rules with the shortest description, and the classes are ordered. The shading at the last step is the finished rule list. A deep tree's 30 or so leaves shrink to about a dozen short rules, and on 2000 fresh points the rules usually match or beat the tree; for a shallow tree, which has little to remove, they are often slightly worse. A smaller CF is more pessimistic and deletes more conditions."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="tree depth"
              value={depth}
              onChange={(v) => set({ depth: v })}
              min={1}
              max={12}
              integer
              ladder={[3, 6, 9]}
            />
            <NumberField
              label="confidence level CF"
              value={cf}
              onChange={(v) => set({ cf: v })}
              min={0.01}
              max={0.5}
              step={0.01}
              ladder={[0.1, 0.25, 0.4]}
            />
            <NumberField
              label="moons noise"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.5}
              step={0.01}
            />
            <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          </div>
          <Player controller={playback} stamp={(k) => `step ${k} of ${steps.length - 1}`} />
        </div>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <div className="mx-auto w-full max-w-[480px]">
          <ResponsiveChart aspect={1.45} build={build} />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: 'step',
              items: [
                { label: 'step', value: KIND[s.kind] },
                ...(s.kind === 'generalise'
                  ? [
                      { label: 'deleted', value: ruleText([s.deletion.dropped]) },
                      {
                        label: 'covered N, errors E, pessimistic U',
                        value: `${s.deletion.before.N}, ${s.deletion.before.E}, ${formatNumber(s.deletion.before.U)} → ${s.deletion.after.N}, ${s.deletion.after.E}, ${formatNumber(s.deletion.after.U)}`,
                      },
                    ]
                  : []),
                ...(s.kind === 'select'
                  ? [
                      {
                        label: `class ${s.label}`,
                        value: `keeps ${s.kept.length}, drops ${s.dropped.length}, ${formatNumber(s.bits)} bits`,
                      },
                    ]
                  : []),
                ...(s.kind === 'order' ? [{ label: 'default class', value: s.defaultLabel }] : []),
                { label: 'rules, conditions', value: `${rules.length}, ${conditions}` },
              ],
            },
            {
              title: 'accuracy',
              items: [
                {
                  label: 'tree (train, test)',
                  value: `${formatNumber(scores.treeTrain)}, ${formatNumber(scores.treeTest)}`,
                },
                {
                  label: 'final rules (train, test)',
                  value: `${formatNumber(scores.rulesTrain)}, ${formatNumber(scores.rulesTest)}`,
                },
                { label: 'leaves → final rules', value: `${paths.length} → ${result.rules.length}` },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
