import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, type PointSet, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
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
import { cbaBuild, cbaPredict, classAssociationRules, cmarBuild, cmarPredict } from '../_shared/associative'
import { mineAntecedents, nominalConditions, ruleText } from '../_shared/rule-conditions'
import { titanicRows, TITANIC_LEVELS, TITANIC_NAMES } from '../_shared/rule-figures'

const OUTCOME = ['died', 'survived']
/** The fewest training errors any classifier of class, sex and age makes on the Titanic table. */
const FLOOR = 461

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

/** A y range that only grows (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** CBA on the Titanic data: mined class association rules, ranked, then selected by database coverage. */
export function CbaBuilder() {
  const tokens = useTokens()
  const { values, set } = useParams({ minSupport: 0.01, minConfidence: 0.5, maxLength: 3 })
  const { minSupport, minConfidence, maxLength } = values

  const data = useMemo(() => titanicRows(), [])
  const n = data.y.length
  const cars = useMemo(() => {
    const ants = mineAntecedents(data.rows, nominalConditions([4, 2, 2]), { minSupport, maxLength })
    return classAssociationRules(ants, data.y, 2, { minSupport, minConfidence })
  }, [data, minSupport, minConfidence, maxLength])
  const cba = useMemo(() => cbaBuild(cars, data.y, 2), [cars, data])
  const cmar = useMemo(() => {
    const model = cmarBuild(cars, data.y, 2, { coverage: 4 })
    const p = cmarPredict(model, cars, (r, i) => cars[r].mask[i] === 1, n, 2)
    return { rules: model.rules.length, errors: p.filter((v, i) => v !== data.y[i]).length }
  }, [cars, data, n])
  const cbaErrors = useMemo(
    () => cbaPredict(cba, cars, (r, i) => cars[r].mask[i] === 1, n).filter((v, i) => v !== data.y[i]).length,
    [cba, cars, data, n],
  )

  const settings = `${minSupport}/${minConfidence}/${maxLength}`
  const steps = cba.trace
  const playback = usePlayback(Math.max(1, steps.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [settings, pause, seek])
  const at = Math.min(playback.frame, Math.max(0, steps.length - 1))
  const done = steps.length > 0 && at === steps.length - 1
  const step = steps[at]

  const text = (r: number) => ruleText(cars[r].conditions, { names: TITANIC_NAMES, levels: TITANIC_LEVELS })
  const view = useMemo(() => {
    const examined = new Map<number, boolean>()
    for (let k = 0; k <= at && k < steps.length; k++) examined.set(steps[k].rule, steps[k].kept)
    const final = new Set(cba.list)
    const unseen: number[] = []
    const skipped: number[] = []
    const kept: number[] = []
    const dropped: number[] = []
    cars.forEach((_, r) => {
      if (!examined.has(r)) unseen.push(r)
      else if (!examined.get(r)) skipped.push(r)
      else if (done && !final.has(r)) dropped.push(r)
      else kept.push(r)
    })
    const curve = steps.slice(0, at + 1).filter((s) => s.kept)
    return { unseen, skipped, kept, dropped, curve }
  }, [cars, steps, at, done, cba])

  const keptTotal = steps.filter((s) => s.kept).length
  const errorRange = useHeldRange(
    niceRange(padRange(extentOf([...view.curve.map((s) => s.totalErrors), FLOOR]) ?? [0, 1], 0.04)),
  )
  const r = step ? cars[step.rule] : undefined
  const cutLength = cba.list.length

  const buildRules = useCallback(
    (fig: Figure) => {
      const pts = (ids: number[]) => ({ x: ids.map((k) => cars[k].support), y: ids.map((k) => cars[k].confidence) })
      const keptDied = view.kept.filter((k) => cars[k].label === 0)
      const keptSurvived = view.kept.filter((k) => cars[k].label === 1)
      const sets: PointSet[] = [
        ...(view.unseen.length > 0
          ? [{ name: 'not yet examined', ...pts(view.unseen), colour: tokens.muted, size: 4 }]
          : []),
        ...(view.skipped.length > 0
          ? [{ name: 'skipped', ...pts(view.skipped), colour: tokens.muted, symbol: 'triangle' }]
          : []),
        ...(view.dropped.length > 0
          ? [{ name: 'dropped after the cut', ...pts(view.dropped), colour: tokens.muted, symbol: 'cross', size: 9 }]
          : []),
        ...(keptDied.length > 0 ? [{ name: 'in the list: died', ...pts(keptDied), colour: tokens.tab0 }] : []),
        ...(keptSurvived.length > 0
          ? [{ name: 'in the list: survived', ...pts(keptSurvived), colour: tokens.tab1 }]
          : []),
        ...(r && step
          ? [
              {
                name: 'current rule',
                x: [r.support],
                y: [r.confidence],
                labels: [text(step.rule)],
                colour: tokens.fg,
                size: 13,
                symbol: 'diamond',
              },
            ]
          : []),
      ]
      return cartesian(sets.length > 0 ? [points(sets)] : [], {
        figure: fig,
        x: { label: 'support', limits: [0, Math.max(0.05, ...cars.map((c) => c.support)) * 1.05] },
        y: { label: 'confidence', limits: [minConfidence - 0.02, 1.01] },
      })
    },
    [cars, view, r, step, minConfidence, tokens], // eslint-disable-line react-hooks/exhaustive-deps
  )
  const buildErrors = useCallback(
    (fig: Figure) => {
      const xMax = Math.max(2, keptTotal + 1)
      return cartesian(
        [
          lines([
            ...(view.curve.length > 0
              ? [
                  {
                    name: 'errors of the list so far',
                    x: view.curve.map((_, k) => k + 1),
                    y: view.curve.map((s) => s.totalErrors),
                    colour: tokens.tab2,
                    markers: true,
                  },
                ]
              : []),
            { name: 'fewest possible errors', x: [0, xMax], y: [FLOOR, FLOOR], colour: tokens.muted, dash: 'dashed' },
          ]),
          ...(done
            ? [points([{ name: 'cut', x: [cutLength], y: [cba.errors], labels: ['cut'], colour: tokens.fg, size: 12 }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'rules in the list', limits: [0, xMax] },
          y: { label: 'training errors', limits: errorRange },
        },
      )
    },
    [view, keptTotal, done, cutLength, cba, errorRange, tokens],
  )

  const controls = (
    <div className="flex w-full flex-col gap-3">
      <div className="flex flex-wrap gap-3">
        <NumberField
          label="minimum support"
          value={minSupport}
          onChange={(v) => set({ minSupport: v })}
          min={0.002}
          max={0.2}
          step={0.001}
          ladder={[0.005, 0.01, 0.05]}
        />
        <NumberField
          label="minimum confidence"
          value={minConfidence}
          onChange={(v) => set({ minConfidence: v })}
          min={0.3}
          max={0.95}
          step={0.01}
          ladder={[0.5, 0.7, 0.9]}
        />
        <NumberField
          label="conditions per rule at most"
          value={maxLength}
          onChange={(v) => set({ maxLength: v })}
          min={1}
          max={3}
          integer
        />
      </div>
      {cars.length > 0 && <Player controller={playback} stamp={(k) => `rule ${k + 1} of ${steps.length}`} />}
    </div>
  )

  if (cars.length === 0 || !step || !r) {
    return (
      <FigureFrame
        width="fill"
        height="auto"
        title="CBA: rules mined, ranked and selected by coverage"
        caption="No class association rule passes both thresholds; lower the minimum support or confidence."
        controls={controls}
      >
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildRules} />
      </FigureFrame>
    )
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="CBA: rules mined, ranked and selected by coverage"
      caption={`The ${n} people aboard the Titanic, described by class, sex and age. Left: every class association rule that passes the minimum support (rows that meet the conditions and have the predicted outcome, as a share of all rows) and the minimum confidence (the share of covered rows with that outcome), placed by its support and confidence and coloured by the outcome it predicts. CBA ranks the rules by confidence, then support, then fewer conditions, and walks down the ranking: a rule that classifies at least one remaining row correctly joins the list and removes every remaining row it covers; a rule that covers no remaining row correctly is skipped (small grey marks). Right: after each rule joins, the training errors of the list with the majority of the remaining rows as its default class; the list is cut after the first rule with the fewest errors, and rules after the cut are dropped (large grey marks). The dotted line is ${FLOOR}, the fewest errors any classifier of these three attributes can make. Step through the ranking with the player.`}
      playback={playback}
      controls={controls}
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid gap-4 md:grid-cols-[58fr_42fr]">
          <ResponsiveChart className="min-w-0" aspect={420 / 280} build={buildRules} />
          <ResponsiveChart
            className="min-w-0"
            aspect={300 / 280}
            narrowAspect={1.4}
            narrowBelow={200}
            build={buildErrors}
          />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: `rank ${step.rule + 1} of ${cars.length}`,
              items: [
                { label: 'rule', value: `${text(step.rule)} → ${OUTCOME[r.label]}` },
                {
                  label: 'on all rows',
                  value: `${r.ruleCount} of ${r.condCount}, support ${formatNumber(r.support)}, confidence ${formatNumber(r.confidence)}`,
                },
                { label: 'remaining rows covered, correct', value: `${step.covered}, ${step.correct}` },
                {
                  label: 'outcome',
                  value: step.kept
                    ? `joins; default ${OUTCOME[step.defaultLabel]}, ${step.totalErrors} errors, ${step.remaining} rows left`
                    : 'skipped: no remaining row classified correctly',
                },
              ],
            },
            {
              title: 'classifiers',
              items: [
                {
                  label: 'CBA after the cut',
                  value: `${cutLength} rules, default ${OUTCOME[cba.defaultLabel]}, ${cbaErrors} errors (accuracy ${formatNumber(1 - cbaErrors / n)})`,
                },
                {
                  label: 'CMAR (δ = 4, weighted χ²)',
                  value: `${cmar.rules} rules, ${cmar.errors} errors (accuracy ${formatNumber(1 - cmar.errors / n)})`,
                },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
