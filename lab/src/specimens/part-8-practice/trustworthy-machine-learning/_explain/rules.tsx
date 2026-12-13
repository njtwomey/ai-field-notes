/**
 * Rule explanations (omai-engine/explain): a random forest on the two moons explained locally by an anchor (`anchors`,
 * a box around a pinned point inside which the forest keeps its prediction with precision ≥ τ; its beam stepped by
 * `anchorsAlgorithm`), and globally by surrogate trees of growing depth (`decisionTreeClassifier` fitted to the
 * forest's labels) and a decision list (`cn2Classifier`), with their `fidelity` to the forest on fresh data.
 */
import { useCallback, useMemo, useState } from 'react'
import { cartesian, contours, heatmap, lines, points, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useOverlay,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { randomForestClassifier } from 'omai-engine/ensembles'
import { anchors, anchorsAlgorithm, fidelity, type Anchor } from 'omai-engine/explain'
import { keyFromPath } from 'omai-engine/random'
import { cn2Classifier } from 'omai-engine/rules'
import { tensor, toArray, toFlat, type Tensor, type TensorLike } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { decisionTreeClassifier } from 'omai-engine/trees'
import { slot } from '@lab/kit/plot/data'
import { fmt } from './mlp'

const XR: [number, number] = [-1.6, 2.6]
const YR: [number, number] = [-1.1, 1.6]
const GX = Array.from({ length: 71 }, (_, i) => XR[0] + ((XR[1] - XR[0]) * i) / 70)
const GY = Array.from({ length: 51 }, (_, i) => YR[0] + ((YR[1] - YR[0]) * i) / 50)
const GRID = tensor(GY.flatMap((y) => GX.map((x) => [x, y])))
const NAMES = ['x₁', 'x₂']
const DEPTHS = Array.from({ length: 10 }, (_, k) => k + 1)
const BINS = [3, 4, 6, 8, 12] as const

type Setup = { n: number; noise: number; trees: number; depth: number; seed: number }
type Point = readonly [number, number]
type Proba = (Z: Tensor) => number[]
type Predicate = Anchor['predicates'][number]

const asGrid = (v: readonly number[]) => GY.map((_, r) => v.slice(r * GX.length, (r + 1) * GX.length))
/** P(class 1) of each row from a fitted classifier's `predictProba` `[n, 2]`. */
const classOne = (p: Tensor) => (toArray(p) as number[][]).map((r) => r[1] ?? 0)
const labelsOf = (p: readonly number[]) => p.map((v) => (v > 0.5 ? 1 : 0))

/** A rule as text: "a < x₁ ≤ b ∧ …". */
function ruleText(rule: readonly Predicate[]): string {
  if (rule.length === 0) return '(always)'
  return rule
    .map((p) => {
      const name = NAMES[p.feature] ?? `x${p.feature + 1}`
      if (p.lower === Number.NEGATIVE_INFINITY) return `${name} ≤ ${fmt(p.upper, 2)}`
      if (p.upper === Number.POSITIVE_INFINITY) return `${name} > ${fmt(p.lower, 2)}`
      return `${fmt(p.lower, 2)} < ${name} ≤ ${fmt(p.upper, 2)}`
    })
    .join(' ∧ ')
}

/** The box of a rule within the plot's range, as a closed outline. */
function boxOf(rule: readonly Predicate[]) {
  const b = { x0: XR[0], x1: XR[1], y0: YR[0], y1: YR[1] }
  for (const p of rule) {
    if (p.feature === 0) {
      b.x0 = Math.max(b.x0, p.lower)
      b.x1 = Math.min(b.x1, p.upper)
    } else {
      b.y0 = Math.max(b.y0, p.lower)
      b.y1 = Math.min(b.y1, p.upper)
    }
  }
  return { x: [b.x0, b.x1, b.x1, b.x0, b.x0], y: [b.y0, b.y0, b.y1, b.y1, b.y0] }
}

const byClass = (t: ReturnType<typeof useTokens>, x: readonly number[][], y: readonly number[]): PointSet[] =>
  [0, 1]
    .map((k) => ({
      name: `y = ${k}`,
      x: x.filter((_, i) => y[i] === k).map((p) => p[0]),
      y: x.filter((_, i) => y[i] === k).map((p) => p[1]),
      colour: slot(t, k),
      size: 5,
      opacity: 0.7,
    }))
    .filter((s) => s.x.length > 0)

const planeAxes = { aspect: 'equal' as const, x: { label: 'x₁', limits: XR }, y: { label: 'x₂', limits: YR } }

/** A click on a chart, in data coordinates. */
function Pick({ onPick }: { onPick: (p: Point) => void }) {
  const { dataOf } = useOverlay()
  return <Backdrop onPointerDown={(e) => onPick(dataOf(e))} cursor="pointer" />
}

const moonsOf = (seed: number, part: string, n: number, noise: number) => {
  const d = generate(moons, { knobs: { n, noise }, key: keyFromPath(seed, 'lab/explain/rules', part) }).data
  return { x: toArray(d.x) as number[][], y: Array.from(toFlat(d.y), Number) }
}

/** A fitted classifier's class probabilities (the shared Fitted type marks `predictProba` optional). */
function probabilities(m: { readonly predictProba?: (x: TensorLike) => Tensor }, x: TensorLike): Tensor {
  if (!m.predictProba) throw new Error('rules: the classifier has no predictProba')
  return m.predictProba(x)
}

export function RulesShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 500,
    noise: 0.2,
    trees: 30,
    depth: 8,
    seed: 0,
    threshold: 0.95,
    bins: 4 as (typeof BINS)[number],
    beam: 2,
  })
  const current: Setup = {
    n: values.n,
    noise: values.noise,
    trees: values.trees,
    depth: values.depth,
    seed: values.seed,
  }
  const [trained, setTrained] = useState<Setup | null>(null)
  const stale = trained !== null && JSON.stringify(trained) !== JSON.stringify(current)
  const shown = trained ?? current
  const data = useMemo(() => moonsOf(shown.seed, 'train', shown.n, shown.noise), [shown.seed, shown.n, shown.noise])
  const fresh = useMemo(() => moonsOf(shown.seed, 'test', 2000, shown.noise), [shown.seed, shown.noise])
  const proba = useMemo((): Proba | null => {
    if (!trained) return null
    const fit = randomForestClassifier({ nEstimators: trained.trees, maxDepth: trained.depth }).fit(
      { x: tensor(data.x), y: tensor(data.y) },
      { key: keyFromPath(trained.seed, 'lab/explain/rules/forest') },
    )
    return (Z) => classOne(probabilities(fit, Z))
  }, [trained, data])
  const field = useMemo(() => (proba ? asGrid(proba(GRID)) : null), [proba])
  const X = data.x
  const n = X.length
  const [pinned, setPinned] = useState<number | null>(null)
  // Default: the row nearest the middle of the upper moon, well inside class 0.
  const fallback = useMemo(() => {
    let best = 0
    let bd = Number.POSITIVE_INFINITY
    X.forEach((p, i) => {
      const dd = (p[0] + 0.2) ** 2 + (p[1] - 0.95) ** 2
      if (dd < bd) [best, bd] = [i, dd]
    })
    return best
  }, [X])
  const focus = pinned !== null && pinned < n ? pinned : fallback
  const query = useMemo((): Point => [X[focus][0], X[focus][1]], [X, focus])
  const result = useMemo(() => {
    if (!proba) return null
    const predict = (Z: Tensor) => tensor(labelsOf(proba(Z)))
    const options = {
      threshold: values.threshold,
      bins: values.bins,
      beamSize: values.beam,
      key: keyFromPath(focus, 'lab/explain/anchor'),
    }
    const anchor = anchors(predict, [...query], tensor(X), options)
    // The beam at the end of each rule length: the features each candidate fixes and its tally.
    const beams: { length: number; beam: { rule: number[]; precision: number; pulls: number }[] }[] = []
    for (const { state } of iterate(anchorsAlgorithm(predict, [...query], tensor(X), options), { maxSteps: 100_000 })) {
      if (state.length === 0) continue
      const entry = {
        length: state.length,
        beam: state.beam.map((a) => ({ rule: [...a.rule], precision: a.hits / Math.max(1, a.pulls), pulls: a.pulls })),
      }
      const at = beams.findIndex((b) => b.length === state.length)
      if (at >= 0) beams[at] = entry
      else beams.push(entry)
    }
    return { anchor, label: labelsOf(proba(tensor([[...query]])))[0], beams }
  }, [proba, query, X, values.threshold, values.bins, values.beam, focus])
  const a = result?.anchor
  const select = ([px, py]: Point) => {
    let best = 0
    let bd = Number.POSITIVE_INFINITY
    X.forEach((p, i) => {
      const dd = (p[0] - px) ** 2 + (p[1] - py) ** 2
      if (dd < bd) [best, bd] = [i, dd]
    })
    setPinned((old) => (old === best ? null : best))
  }
  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (field) {
        layers.push(
          heatmap(field, {
            x: GX,
            y: GY,
            ramp: 'rdbu',
            range: [0, 1],
            opacity: 0.35,
            colourBar: false,
            label: 'P(y = 1)',
          }),
        )
        layers.push(
          contours(field, { x: GX, y: GY, levels: [0.5], colour: t.fg, width: 1.5, labels: false, name: 'P = 0.5' }),
        )
      }
      layers.push(points(byClass(t, X, data.y)))
      if (a) layers.push(lines([{ name: 'anchor', ...boxOf(a.predicates), colour: t.fg, width: 2.5 }]))
      layers.push(points([{ name: 'explained x', x: [query[0]], y: [query[1]], colour: t.fg, size: 13 }]))
      return cartesian(layers, { figure: fig, ...planeAxes })
    },
    [field, X, data.y, a, query, t],
  )
  const button = 'rounded-md border px-3 py-1 text-xs font-medium'
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="An anchor: a box where the prediction holds"
        purpose="An anchor is a rule true at x under which the model keeps x's prediction with precision at least τ, whatever the other features do; among such rules it is the one covering most of the data, found by beam search with a bandit (KL-LUCB) that spends model calls on the candidates whose precision is uncertain."
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · data and forest" columns={5}>
              <NumberField
                label="points n"
                value={values.n}
                onChange={(v) => set({ n: v })}
                min={50}
                max={5000}
                step={50}
                integer
                ladder={[300, 500, 1000]}
              />
              <NumberField
                label="moons noise"
                value={values.noise}
                onChange={(v) => set({ noise: v })}
                min={0}
                max={0.4}
                step={0.01}
              />
              <NumberField
                label="trees"
                value={values.trees}
                onChange={(v) => set({ trees: v })}
                min={1}
                max={200}
                step={1}
                integer
                ladder={[10, 30, 100]}
              />
              <NumberField
                label="max depth"
                value={values.depth}
                onChange={(v) => set({ depth: v })}
                min={1}
                max={16}
                step={1}
                integer
                ladder={[4, 8, 12]}
              />
              <NumberField
                label="seed"
                value={values.seed}
                onChange={(v) => set({ seed: v })}
                min={0}
                max={20}
                step={1}
                integer
              />
            </ControlPanel>
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <button
                type="button"
                className={
                  button +
                  (!trained || stale
                    ? ' border-primary bg-primary text-primary-foreground hover:bg-primary/90'
                    : ' border-input hover:bg-muted')
                }
                onClick={() => setTrained({ ...current })}
              >
                {trained ? 'Refit' : 'Train'}
              </button>
              <span className={!trained || stale ? 'text-amber-600 dark:text-amber-400' : 'text-muted-foreground'}>
                {!trained
                  ? 'Not fitted yet: press Train to fit the forest.'
                  : stale
                    ? 'Settings changed since the forest was fitted: press Refit.'
                    : `random forest of ${trained.trees} trees, depth ≤ ${trained.depth}`}
              </span>
            </div>
            <ControlPanel title="3 · anchor" columns={3}>
              <NumberField
                label="precision τ"
                value={values.threshold}
                onChange={(v) => set({ threshold: v })}
                min={0.7}
                max={0.99}
                step={0.01}
              />
              <Select
                label="quantile bins per feature"
                value={values.bins}
                options={BINS.map((b) => ({ value: b, label: String(b) }))}
                onChange={(v) => set({ bins: v })}
              />
              <NumberField
                label="beam width"
                value={values.beam}
                onChange={(v) => set({ beam: v })}
                min={1}
                max={10}
                step={1}
                integer
                ladder={[1, 2, 4]}
              />
            </ControlPanel>
          </div>
        }
        readouts={[
          {
            label: `row ${focus}${pinned === null ? ' (click a point to pin another)' : ''}: forest's class`,
            value: result ? result.label : '—',
          },
          { label: 'anchor', value: a ? ruleText(a.predicates) : '—' },
          { label: 'precision (lower bound)', value: a ? `${fmt(a.precision)} (${fmt(a.precisionLower)})` : '—' },
          { label: 'coverage', value: a ? fmt(a.coverage) : '—' },
          {
            label: 'meets τ',
            value: a
              ? a.precisionLower >= values.threshold || a.precision >= values.threshold
                ? 'yes'
                : 'no (best precision shown)'
              : '—',
          },
          { label: 'samples drawn', value: a ? a.samples : '—' },
          ...(result?.beams ?? []).map((b) => ({
            label: `beam, rules of ${b.length} feature${b.length === 1 ? '' : 's'}: fixed features (precision, samples)`,
            value: b.beam
              .map((c) => `{${c.rule.map((j) => NAMES[j]).join(', ')}} (${fmt(c.precision, 2)}, ${c.pulls})`)
              .join('; '),
          })),
        ]}
        caption={`Data: omai-engine moons (seeded), ${n} points. Press Train to fit a random forest; the background is its P(y = 1) with the 0.5 boundary in ink. Click a point to explain it (click it again to unpin). Each feature is cut at its quantiles into the chosen number of bins; a predicate says "x's bin of this feature", and an anchor is a set of them, drawn as the ink box. Its precision is estimated by drawing training rows and keeping the features the rule fixes at values from x's bins; its coverage is the fraction of the data inside the box. The beam readouts list the candidates kept at each rule length. Lower τ and the box grows; more bins make the predicates narrower and the anchor more precise but smaller. Near the boundary no anchor reaches τ and the one with the best estimate is shown.`}
      >
        <ResponsiveChart aspect={1.4} build={build} overlay={<Pick onPick={select} />} />
      </FigureFrame>
      <SurrogateFigure proba={proba} data={data} fresh={fresh} field={field} />
    </>
  )
}

// ── Global surrogates ────────────────────────────────────────────────────────────────────────────────────────────────

function SurrogateFigure({
  proba,
  data,
  fresh,
  field,
}: {
  proba: Proba | null
  data: { x: number[][]; y: number[] }
  fresh: { x: number[][]; y: number[] }
  field: number[][] | null
}) {
  const t = useTokens()
  const { values, set } = useParams({ depth: 3, rules: 6 })
  const { depth, rules: maxRules } = values
  const study = useMemo(() => {
    if (!proba) return null
    const X = tensor(data.x)
    const F = tensor(fresh.x)
    const box = labelsOf(proba(X))
    const target = labelsOf(proba(F))
    const labelled = { x: X, y: tensor(box) }
    const trees = DEPTHS.map((dd) => decisionTreeClassifier({ maxDepth: dd }).fit(labelled))
    const decide = (tree: (typeof trees)[number]) => labelsOf(classOne(probabilities(tree, F)))
    const fid = trees.map((tree) => fidelity(target, decide(tree), 'classification'))
    const acc = trees.map((tree) => fidelity(fresh.y, decide(tree), 'classification'))
    const list = cn2Classifier({ maxRules, maxLength: 3 }).fit(labelled)
    const listLabels = Array.from(toFlat(list.predict(F)), Number)
    return {
      trees,
      fid,
      acc,
      boxAccuracy: fidelity(fresh.y, target, 'classification'),
      list: list.model,
      listFidelity: fidelity(target, listLabels, 'classification'),
      listAccuracy: fidelity(fresh.y, listLabels, 'classification'),
    }
  }, [proba, data, fresh, maxRules])
  const s = study
  const surrogateField = useMemo(
    () => (s ? asGrid(classOne(probabilities(s.trees[depth - 1], GRID))) : null),
    [s, depth],
  )
  const literalText = (l: { feature: number; op: string; value: number | string }) =>
    `${NAMES[l.feature] ?? `x${l.feature + 1}`} ${l.op === '<=' ? '≤' : l.op} ${typeof l.value === 'number' ? fmt(l.value, 2) : l.value}`
  const buildSurrogate = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(surrogateField
            ? [
                heatmap(surrogateField, {
                  x: GX,
                  y: GY,
                  ramp: 'rdbu',
                  range: [0, 1],
                  opacity: 0.6,
                  colourBar: false,
                  label: 'surrogate P(class 1)',
                }),
              ]
            : []),
          ...(field
            ? [
                contours(field, {
                  x: GX,
                  y: GY,
                  levels: [0.5],
                  colour: t.fg,
                  width: 1.5,
                  labels: false,
                  name: "forest's boundary",
                }),
              ]
            : []),
        ],
        { figure: fig, ...planeAxes },
      ),
    [surrogateField, field, t],
  )
  const buildFidelity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(s
            ? [
                lines([
                  { name: 'fidelity to the forest', x: DEPTHS, y: s.fid, colour: slot(t, 2), markers: true },
                  { name: 'accuracy on true labels', x: DEPTHS, y: s.acc, colour: slot(t, 3), dash: 'dashed' },
                  {
                    name: 'decision list fidelity',
                    x: [0.5, 10.5],
                    y: [s.listFidelity, s.listFidelity],
                    colour: t.muted,
                    dash: 'dotted',
                  },
                ]),
              ]
            : []),
          lines([{ x: [depth, depth], y: [0.5, 1], colour: t.muted, dash: 'dashed', width: 1 }]),
        ],
        {
          figure: fig,
          x: { label: 'surrogate tree depth', limits: [0.5, 10.5], ticks: { interval: 1 } },
          y: { label: 'agreement on fresh data', limits: [0.5, 1] },
        },
      ),
    [s, depth, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Surrogate trees and a decision list: fidelity against depth"
      purpose="A global surrogate is an interpretable model fitted to the black box's predictions; its fidelity, the share of fresh points where it agrees with the black box, says how far its rules can be trusted as a description of the model, and it rises with the surrogate's size."
      controls={
        <ControlPanel title="1 · surrogate" columns={2}>
          <NumberField
            label="tree depth shown"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="rules in the list"
            value={maxRules}
            onChange={(v) => set({ rules: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[3, 6, 10]}
          />
        </ControlPanel>
      }
      readouts={[
        { label: `fidelity: tree of depth ${depth}`, value: s ? fmt(s.fid[depth - 1]) : '—' },
        { label: `fidelity: decision list (${s?.list.rules.length ?? 0} rules)`, value: s ? fmt(s.listFidelity) : '—' },
        { label: "forest's accuracy", value: s ? fmt(s.boxAccuracy) : '—' },
        ...(s?.list.rules ?? []).map((r, k) => ({
          label: `rule ${k + 1}`,
          value: `if ${r.literals.map(literalText).join(' ∧ ')} then ${r.label} (${r.counts.reduce((p, q) => p + q, 0)} rows, ${fmt(
            Math.max(...r.counts) /
              Math.max(
                1,
                r.counts.reduce((p, q) => p + q, 0),
              ),
            2,
          )})`,
        })),
        ...(s
          ? [
              {
                label: 'else',
                value: s.list.classes[s.list.defaultCounts.indexOf(Math.max(...s.list.defaultCounts))] ?? '—',
              },
            ]
          : []),
      ]}
      caption="Uses the forest fitted above (press Train there first). The surrogates are fitted to the forest's labels on the training points, never to the true labels; fidelity and accuracy are measured on 2000 fresh moons. Left: the chosen depth's surrogate tree, P(class 1) per leaf, with the forest's 0.5 boundary drawn over it in ink; its axis-aligned cells approximate the forest's curved boundary. Right: fidelity and accuracy against the true labels of trees of depth 1–10, and the decision list's fidelity (dotted line); the list is learned by CN2's sequential covering, each rule the best conjunction of up to three thresholds on the rows not yet covered, read top to bottom (the first rule that holds decides)."
    >
      <div className="grid w-full gap-3 md:grid-cols-[minmax(0,55fr)_minmax(0,45fr)]">
        <ResponsiveChart aspect={1.4} build={buildSurrogate} />
        <ResponsiveChart aspect={1.1} build={buildFidelity} />
      </div>
    </FigureFrame>
  )
}
