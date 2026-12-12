import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { kNeighboursClassifier } from 'omai-engine/learn'
import { crossValidate, groupKFold, kFold } from 'omai-engine/learn/model-selection'
import { foldIn, keyFromPath, normal, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const PANEL = 300
const SPLITS = ['random 5-fold', 'grouped 5-fold']

/** Rows that come in groups: random cross-validation scores a model on groups it has seen, grouped on new groups. */
export function GroupedSplit() {
  const { values, set } = useParams({ groups: 30, rows: 10, spread: 1, k: 5, seed: 8 })
  const { groups, rows, spread, k, seed } = values
  const view = useMemo(() => {
    // Isotropic Gaussian blobs (scikit-learn's make_blobs): group centres uniform in [-10, 10]², rows around them.
    const key = keyFromPath(seed, 'data-setups', 'blobs')
    const centres = toFlat(uniform(foldIn(key, 0), [groups, 2], { low: -10, high: 10 }))
    const noise = toFlat(normal(foldIn(key, 1), [groups * rows, 2], { scale: spread }))
    const group = Array.from({ length: groups * rows }, (_, i) => Math.floor(i / rows))
    const x = group.map((g, i) => [
      (centres[2 * g] ?? 0) + (noise[2 * i] ?? 0),
      (centres[2 * g + 1] ?? 0) + (noise[2 * i + 1] ?? 0),
    ])
    // The label is a property of the group, unrelated to where the group lies: odd groups are class 1.
    const label = group.map((g) => g % 2)
    const data = { x, y: label }
    const model = kNeighboursClassifier({ nNeighbors: k })
    const options = { scoring: 'accuracy' as const, key: keyFromPath(0, `data-setups/cv/${seed}`) }
    const random = crossValidate(model, data, { ...options, cv: kFold(5, { shuffle: true }) }).mean.accuracy
    const grouped = crossValidate(model, data, { ...options, cv: groupKFold(5), groups: group }).mean.accuracy
    const x1 = x.map((row) => row[0] ?? 0)
    const x2 = x.map((row) => row[1] ?? 0)
    const pick = (c: number) => ({
      x: x1.filter((_, i) => label[i] === c),
      y: x2.filter((_, i) => label[i] === c),
    })
    return { random, grouped, class0: pick(0), class1: pick(1) }
  }, [groups, rows, spread, k, seed])

  const t = useTokens()
  const buildRows = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'class 0', x: view.class0.x, y: view.class0.y, colour: t.tab0 },
            { name: 'class 1', x: view.class1.x, y: view.class1.y, colour: t.tab1 },
          ]),
        ],
        { figure: fig, title: 'Rows, coloured by class', x: { label: 'x₁' }, y: { label: 'x₂' } },
      ),
    [view, t],
  )
  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // Bars of width 0.5 at x = 0 and 1 (an empty bin between them).
          histogram([0, 1], {
            bins: [-0.25, 0.25, 0.75, 1.25],
            weights: [view.random, view.grouped],
            name: 'estimate',
            colour: t.tab2,
            opacity: 1,
          }),
          lines([{ name: 'chance', x: [-0.5, 1.5], y: [0.5, 0.5], colour: t.muted, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          title: 'Estimated accuracy',
          x: {
            label: 'cross-validation',
            limits: [-0.5, 1.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (SPLITS[v] ?? '') : ''),
          },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      ),
    [view, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random against grouped cross-validation"
      caption="Each group is a cloud of rows around its own centre, as repeated measurements of one patient would be. The class is a property of the group, assigned without regard to where the group lies, so a model can predict the class of a new group no better than chance (50%, dashed). Random 5-fold cross-validation puts rows of every group on both sides of the split, and k-nearest neighbours recognises the group from its own rows: the score is high. Grouped 5-fold cross-validation keeps each group in one fold and measures what the model does for a new group. Tight groups and few neighbours widen the gap; with two rows per group or a wide spread it narrows."
      controls={
        <>
          <NumberField
            label="groups (e.g. patients)"
            value={groups}
            onChange={(v) => set({ groups: v })}
            min={6}
            max={100}
            integer
            ladder={[10, 30, 60]}
            slider={false}
          />
          <NumberField
            label="rows per group"
            value={rows}
            onChange={(v) => set({ rows: v })}
            min={2}
            max={50}
            integer
            ladder={[2, 10, 30]}
            slider={false}
          />
          <NumberField
            label="spread of rows within a group"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0.2}
            max={5}
            step={0.1}
          />
          <NumberField
            label="neighbours k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={25}
            integer
            ladder={[1, 5, 15]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'random 5-fold accuracy', value: formatNumber(view.random) },
        { label: 'grouped 5-fold accuracy', value: formatNumber(view.grouped) },
        { label: 'rows', value: String(groups * rows) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={360 / PANEL} build={buildRows} />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={360 / PANEL} build={buildScores} />
      </div>
    </FigureFrame>
  )
}
