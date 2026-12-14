import { useCallback, useMemo } from 'react'
import { cartesian, polygons, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import {
  groupKFold,
  kFold,
  stratifiedKFold,
  timeSeriesSplit,
  type Fold,
  type Splitter,
} from 'omai-engine/learn/model-selection'
import { bernoulli, Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const N = 48
const ENTITIES = 8
const ROWS = Array.from({ length: N }, (_, i) => i)

type SplitterName = 'random' | 'stratified' | 'grouped' | 'temporal'
const SPLITTERS: { value: SplitterName; label: string }[] = [
  { value: 'random', label: 'random k-fold' },
  { value: 'stratified', label: 'stratified k-fold' },
  { value: 'grouped', label: 'grouped k-fold' },
  { value: 'temporal', label: 'expanding window' },
]

function makeSplitter(name: SplitterName, k: number, gap: number): Splitter {
  switch (name) {
    case 'random':
      return kFold(k, { shuffle: true })
    case 'stratified':
      return stratifiedKFold(k, { shuffle: true })
    case 'grouped':
      return groupKFold(k)
    case 'temporal':
      // sklearn's TimeSeriesSplit: an expanding training window before each test block.
      return timeSeriesSplit(k, { gap })
  }
}

/** The fold assignment matrix, one row per split: 0 where a row is trained on, 1 where tested, -1 where unused. */
function assignment(splits: readonly Fold[], n: number): number[][] {
  return splits.map((s) => {
    const row = Array<number>(n).fill(-1)
    for (const i of s.train) row[i] = 0
    for (const i of s.test) row[i] = 1
    return row
  })
}

/**
 * The cells of a grid of category codes as filled rectangles, one per run of equal codes along a row (cells one unit
 * wide and high, centred on the integer row index and on the given y). Codes without a style (unused rows) stay empty.
 */
function cellShapes(
  grid: readonly (readonly number[])[],
  ys: readonly number[],
  styles: Readonly<Record<number, { name: string; colour: string }>>,
): Polygon[] {
  const shapes: Polygon[] = []
  grid.forEach((row, r) => {
    const y = ys[r] ?? r
    let start = 0
    for (let i = 1; i <= row.length; i++) {
      if (i < row.length && row[i] === row[start]) continue
      const style = styles[row[start] ?? NaN]
      if (style) {
        shapes.push({
          ...style,
          opacity: 1,
          edges: false,
          points: [
            [start - 0.5, y - 0.5],
            [i - 0.5, y - 0.5],
            [i - 0.5, y + 0.5],
            [start - 0.5, y + 0.5],
          ],
        })
      }
      start = i
    }
  })
  return shapes
}

// 48 rows in time order: a binary label, positive about one time in four, and one of eight entities per row.
const LABELS = toFlat(bernoulli(keyFromPath(0, 'split-assignments', 'y'), 0.25, [N]))
const ENTITY = Array.from(new Generator(keyFromPath(0, 'split-assignments', 'entity')).integers(0, ENTITIES, [N]).data)

const ENTITY_ROWS = Array.from({ length: ENTITIES }, (_, e) => e)
const ENTITY_GRID = ENTITY_ROWS.map((e) => ROWS.map((i) => (ENTITY[i] === e ? (LABELS[i] === 1 ? 3 : 2) : NaN)))

/** Which rows each split trains and tests on, for four splitters. */
export function SplitAssignments() {
  const { values, set } = useParams({ splitter: 'random' as SplitterName, k: 4, gap: 0 })
  const { splitter, k, gap } = values
  const view = useMemo(() => {
    const splits = makeSplitter(splitter, k, gap).split(
      { n: N, y: Array.from(LABELS), groups: Array.from(ENTITY) },
      keyFromPath(0, 'split-assignments/splits'),
    )
    const z = assignment(splits, N)
    // The share of positives in each test fold, and how many entities appear on both sides of a split.
    const positives = splits.map((s) => {
      const test = Array.from(s.test)
      return test.filter((i) => LABELS[i] === 1).length / test.length
    })
    const shared = splits.map((s) => {
      const train = new Set(Array.from(s.train, (i) => ENTITY[i]))
      return new Set(
        Array.from(s.test)
          .map((i) => ENTITY[i])
          .filter((e) => train.has(e)),
      ).size
    })
    return { z, splits: splits.map((_, i) => i + 1), positives, shared }
  }, [splitter, k, gap])
  const range = (v: number[]) => `${Math.round(100 * Math.min(...v))}–${Math.round(100 * Math.max(...v))}%`
  const t = useTokens()
  const splitHeight = 70 + 26 * view.splits.length
  const entityHeight = 70 + 22 * ENTITIES
  const buildSplits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons(
            cellShapes(view.z, view.splits, {
              0: { name: 'train', colour: t.tab0 },
              1: { name: 'test', colour: t.tab1 },
            }),
          ),
        ],
        {
          figure: fig,
          title: 'splits',
          x: { label: 'row, in time order', limits: [-0.5, N - 0.5] },
          y: { label: 'split', limits: [0.5, view.splits.length + 0.5], ticks: { interval: 1 } },
        },
      ),
    [view, t],
  )
  const buildEntities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons(
            cellShapes(ENTITY_GRID, ENTITY_ROWS, {
              2: { name: 'negative label', colour: t.tab2 },
              3: { name: 'positive label', colour: t.tab3 },
            }),
          ),
        ],
        {
          figure: fig,
          title: 'entities and labels',
          x: { label: 'row, in time order', limits: [-0.5, N - 0.5] },
          y: { label: 'entity', limits: [-0.5, ENTITIES - 0.5], ticks: { interval: 1 } },
        },
      ),
    [t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which rows each split trains and tests on"
      caption="Top: each row of the grid is one split, and each column one of 48 rows of data in time order; a cell is a training row (blue), a test row (orange) or unused (empty). Bottom: the entity each row belongs to (a patient, a user, a device), coloured by the row's label (green negative, amber positive), positive about one time in four. Random k-fold mixes every entity and every time into every fold. Stratified k-fold keeps the share of positives in each test fold close to the overall share. Grouped k-fold keeps each entity wholly on one side, so no entity appears on both sides of a split. The expanding window trains only on the past; a gap leaves unused rows between the training and test blocks, so labels that look ahead in time cannot reach across."
      controls={
        <>
          <Choice label="splitter" value={splitter} options={SPLITTERS} onChange={(v) => set({ splitter: v })} />
          <NumberField
            label="splits k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={8}
            integer
            ladder={[3, 4, 5]}
          />
          <NumberField
            label="gap (expanding window)"
            value={gap}
            onChange={(v) => set({ gap: v })}
            min={0}
            max={6}
            integer
            ladder={[0, 2, 4]}
          />
        </>
      }
      readouts={[
        { label: 'positives per test fold', value: range(view.positives) },
        { label: 'entities on both sides, per split', value: view.shared.join(', ') },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / splitHeight} narrowAspect={420 / splitHeight} build={buildSplits} />
        <ResponsiveChart aspect={720 / entityHeight} narrowAspect={420 / entityHeight} build={buildEntities} />
      </div>
    </FigureFrame>
  )
}
