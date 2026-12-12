import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useSettled } from 'omai-render/react'
import { kNeighboursClassifier, requireVerb } from 'omai-engine/learn'
import { crossValidate, groupKFold, kFold, splitIndices } from 'omai-engine/learn/model-selection'
import { accuracyScore } from 'omai-engine/metrics'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { mean } from 'omai-engine/stats'
import { toArray, toFlat } from 'omai-engine/tensor'
import { fmt } from '../_shared/figure'
import { FoldGrid } from '../_shared/FoldGrid'
import { twoGaussians, type SeedPath } from '../_shared/problems'

const avg = (v: number[]) => mean(v)
const COLUMNS = ['record 5-fold', 'group 5-fold', 'leave group out', 'true: new records', 'true: new entities']
type Shown = 'record' | 'group'
const SHOWN: { value: Shown; label: string }[] = [
  { value: 'record', label: 'record-wise 5-fold' },
  { value: 'group', label: 'group 5-fold' },
]
const SEPARATION = 1.5

/**
 * `perEntity` rows around each centre, entity by entity: centre + spread · N(0, I) (omai's `makeBlobs`, drawn from the
 * key `path`). Each row's group is its entity's index.
 */
function aroundCentres(path: SeedPath, centre: readonly number[][], perEntity: number, spread: number) {
  const { data } = makeBlobs(keyFromPath(0, ...path), {
    centers: centre.map((c) => [...c]),
    counts: centre.map(() => perEntity),
    sd: spread,
    shuffle: false,
  })
  return { x: toArray(data.x) as number[][], group: Array.from(toFlat(data.y)) }
}

/**
 * Entities (patients, users, devices) whose centres come from two Gaussian classes; each entity carries its class as
 * its label and contributes `records` rows scattered around its centre.
 */
function entityData(path: SeedPath, entities: number, records: number, spread: number) {
  const centres = twoGaussians([...path, 'centres'], entities, SEPARATION)
  const rows = aroundCentres([...path, 'rows'], centres.x, records, spread)
  const y = rows.group.map((e) => centres.y[e])
  return { centre: centres.x, label: centres.y, group: rows.group, data: { x: rows.x, y } }
}

type Inputs = { entities: number; records: number; spread: number; k: number; replicates: number }

/** The three CV estimates and two true accuracies of the k-NN classifier on each replicate dataset. */
function study({ entities, records, spread, k, replicates }: Inputs) {
  const model = kNeighboursClassifier({ nNeighbors: k, algorithm: 'kd-tree' })
  const values = COLUMNS.map(() => [] as number[])
  for (let r = 0; r < replicates; r++) {
    const path = ['grouped-cv', r]
    const d = entityData(path, entities, records, spread)
    const splitters = [kFold(5, { shuffle: true }), groupKFold(5), groupKFold(entities)]
    splitters.forEach((cv, j) => {
      try {
        const run = crossValidate(model, d.data, {
          cv,
          scoring: 'accuracy',
          groups: d.group,
          key: keyFromPath(0, 'grouped-cv', r, 'cv'),
        })
        values[j].push(run.mean.accuracy)
      } catch {
        values[j].push(NaN)
      }
    })
    const predict = requireVerb(model.fit(d.data), 'predict', 'RecordOrSubject')
    const again = aroundCentres([...path, 'new-records'], d.centre, 20, spread)
    const againLabels = again.group.map((e) => d.label[e])
    values[3].push(accuracyScore(againLabels, predict(again.x)).estimate.value)
    const fresh = entityData([...path, 'new-entities'], 200, Math.max(records, 1), spread)
    values[4].push(accuracyScore(fresh.data.y, predict(fresh.data.x)).estimate.value)
  }
  return { values, means: values.map((v) => avg(v.filter(Number.isFinite))) }
}

/**
 * Record-wise and grouped cross-validation of a nearest-neighbour classifier on rows that come in entities, beside two
 * true accuracies: on new records of the entities already seen, and on entities never seen.
 */
export function RecordOrSubject() {
  const t = useTokens()
  const { values: state, set } = useParams({
    entities: 30,
    records: 6,
    spread: 0.2,
    k: 1,
    replicates: 12,
    shown: 'group' as Shown,
  })
  const { entities, records, spread, k, replicates, shown } = state
  const latest = useMemo<Inputs>(
    () => ({ entities, records, spread, k, replicates }),
    [entities, records, spread, k, replicates],
  )
  const settled = useSettled(latest)
  const stale = settled !== latest
  const v = useMemo(() => study(settled), [settled])
  const first = useMemo(() => entityData(['grouped-cv', 0], entities, records, spread), [entities, records, spread])
  const splits = useMemo(
    () =>
      splitIndices(
        shown === 'group' ? groupKFold(5) : kFold(5, { shuffle: true }),
        { n: first.group.length, groups: first.group },
        keyFromPath(0, 'grouped-cv/drawn'),
      ),
    [first, shown],
  )
  const boundaries = useMemo(
    () => Array.from({ length: entities - 1 }, (_, e) => (e + 1) * records - 0.5),
    [entities, records],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'one dataset',
              x: v.values.flatMap((col, j) => col.map(() => j)),
              y: v.values.flatMap((col) => col),
              colour: t.tab0,
              size: 5,
              opacity: stale ? 0.25 : 0.6,
            },
          ]),
          points([{ name: 'mean over datasets', x: COLUMNS.map((_, j) => j), y: v.means, colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          title: 'estimates and true accuracies',
          x: {
            limits: [-0.5, COLUMNS.length - 0.5],
            ticks: { interval: 1 },
            format: (x) => (Number.isInteger(x) ? (COLUMNS[x] ?? '') : ''),
          },
          y: { label: 'accuracy', limits: [0.4, 1] },
        },
      ),
    [v, t, stale],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Record-wise and subject-wise estimates"
      controls={
        <>
          <NumberField
            label="entities"
            value={entities}
            onChange={(x) => set({ entities: x })}
            min={10}
            max={80}
            integer
            ladder={[15, 30, 60]}
            slider={false}
          />
          <NumberField
            label="rows per entity"
            value={records}
            onChange={(x) => set({ records: x })}
            min={1}
            max={12}
            integer
            ladder={[1, 3, 6, 10]}
            slider={false}
          />
          <NumberField
            label="spread of an entity’s rows"
            value={spread}
            onChange={(x) => set({ spread: x })}
            min={0.02}
            max={1.5}
            step={0.02}
            slider={false}
          />
          <NumberField
            label="neighbours k"
            value={k}
            onChange={(x) => set({ k: x })}
            min={1}
            max={15}
            integer
            ladder={[1, 5, 9]}
            slider={false}
          />
          <NumberField
            label="datasets drawn"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={2}
            max={40}
            integer
            ladder={[6, 12, 24]}
            slider={false}
          />
          <Choice label="folds drawn" value={shown} options={SHOWN} onChange={(s) => set({ shown: s })} />
        </>
      }
      readouts={COLUMNS.map((c, j) => ({ label: c, value: fmt(v.means[j]) }))}
      caption="Each entity (a patient, a user, a device) has a centre drawn from one of two Gaussian classes and carries that class as its label; its rows scatter around the centre. Top: the folds of one dataset, rows ordered by entity, with thin lines between entities; group folds keep each entity whole, record-wise folds cut through them. Bottom: the accuracy of a k-nearest-neighbour classifier estimated three ways (record-wise 5-fold, group 5-fold, leave one group out), beside two true accuracies of the model fitted to all rows, one for new records of the entities it has seen and one for entities it has never seen, each dot one dataset and the larger dots their means. Record-wise cross-validation estimates the first; group 5-fold and leave-one-group-out estimate the second. With a small spread and k = 1, a record's nearest neighbour is a sibling from its own entity, and the record-wise estimate is far above the accuracy on new entities. Widen the spread, raise k or set one row per entity to close the gap."
    >
      <div className="flex flex-col gap-2">
        <FoldGrid
          splits={splits}
          n={entities * records}
          title={shown === 'group' ? 'group 5-fold' : 'record-wise 5-fold'}
          rowLabel="fold"
          boundaries={records > 1 ? boundaries : undefined}
          rowHeight={16}
        />
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
      </div>
    </FigureFrame>
  )
}
