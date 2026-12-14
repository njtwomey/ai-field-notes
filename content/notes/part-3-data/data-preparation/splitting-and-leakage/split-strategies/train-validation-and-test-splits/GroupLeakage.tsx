import { useCallback, useMemo } from 'react'
import { cartesian, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { kNeighboursClassifier } from 'omai-engine/learn'
import { crossValidate, groupKFold, kFold } from 'omai-engine/learn/model-selection'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const PANEL = 280
const NEW_ENTITIES = 200
const ESTIMATES = ['random 5-fold', 'grouped 5-fold', 'new entities']
const BASE = 0.4
const WIDTH = 0.8

/**
 * `entities` entities with `records` rows each. Each entity has a centre in the plane and one label, positive when its
 * first coordinate plus unit noise is above 0; its rows scatter around the centre with standard deviation `spread`.
 */
function entityData(path: readonly (string | number)[], entities: number, records: number, spread: number) {
  const draw = (part: string) => new Generator(keyFromPath(0, ...path, part))
  const centre = draw('centre').normal([entities, 2]).data
  const noise = draw('label').normal([entities]).data
  const jitter = draw('rows').normal([entities * records, 2]).data
  const n = entities * records
  const x: number[][] = []
  const y: number[] = []
  const groups: number[] = []
  for (let i = 0; i < n; i++) {
    const e = Math.floor(i / records)
    x.push([centre[2 * e] + spread * jitter[2 * i], centre[2 * e + 1] + spread * jitter[2 * i + 1]])
    y.push(centre[2 * e] + noise[e] > 0 ? 1 : 0)
    groups.push(e)
  }
  return { x, y, groups, n }
}

/** Random and grouped cross-validation of a nearest-neighbour classifier on rows that come in entities. */
export function GroupLeakage() {
  const { values, set } = useParams({ entities: 40, records: 6, spread: 0.05, k: 1, seed: 1 })
  const { entities, records, spread, k, seed } = values
  const view = useMemo(() => {
    const s = `group-leakage/${seed}`
    const d = entityData([s, 'train'], entities, records, spread)
    const data = { x: d.x, y: d.y }
    const model = kNeighboursClassifier({ nNeighbors: k })
    const options = { scoring: 'accuracy' as const, groups: d.groups, key: keyFromPath(0, s, 'cv') }
    const scores = [kFold(5, { shuffle: true }), groupKFold(5)].map((cv) => {
      try {
        return crossValidate(model, data, { ...options, cv }).mean.accuracy
      } catch {
        return NaN
      }
    })
    // The accuracy the procedure actually has: train on all rows, test on rows of entities never seen.
    const fresh = entityData([s, 'new'], NEW_ENTITIES, Math.max(records, 1), spread)
    const fitted = model.fit(data)
    const predicted = toFlat(fitted.predict(fresh.x))
    const truth = predicted.filter((p, i) => p === fresh.y[i]).length / fresh.n
    const xs = d.x.map((r) => r[0])
    const ys = d.x.map((r) => r[1])
    const pos = Array.from({ length: d.n }, (_, i) => i).filter((i) => d.y[i] === 1)
    const neg = Array.from({ length: d.n }, (_, i) => i).filter((i) => d.y[i] === 0)
    return {
      estimates: [...scores, truth],
      pos: { x: pos.map((i) => xs[i]), y: pos.map((i) => ys[i]) },
      neg: { x: neg.map((i) => xs[i]), y: neg.map((i) => ys[i]) },
    }
  }, [entities, records, spread, k, seed])
  const t = useTokens()
  const buildRows = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(view.neg.x.length > 0
            ? [points([{ name: 'negative', x: view.neg.x, y: view.neg.y, colour: t.tab0 }])]
            : []),
          ...(view.pos.x.length > 0
            ? [points([{ name: 'positive', x: view.pos.x, y: view.pos.y, colour: t.tab1 }])]
            : []),
        ],
        {
          figure: fig,
          title: 'rows',
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-4, 4] },
          y: { label: '$x_2$', limits: [-4, 4] },
        },
      ),
    [view, t],
  )
  const buildEstimates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons(
            view.estimates.flatMap((h, i) =>
              Number.isFinite(h)
                ? [
                    {
                      name: 'accuracy',
                      colour: t.tab2,
                      opacity: 1,
                      edges: false,
                      points: [
                        [i - WIDTH / 2, BASE],
                        [i + WIDTH / 2, BASE],
                        [i + WIDTH / 2, h],
                        [i - WIDTH / 2, h],
                      ] as [number, number][],
                    },
                  ]
                : [],
            ),
          ),
        ],
        {
          figure: fig,
          title: 'estimated accuracy',
          x: {
            limits: [-0.5, 2.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (ESTIMATES[v] ?? '') : ''),
          },
          y: { label: 'accuracy', limits: [0.4, 1] },
        },
      ),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random splits of grouped rows overstate accuracy"
      caption={`Left: rows from entities (patients, users, devices). Each entity has a centre and one label, and its rows scatter around the centre; the label depends on the first coordinate plus noise, so the best possible accuracy on a new entity is well below 1. Right: the accuracy of a k-nearest-neighbour classifier estimated three ways: by random 5-fold cross-validation, by grouped 5-fold cross-validation (each entity wholly in one fold), and by training on all rows and testing on ${NEW_ENTITIES} entities never seen. Widen the spread, set one row per entity or raise $k$ to see the gap between the random estimate and the other two shrink.`}
      controls={
        <>
          <NumberField
            label="entities"
            value={entities}
            onChange={(v) => set({ entities: v })}
            min={10}
            max={100}
            integer
            ladder={[20, 40, 80]}
          />
          <NumberField
            label="rows per entity"
            value={records}
            onChange={(v) => set({ records: v })}
            min={1}
            max={12}
            integer
            ladder={[1, 3, 6, 10]}
          />
          <NumberField
            label="spread of an entity’s rows"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0.01}
            max={1}
            step={0.01}
          />
          <NumberField
            label="neighbours $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={25}
            integer
            ladder={[1, 5, 15]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={ESTIMATES.map((name, i) => ({ label: name, value: formatNumber(view.estimates[i] ?? NaN) }))}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildRows} />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildEstimates} />
      </div>
    </FigureFrame>
  )
}
