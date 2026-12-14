import { useCallback, useMemo } from 'react'
import {
  cartesian,
  contours,
  type Curve,
  heatmap,
  type Layer,
  lines,
  type PointSet,
  points,
  segments,
} from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { nearestIndex, useLastResult } from '../_shared/figure-helpers'
import type { QueryModel } from '../_shared/query-surrogate'
import { asGrid, boxSegments, MOONS_X, MOONS_Y } from '../_shared/rule-boxes'
import type { QueryInput, QueryResult } from './queries.stage'

const MODELS = [
  { value: 'marginals', label: 'per-feature densities (TREPAN)' },
  { value: 'joint', label: 'joint density' },
] as const

/** At most this many queries are drawn on the map. */
const SHOWN = 1200

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')

/**
 * Pedagogical extraction from a network on two moons: the network's class-1 probability with the queries and the
 * extracted tree's leaves at the chosen budget, and the tree's fidelity against the number of rows it is grown on.
 */
export function QueryExtraction() {
  const t = useTokens()
  const { values, set } = useParams({
    budget: 800,
    model: 'marginals' as QueryModel,
    nTrain: 60,
    depth: 6,
    noise: 0.25,
    epochs: 300,
    rate: 0.01,
    seed: 1,
  })
  const { budget, model, nTrain, depth, noise, epochs, rate, seed } = values

  const stages = useMemo(() => {
    const input: QueryInput = { nTrain, noise, depth, model, epochs, rate, seed }
    return [
      contentStage<undefined, QueryResult>({
        name: 'querying the network',
        module: 'rule-extraction-from-neural-networks/queries',
        fn: 'extractByQueries',
        input: () => input,
      }),
    ]
  }, [nTrain, noise, depth, model, epochs, rate, seed])
  const job = useJob<QueryResult>({ stages, inputs: [nTrain, noise, depth, model, epochs, rate, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const budgets = result ? result.budgets : []
  const k =
    budgets.length > 0
      ? nearestIndex(
          budgets.map((b) => b.budget),
          budget,
        )
      : -1
  const chosen = k >= 0 ? budgets[k] : undefined
  const n0 = result ? result.train.y.length : nTrain
  const largest = budgets.length > 0 ? budgets[budgets.length - 1].budget : 6400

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
      if (result && chosen) {
        const m = Math.min(chosen.budget, SHOWN)
        if (m > 0)
          sets.push({ name: 'queries', x: result.qx.slice(0, m), y: result.qy.slice(0, m), colour: t.muted, size: 2.5 })
        for (const c of [0, 1]) {
          const idx = result.train.y.flatMap((v, i) => (v === c ? [i] : []))
          if (idx.length > 0)
            sets.push({
              name: `training rows, class ${c}`,
              x: idx.map((i) => result.train.x[i][0]),
              y: idx.map((i) => result.train.x[i][1]),
              colour: c === 1 ? t.tab1 : t.tab0,
              size: 6,
            })
        }
      }
      if (sets.length > 0) layers.push(points(sets))
      if (chosen) {
        for (const c of [0, 1]) {
          const segs = chosen.boxes.filter((b) => b.label === c).flatMap((b) => boxSegments(b, MOONS_X, MOONS_Y))
          if (segs.length > 0)
            layers.push(
              segments(segs, { name: `tree leaves, class ${c}`, colour: c === 1 ? t.tab1 : t.tab0, width: 1.5 }),
            )
        }
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: MOONS_X },
        y: { label: 'x₂', limits: MOONS_Y },
      })
    },
    [result, field, chosen, stale, t],
  )

  const buildCurve = useCallback(
    (fig: Figure) => {
      const xs = budgets.map((b) => n0 + b.budget)
      const curves: Curve[] = [
        { name: 'fidelity on data draws', x: xs, y: budgets.map((b) => b.fidelityData), colour: t.tab2, width: 2 },
        {
          name: 'fidelity over the window',
          x: xs,
          y: budgets.map((b) => b.fidelityWindow),
          colour: t.tab4,
          width: 2,
        },
      ]
      const low = Math.min(0.8, ...budgets.map((b) => Math.min(b.fidelityData, b.fidelityWindow)))
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'rows the tree is grown on (training rows + queries)', scale: 'log', limits: [n0, n0 + largest] },
        y: { label: 'fidelity to the network', limits: [Math.floor(low * 20) / 20, 1] },
      })
    },
    [budgets, n0, largest, t],
  )

  return (
    <FigureFrame
      readouts={[
        {
          label: 'rows the tree sees',
          value: chosen ? `${n0} training + ${chosen.budget} queries` : '—',
          group: chosen ? `${chosen.budget} queries` : 'queries',
        },
        {
          label: 'leaves (rules) of the first tree',
          value: chosen ? String(chosen.boxes.length) : '—',
          group: chosen ? `${chosen.budget} queries` : 'queries',
        },
        {
          label: 'fidelity on data draws',
          value: fmt(chosen?.fidelityData),
          group: chosen ? `${chosen.budget} queries` : 'queries',
        },
        {
          label: 'fidelity over the window',
          value: fmt(chosen?.fidelityWindow),
          group: chosen ? `${chosen.budget} queries` : 'queries',
        },
        {
          label: 'accuracy of the network',
          value: fmt(result?.netAccuracy),
          group: chosen ? `${chosen.budget} queries` : 'queries',
        },
      ]}
      width="fill"
      height="auto"
      title="Extracting a tree from a network by querying it"
      caption={`The network (two hidden layers of 16 tanh units, Adam) is trained on a few noisy two-moons rows; its probability of class 1 shades the map and its decision boundary is the ink curve. The extraction never looks inside it. A kernel density model of the training inputs generates query points (grey), the network labels them and the training rows, and a CART tree of the chosen depth is grown on all of them; its leaves are the boxes, coloured by the class they predict. TREPAN's input model samples each feature from its own density, ignoring their dependence, so its queries fill the whole box around the moons; the joint density keeps them near the data. Right: the tree's fidelity, on fresh draws from the data distribution (green) and on uniform points over the window (pink), against the number of rows it is grown on, averaged over three query samples. Drag the vertical line, or type a budget, to choose the number of queries. With no queries the deep splits rest on a handful of rows; queries let every split be chosen on many points, and fidelity climbs.${stale ? ` (Computing: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="queries"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={0}
            max={6400}
            integer
            ladder={[0, 400, 3200]}
          />
          <Select label="query model" value={model} options={MODELS} onChange={(v) => set({ model: v })} />
          <NumberField
            label="training rows"
            value={nTrain}
            onChange={(v) => set({ nTrain: v })}
            min={20}
            max={300}
            integer
            ladder={[40, 60, 150]}
          />
          <NumberField
            label="tree depth"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={2}
            max={10}
            integer
            ladder={[4, 6, 8]}
          />
          <NumberField
            label="moons noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={0.5}
            step={0.01}
            ladder={[0.15, 0.25, 0.35]}
          />
          <NumberField
            label="training epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={10}
            max={1000}
            integer
            ladder={[100, 300, 600]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={0.1}
            step={0.001}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={1.45} build={buildMap} />
          <ResponsiveChart
            className="min-w-0"
            aspect={1.45}
            build={buildCurve}
            overlay={
              chosen ? (
                <DraggableLine
                  colour={t.tab3}
                  axis="x"
                  value={n0 + chosen.budget}
                  onChange={(x) =>
                    set({
                      budget:
                        budgets[
                          nearestIndex(
                            budgets.map((b) => Math.log(n0 + b.budget)),
                            Math.log(Math.max(n0, x)),
                          )
                        ].budget,
                    })
                  }
                  min={n0}
                  max={n0 + largest}
                  label="queries"
                />
              ) : undefined
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
