import { useCallback } from 'react'
import { bars, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { item, max, mean, min, std, sum, tensor, type Value } from 'omai-engine/tensor'

/** PNA's aggregators of the incoming messages (Corso et al. 2020). */
type PnaAggregator = 'mean' | 'max' | 'min' | 'std' | 'sum'
const MAX = 5
const AGGREGATORS: PnaAggregator[] = ['mean', 'max', 'min', 'std', 'sum']
// The standard deviation is the population one (ddof 0), as PNA's sqrt(E[h²] − E[h]²) with ε = 0.
const REDUCE: Record<PnaAggregator, (h: Value) => Value> = { mean, max, min, std: (h) => std(h), sum }
const snap = (v: number) => Number((Math.round(v / 0.1) * 0.1).toFixed(1))
const ROW_A = chain(alongAxis('x', 1), inBox([-3, 3], [1, 1]))
const ROW_B = chain(alongAxis('x', 0), inBox([-3, 3], [0, 0]))

/**
 * The PNA aggregates of one node's neighbour features (the messages into the centre of a star whose leaves carry
 * the multiset), each times the amplification scaler log(d + 1)/δ when `scaled`, d the number of neighbours.
 */
function aggregates(values: number[], scaled: boolean, delta: number): number[] {
  const h = tensor(values)
  const scaler = scaled ? Math.log(values.length + 1) / delta : 1
  return AGGREGATORS.map((a) => item(REDUCE[a](h)) * scaler)
}

/** Two neighbourhoods of scalar features and the aggregators that tell them apart. */
export function AggregatorSeparation() {
  const { values: state, set } = useParams({
    na: 2,
    nb: 2,
    scaled: false as boolean,
    a: [-1, 1, 0.5, -0.5, 2] as number[],
    b: [-2, 2, 0.5, -0.5, 2] as number[],
  })
  const t = useTokens()
  const as = state.a.slice(0, state.na)
  const bs = state.b.slice(0, state.nb)
  // δ: the mean of log(d + 1) over the two receiving nodes, standing in for the training-set average.
  const delta = (Math.log(state.na + 1) + Math.log(state.nb + 1)) / 2
  // Two stars of at most five leaves: cheap enough to recompute on every drag.
  const r = { a: aggregates(as, state.scaled, delta), b: aggregates(bs, state.scaled, delta) }
  const separates = AGGREGATORS.filter((_, k) => Math.abs(r.a[k] - r.b[k]) > 1e-9)
  const aKey = as.join(',')
  const bKey = bs.join(',')
  const ra = r.a.join(',')
  const rb = r.b.join(',')

  const buildValues = useCallback(
    (fig: Figure) => {
      const row = (vs: readonly number[], y: number, prefix: string) => ({
        x: [...vs],
        y: vs.map(() => y),
        labels: vs.map((_, i) => `${prefix}${i + 1}`),
      })
      const ka = row(aKey.split(',').map(Number), 1, 'a')
      const kb = row(bKey.split(',').map(Number), 0, 'b')
      return cartesian(
        [
          lines([{ name: 'rows', x: [-3, 3, NaN, -3, 3], y: [1, 1, NaN, 0, 0], colour: t.muted, width: 1 }]),
          points([
            { name: 'node a', x: ka.x, y: ka.y, colour: t.tab0, size: 12 },
            { name: 'node b', x: kb.x, y: kb.y, colour: t.tab1, size: 12 },
          ]),
          points([
            { ...ka, symbol: 'none', labelPosition: 'top', labelOffset: [0, -6], labelColour: t.fg },
            { ...kb, symbol: 'none', labelPosition: 'top', labelOffset: [0, -6], labelColour: t.fg },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'neighbour feature', limits: [-3.2, 3.2] },
          y: { limits: [-0.6, 1.6], show: false },
        },
      )
    },
    // The rows as strings, so a drag that changes nothing does not rebuild.
    [aKey, bKey, t],
  )
  const buildAggregates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(AGGREGATORS, [
            { name: 'node a', values: ra.split(',').map(Number), colour: t.tab0 },
            { name: 'node b', values: rb.split(',').map(Number), colour: t.tab1 },
          ]),
        ],
        { figure: fig, y: { label: state.scaled ? 'scaled aggregate' : 'aggregate' } },
      ),
    [ra, rb, state.scaled, t],
  )
  const overlay = (
    <>
      <DraggablePoints
        points={as.map((v) => [v, 1] as const)}
        constrain={ROW_A}
        colour={t.tab0}
        labels={as.map((_, i) => `a${i + 1}`)}
        onChange={(pts) => set({ a: state.a.map((v, i) => (i < pts.length ? snap(pts[i][0]) : v)) })}
      />
      <DraggablePoints
        points={bs.map((v) => [v, 0] as const)}
        constrain={ROW_B}
        colour={t.tab1}
        labels={bs.map((_, i) => `b${i + 1}`)}
        onChange={(pts) => set({ b: state.b.map((v, i) => (i < pts.length ? snap(pts[i][0]) : v)) })}
      />
    </>
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which aggregators separate two neighbourhoods"
      controls={
        <>
          <NumberField
            label="neighbours of node a"
            value={state.na}
            onChange={(v) => set({ na: v })}
            min={1}
            max={MAX}
            step={1}
            integer
          />
          <NumberField
            label="neighbours of node b"
            value={state.nb}
            onChange={(v) => set({ nb: v })}
            min={1}
            max={MAX}
            step={1}
            integer
          />
          <Toggle
            label="multiply by the amplification scaler $\log(d + 1) / \delta$"
            value={state.scaled}
            onChange={(v) => set({ scaled: v })}
          />
        </>
      }
      readouts={[
        { label: 'node a: neighbours', value: as.map((v) => formatNumber(v)).join(', ') },
        { label: 'node b: neighbours', value: bs.map((v) => formatNumber(v)).join(', ') },
        { label: 'aggregators that separate them', value: separates.length > 0 ? separates.join(', ') : 'none' },
        { label: '$\\delta$', value: formatNumber(delta) },
      ]}
      caption="Top: the neighbour features of two nodes a (upper row) and b (lower row). Drag the points to change the features; the neighbour counts are typed above. Bottom: the mean, maximum, minimum, standard deviation and sum of each multiset. The default pair, {−1, 1} against {−2, 2}, has the same mean and sum but different extremes and spread. Set both counts to one and two equal values to see every degree-blind aggregator fail while the sum, or the mean times the amplification scaler, still separates them."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 120} narrowAspect={3} build={buildValues} overlay={overlay} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildAggregates} />
      </div>
    </FigureFrame>
  )
}
