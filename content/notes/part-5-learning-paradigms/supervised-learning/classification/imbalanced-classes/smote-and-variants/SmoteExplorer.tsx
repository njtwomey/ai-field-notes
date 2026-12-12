import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { adasyn, borderlineSmote, type Resampler, smote } from 'omai-engine/learn/preprocessing'
import { cdist } from 'omai-engine/numerics/geometry'
import { Generator, keyFromPath } from 'omai-engine/random'
import { argmin, argsort, toArray, toFlat } from 'omai-engine/tensor'

type Pt = [number, number]
type Method = 'smote' | 'borderline' | 'adasyn'

const METHODS: { value: Method; label: string }[] = [
  { value: 'smote', label: 'SMOTE' },
  { value: 'borderline', label: 'Borderline-SMOTE' },
  { value: 'adasyn', label: 'ADASYN' },
]

/** Neighbourhood size over all real points, used by Borderline-SMOTE (m) and the noise, danger, safe readout. */
const M = 7

/**
 * A toy data set: a Gaussian majority, a minority split into two clusters, and two minority points that sit inside
 * the majority (label noise). Fixed seed, so the data never change; only the synthetic points do.
 */
function makeData() {
  const g = new Generator(5)
  const majority = toArray(g.normal([200, 2])) as Pt[]
  const a = toArray(g.normal([14, 2])) as Pt[]
  const b = toArray(g.normal([6, 2])) as Pt[]
  const minority: Pt[] = [
    ...a.map(([u, v]): Pt => [2.1 + 0.5 * u, 1.8 + 0.5 * v]),
    ...b.map(([u, v]): Pt => [-1.8 + 0.35 * u, 2.3 + 0.35 * v]),
    [0.2, -0.3],
    [-0.5, 0.4],
  ]
  return { majority, minority }
}

const { majority: MAJORITY, minority: MINORITY } = makeData()
const ALL: Pt[] = [...MAJORITY, ...MINORITY]
const LABELS = ALL.map((_, i) => (i < MAJORITY.length ? 0 : 1))

/** Majority count among each minority point's M nearest real neighbours (itself excluded). */
const MAJORITY_NEIGHBOURS: number[] = (() => {
  const order = toArray(argsort(cdist(MINORITY, ALL), 1)) as number[][]
  return order.map(
    (row, i) =>
      row
        .filter((j) => j !== MAJORITY.length + i)
        .slice(0, M)
        .filter((j) => j < MAJORITY.length).length,
  )
})()

function resampler(method: Method, k: number, target: number): Resampler {
  const samplingStrategy = { 1: target }
  if (method === 'borderline') return borderlineSmote({ samplingStrategy, kNeighbors: k, mNeighbors: M })
  if (method === 'adasyn') return adasyn({ samplingStrategy, kNeighbors: k })
  return smote({ samplingStrategy, kNeighbors: k })
}

/**
 * SMOTE, Borderline-SMOTE and ADASYN on a 2D toy set, from the engine's resamplers. Each synthetic point lies on the
 * segment from a minority point to one of its k nearest minority neighbours; the variants differ in which minority
 * points generate, and how many.
 */
export function SmoteExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({ k: 5, rate: 2, method: 'smote' as Method, seed: 1 })

  const result = useMemo(() => {
    const target = MINORITY.length * (1 + state.rate)
    const r = resampler(state.method, state.k, target).fitResample(
      { x: ALL, y: LABELS },
      { key: keyFromPath(0, state.seed) },
    )
    const rows = toArray(r.x) as Pt[]
    const synthetic = rows.slice(ALL.length)
    const base = r.synthetic ? Array.from(r.synthetic.base) : []
    const neighbour = r.synthetic ? Array.from(r.synthetic.neighbour) : []
    // A synthetic point intrudes when its nearest real point is a majority point.
    const nearestReal = synthetic.length > 0 ? toFlat(argmin(cdist(synthetic, ALL), 1)) : []
    const intruding = nearestReal.filter((j) => j < MAJORITY.length).length
    return { synthetic, base, neighbour, intruding }
  }, [state.seed, state.rate, state.method, state.k])

  const build = useCallback(
    (fig: Figure) => {
      const seg = {
        x: result.base.flatMap((b, i) => [ALL[b][0], ALL[result.neighbour[i]][0], Number.NaN]),
        y: result.base.flatMap((b, i) => [ALL[b][1], ALL[result.neighbour[i]][1], Number.NaN]),
      }
      return cartesian(
        [
          points([
            { name: 'majority', x: MAJORITY.map((p) => p[0]), y: MAJORITY.map((p) => p[1]), colour: t.tab0 },
            { name: 'minority', x: MINORITY.map((p) => p[0]), y: MINORITY.map((p) => p[1]), colour: t.tab1 },
            ...(result.synthetic.length > 0
              ? [
                  {
                    name: 'synthetic',
                    x: result.synthetic.map((p) => p[0]),
                    y: result.synthetic.map((p) => p[1]),
                    colour: t.tab2,
                  },
                ]
              : []),
          ]),
          ...(seg.x.length > 0 ? [lines([{ ...seg, colour: t.muted, width: 1, opacity: 0.7 }])] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-3.5, 4] },
          y: { label: 'x₂', limits: [-3, 4] },
        },
      )
    },
    [result, t],
  )

  const noise = MAJORITY_NEIGHBOURS.filter((m) => m === M).length
  const danger = MAJORITY_NEIGHBOURS.filter((m) => m >= M / 2 && m < M).length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Synthetic minority oversampling"
      caption={`Majority points, a minority class in two clusters, and two mislabelled minority points inside the majority. Each synthetic point is drawn uniformly on the grey segment from a minority point to one of its k nearest minority neighbours. Raise k and SMOTE starts interpolating between the two clusters and from the noisy points, across majority territory. Borderline-SMOTE generates only from minority points with at least half their ${M} nearest neighbours in the majority (but not all, which it treats as noise); ADASYN generates more where the majority share is higher, so it amplifies the noisy points.`}
      controls={
        <>
          <NumberField
            label="neighbours k"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={12}
            step={1}
            integer
            slider={false}
          />
          <NumberField
            label="synthetic points per minority point"
            value={state.rate}
            onChange={(v) => set({ rate: v })}
            min={1}
            max={5}
            step={1}
            integer
            slider={false}
          />
          <Select label="method" value={state.method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField label="seed" value={state.seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'synthetic points', value: String(result.synthetic.length) },
        { label: 'nearest real point is majority', value: String(result.intruding) },
        {
          label: 'minority points: noise, danger, safe',
          value: `${noise}, ${danger}, ${MINORITY.length - noise - danger}`,
        },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
