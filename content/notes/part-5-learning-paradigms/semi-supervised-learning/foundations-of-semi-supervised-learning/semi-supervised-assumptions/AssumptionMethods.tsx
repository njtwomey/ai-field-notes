import { useCallback, useMemo, useState } from 'react'
import { generate } from 'omai-engine/data'
import { circles, makeBlobs, moons, spirals } from 'omai-engine/datasets'
import { gaussianMixture } from 'omai-engine/mixture'
import { kNearest } from 'omai-engine/numerics/spatial'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import {
  centredField,
  clusterThenLabel,
  fourierFeatures,
  harmonicExtension,
  harmonicScores,
  pointAffinity,
  predictionGrid,
  selfTrainedLogistic,
} from '../_shared/models'

const N = 200
const NEIGHBOURS = 8
const NX = 41
const NY = 31
const X_RANGE: [number, number] = [-1.8, 1.8]
const Y_RANGE: [number, number] = [-1.3, 1.3]
const GRID = predictionGrid(X_RANGE, Y_RANGE, NX, NY)
// Self-training: a smooth nonlinear classifier (logistic regression on 40 random Fourier features), adding the 10 most
// confident points of each class per round and keeping them (Blum and Mitchell's form), so the classes stay balanced.
const FEATURES = fourierFeatures(40, 0.5, 2)
const SELF_TRAINING = { l2: 1e-3, perClass: 10, rounds: 12 }

type DataKey = 'moons' | 'blobs' | 'circles' | 'spirals'
const DATA: { value: DataKey; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'blobs', label: 'two blobs' },
  { value: 'circles', label: 'two circles' },
  { value: 'spirals', label: 'two spirals' },
]
/** Each data set's default noise sd, its upper bound and default graph kernel width σ. */
const CASES: Record<DataKey, { noise: number; noiseMax: number; width: number }> = {
  moons: { noise: 0.1, noiseMax: 0.5, width: 0.1 },
  blobs: { noise: 0.3, noiseMax: 1.2, width: 0.25 },
  circles: { noise: 0.05, noiseMax: 0.3, width: 0.1 },
  spirals: { noise: 0.03, noiseMax: 0.2, width: 0.1 },
}
const CASE_DEFAULTS = Object.fromEntries(
  (Object.keys(CASES) as DataKey[]).flatMap((k) => [
    [`${k}.noise`, CASES[k].noise],
    [`${k}.width`, CASES[k].width],
  ]),
)

/** Each data set's starting positions of the two labelled points (class 0, class 1). */
const START: Record<DataKey, [[number, number], [number, number]]> = {
  moons: [
    [-1.5, -0.25],
    [1.5, 0.25],
  ],
  blobs: [
    [-0.6, 0.6],
    [1.2, 0.3],
  ],
  circles: [
    [1, 0],
    [0.5, 0],
  ],
  spirals: [
    [-1, 0],
    [1, 0],
  ],
}

type Method = 'none' | 'cluster' | 'low-density' | 'graph'
const METHODS: { value: Method; label: string }[] = [
  { value: 'none', label: 'none: nearest labelled point' },
  { value: 'cluster', label: 'cluster: Gaussian mixture, then label' },
  { value: 'low-density', label: 'low density: self-training' },
  { value: 'graph', label: 'manifold: label propagation' },
]

/** The data set, centred in the plotting box: inputs as rows and classes. */
function makeData(key: DataKey, noise: number, seed: number): { rows: number[][]; y: number[] } {
  const k = keyFromPath(0, seed)
  const d =
    key === 'blobs'
      ? makeBlobs(k, {
          centers: [
            [-0.8, 0],
            [0.8, 0],
          ],
          counts: [N / 2, N / 2],
          sd: Math.max(noise, 1e-3),
        }).data
      : key === 'moons'
        ? generate(moons, { knobs: { n: N, noise }, key: k }).data
        : key === 'circles'
          ? generate(circles, { knobs: { n: N, factor: 0.5, noise }, key: k }).data
          : generate(spirals, { knobs: { n: N, arms: 2, turns: 1, noise: Math.max(noise, 0.005) }, key: k }).data
  const rows = toArray(d.x) as number[][]
  return { rows: key === 'moons' ? rows.map(([a, b]) => [a - 0.5, b - 0.25]) : rows, y: toFlat(d.y) }
}

/** Unlabelled accuracy of a row-major two-class probability matrix (a point with no class counts as wrong). */
function accuracy(probs: ArrayLike<number> | null, y: number[], unlabelled: number[]): number {
  if (!probs) return NaN
  let right = 0
  for (const i of unlabelled) {
    const p = probs[2 * i + 1]
    if (p !== 0.5 && (p > 0.5 ? 1 : 0) === y[i]) right++
  }
  return right / unlabelled.length
}

/** Two-class probabilities, row-major, from hard labels (class 1 → (0, 1); −1 → (½, ½)). */
function fromLabels(labels: ArrayLike<number>): Float64Array {
  const out = new Float64Array(2 * labels.length)
  for (let i = 0; i < labels.length; i++) {
    const c = labels[i]
    out[2 * i] = c < 0 ? 0.5 : 1 - c
    out[2 * i + 1] = c < 0 ? 0.5 : c
  }
  return out
}

/** Flatten n × 2 scores to row-major probabilities (a row of zeros becomes ½, ½). */
function flatScores(rows: number[][]): Float64Array {
  const out = new Float64Array(2 * rows.length)
  rows.forEach((r, i) => {
    const total = r[0] + r[1]
    out[2 * i] = total > 0 ? r[0] / total : 0.5
    out[2 * i + 1] = total > 0 ? r[1] / total : 0.5
  })
  return out
}

/**
 * Four data sets, two labelled points, and four methods that each rest on one semi-supervised assumption: where each
 * method puts the boundary, and how many unlabelled points it labels correctly.
 */
export function AssumptionMethods() {
  const t = useTokens()
  const { values, set } = useParams({ data: 'moons' as DataKey, method: 'graph' as Method, seed: 3 })
  const knobs = useParams<Record<string, number>>(CASE_DEFAULTS)
  const key = values.data
  const noise = knobs.values[`${key}.noise`] ?? CASES[key].noise
  const width = knobs.values[`${key}.width`] ?? CASES[key].width
  const { method, seed } = values

  const [anchors, setAnchors] = useState(START)
  const anchor = anchors[key]

  const data = useMemo(() => {
    const d = makeData(key, noise, seed)
    return { ...d, px: d.rows.map((r) => r[0]), py: d.rows.map((r) => r[1]) }
  }, [key, noise, seed])

  // The labelled point of each class is the point of that class nearest its handle.
  const labelled = useMemo(
    () =>
      ([0, 1] as const).map((c) => {
        let best = -1
        let bestD = Infinity
        data.rows.forEach((r, i) => {
          if (data.y[i] !== c) return
          const d = (r[0] - anchor[c][0]) ** 2 + (r[1] - anchor[c][1]) ** 2
          if (d < bestD) {
            bestD = d
            best = i
          }
        })
        return best
      }),
    [data, anchor],
  )
  const labels = useMemo(() => {
    const l = data.y.map(() => -1)
    labelled.forEach((i, c) => (l[i] = c))
    return l
  }, [data, labelled])
  const unlabelled = useMemo(() => data.y.map((_, i) => i).filter((i) => labels[i] < 0), [data, labels])

  // The mixture is fitted to all inputs and never sees a label; only the naming of its components does.
  const mixture = useMemo(() => {
    const model = gaussianMixture.with({ nComponents: 2 }).fit({ x: data.rows }, { key: keyFromPath(0, seed) })
    return {
      onData: toArray(model.predictProba(data.rows)) as number[][],
      onGrid: toArray(model.predictProba(GRID.rows)) as number[][],
    }
  }, [data, seed])

  const fast = useMemo(() => {
    // The labelled points are in class order, so the index of the nearest one is its class.
    const L = labelled.map((i) => data.rows[i])
    const none = {
      data: fromLabels(toFlat(kNearest(L, data.rows, 1).indices)),
      grid: fromLabels(toFlat(kNearest(L, GRID.rows, 1).indices)),
    }
    const cluster = {
      data: clusterThenLabel(mixture.onData, labels, mixture.onData, 2),
      grid: clusterThenLabel(mixture.onData, labels, mixture.onGrid, 2),
    }
    return { none, cluster }
  }, [data, labelled, labels, mixture])

  // Harmonic label propagation on a k-NN graph, extended to the grid by kernel averaging of the node scores.
  const graph = useMemo(() => {
    try {
      const gamma = 1 / (2 * width * width)
      const scores = harmonicScores(pointAffinity(data.rows, gamma, NEIGHBOURS), labels)
      if (!scores.every((r) => r.every(Number.isFinite))) return null
      const ext = harmonicExtension(data.rows, scores, GRID.points, gamma, NEIGHBOURS)
      return { data: flatScores(scores), grid: flatScores(ext) }
    } catch {
      // The kernel is so narrow that the graph's linear system is singular to working precision.
      return null
    }
  }, [data, labels, width])

  const selfTrained = useMemo(
    () => selfTrainedLogistic(FEATURES, data.rows, labels, GRID.rows, SELF_TRAINING),
    [data, labels],
  )

  const results: Record<Method, { data: ArrayLike<number>; grid: ArrayLike<number> } | null> = {
    none: fast.none,
    cluster: fast.cluster,
    'low-density': selfTrained,
    graph,
  }
  const shown = results[method]
  const acc = (m: Method) => accuracy(results[m]?.data ?? null, data.y, unlabelled)

  const surface = useMemo(() => {
    if (!shown) return []
    const z = centredField(shown.grid, NX, NY)
    return [
      heatmap(z, {
        x: GRID.gx,
        y: GRID.gy,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
        centre: 0,
        range: [-0.5, 0.5],
        label: '$P(\\text{class } 1) - \\tfrac{1}{2}$',
        opacity: 0.5,
      }),
      contours(z, { x: GRID.gx, y: GRID.gy, levels: [0], colour: t.fg, labels: false }),
    ]
  }, [shown, t])

  const build = useCallback(
    (fig: Figure) => {
      const slot = [t.tab0, t.tab1]
      const byClass = [0, 1].map((c) => unlabelled.filter((i) => data.y[i] === c))
      return cartesian(
        [
          ...surface,
          points([
            ...byClass.flatMap((rows, c) =>
              rows.length > 0
                ? [
                    {
                      name: `class ${c}, unlabelled`,
                      x: rows.map((i) => data.px[i]),
                      y: rows.map((i) => data.py[i]),
                      colour: slot[c],
                      size: 5,
                    },
                  ]
                : [],
            ),
            ...labelled.map((i, c) => ({
              name: `class ${c}, labelled`,
              x: [data.px[i]],
              y: [data.py[i]],
              colour: slot[c],
              symbol: 'diamond',
              size: 14,
            })),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      )
    },
    [surface, unlabelled, labelled, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four assumptions on four data sets"
      caption="Two hundred points, of which one per class is labelled (large markers). Small markers show the true class of the unlabelled points; the shading is the chosen method's $P(\text{class } 1) - \tfrac{1}{2}$, with its boundary in ink. Drag either labelled point: it snaps to the nearest point of its class. With no assumption the boundary is the perpendicular bisector of the two labels. The Gaussian mixture is fitted to all points without labels, and the labels only name its two components; it succeeds when each class is one Gaussian-shaped cluster. Self-training grows the labelled set ten points per class per round and pulls the boundary into gaps. Label propagation spreads the labels along a graph that joins each point to its 8 nearest neighbours, so it follows any connected dense region. Raise the noise to close the gaps: every assumption then stops holding."
      controls={
        <>
          <Select label="data set" value={key} options={DATA} onChange={(v) => set({ data: v })} />
          <NumberField
            label="noise sd"
            value={noise}
            onChange={(v) => knobs.set({ [`${key}.noise`]: v })}
            min={0}
            max={CASES[key].noiseMax}
            ladder={[1 / 2, 1, 2, 3].map((f) => CASES[key].noise * f)}
          />
          <NumberField
            label="graph kernel width $\sigma$"
            value={width}
            onChange={(v) => knobs.set({ [`${key}.width`]: v })}
            min={0.01}
            max={1}
            ladder={[0.05, 0.1, 0.2, 0.4]}
          />
          <Select label="assumption used" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'no assumption', value: formatNumber(acc('none')) },
        { label: 'cluster', value: formatNumber(acc('cluster')) },
        { label: 'low density', value: formatNumber(acc('low-density')) },
        { label: 'manifold', value: graph ? formatNumber(acc('graph')) : 'graph singular' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 380}
        narrowAspect={1.3}
        build={build}
        overlay={
          <>
            {labelled.map((i, c) => (
              <DraggablePoints
                key={c}
                points={[[data.px[i], data.py[i]]]}
                labels={[`label ${c}`]}
                colour={c === 0 ? t.tab0 : t.tab1}
                onChange={(p) => {
                  const q = p[0]
                  if (!q) return
                  const at: [number, number] = [q[0], q[1]]
                  setAnchors((a) => ({ ...a, [key]: c === 0 ? [at, a[key][1]] : [a[key][0], at] }))
                }}
              />
            ))}
          </>
        }
      />
    </FigureFrame>
  )
}
