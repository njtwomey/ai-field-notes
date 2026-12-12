/**
 * Dimensionality-reduction specimens on omai-engine: PCA axes of a 2-D cloud with a draggable query (`pca`), seven
 * embeddings of a Swiss roll (`pca`, `classicalMds`, SMACOF `mds`, `kernelPca`, `isomap`, `spectralEmbedding`,
 * `locallyLinearEmbedding`), and t-SNE and UMAP layouts stepped iteration by iteration (`tsneAlgorithm`,
 * `umapAlgorithm` through `iterate`, computed in slices with `useJob`).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { digitFont, swissRollEmbedding } from 'omai-engine/datasets'
import { pca } from 'omai-engine/decomposition'
import { multivariateNormal } from 'omai-engine/dists'
import { gram, kernelPca, rbfKernel } from 'omai-engine/kernels'
import {
  classicalMds,
  isomap,
  locallyLinearEmbedding,
  mds,
  spectralEmbedding,
  tsne,
  tsneAlgorithm,
  tsneSetup,
  umap,
  umapAlgorithm,
  umapSetup,
} from 'omai-engine/manifold'
import { pdist, squareform } from 'omai-engine/numerics/geometry'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { add, mul, toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, lines, points, vectorField, type PointSet } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useColourMode,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { interpolateColours, sequentialRamp } from 'omai-render/theme'
import { slot, useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

type Rows = number[][]
const fitRange = (v: readonly number[]): Range => niceRange(padRange(extentOf(v) ?? [0, 1], 0.05))

// ── PCA on 2-D data ─────────────────────────────────────────────────────────────────────────────────────────────

export function PcaSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ angle: 0.5, ratio: 0.3, qx: 2, qy: -1 })
  const { angle, ratio } = values
  const query: [number, number] = [values.qx, values.qy]
  const data = useMemo(() => {
    // A Gaussian with standard deviations 2 and 2·ratio along axes rotated by `angle`.
    const c = Math.cos(angle)
    const s = Math.sin(angle)
    const [a, b] = [4, 4 * ratio * ratio]
    const covariance = [
      [a * c * c + b * s * s, (a - b) * c * s],
      [(a - b) * c * s, a * s * s + b * c * c],
    ]
    return toArray(multivariateNormal([1, 0.5], { covariance }).sample(keyFromPath(0, 'lab/embed/pca'), [200])) as Rows
  }, [angle, ratio])
  const full = useMemo(() => pca.with({ nComponents: 2 }).fit({ x: data }), [data])
  const one = useMemo(() => pca.with({ nComponents: 1 }).fit({ x: data }), [data])
  const mean = full.params.mean
  const sd = full.params.explainedVariance.map(Math.sqrt)
  const score = (toArray(one.transform([query])) as Rows)[0][0]
  const back = (toArray(one.inverseTransform(one.transform([query]))) as Rows)[0]
  const build = useCallback(
    (fig: Figure) => {
      const tips = full.params.components.map((c, j): [number, number] => [
        mean[0] + 2 * sd[j] * c[0],
        mean[1] + 2 * sd[j] * c[1],
      ])
      return cartesian(
        [
          points([{ name: 'points', x: data.map((r) => r[0]), y: data.map((r) => r[1]), colour: t.muted, size: 5 }]),
          ...tips.map((tip, j) =>
            vectorField([{ from: [mean[0], mean[1]], to: tip, magnitude: 1 }], { colour: slot(t, j + 2), width: 2, head: 10 }),
          ),
          points(
            tips.map((tip, j) => ({
              name: `PC${j + 1}`,
              x: [tip[0]],
              y: [tip[1]],
              symbol: 'none',
              labels: [`PC${j + 1}`],
              labelOffset: [6, -10] as const,
              colour: slot(t, j + 2),
            })),
          ),
          lines([
            { name: 'projection', x: [query[0], back[0]], y: [query[1], back[1]], colour: t.tab1, dash: 'dashed' },
          ]),
          points([{ name: 'reconstruction', x: [back[0]], y: [back[1]], colour: t.tab1, size: 9 }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₀', limits: [-6, 6] }, y: { label: 'x₁', limits: [-6, 6] } },
      )
    },
    [data, full, mean, sd, query, back, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="PCA axes of a 2-D cloud"
      purpose="The principal axes are the eigenvectors of the sample covariance, found from the SVD of the centred data; projecting onto the first keeps the most variance a single direction can."
      controls={
        <ControlPanel title="the data" columns={2}>
          <NumberField label="orientation (rad)" value={angle} onChange={(v) => set({ angle: v })} min={-1.5} max={1.5} step={0.01} />
          <NumberField
            label="minor / major spread"
            value={ratio}
            onChange={(v) => set({ ratio: v })}
            min={0.05}
            max={1}
            step={0.01}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'explained variance ratio', value: full.params.explainedVarianceRatio.map((v) => v.toFixed(3)).join(', ') },
        { label: 'PC1 score of the query', value: formatValue(score) },
        { label: 'reconstruction error', value: formatValue(Math.hypot(query[0] - back[0], query[1] - back[1])) },
      ]}
      caption="Arrows run two standard deviations along each principal axis. Drag the query point: its projection onto PC1 (the one-component reconstruction) is joined to it by the segment, which is perpendicular to PC1. As the two spreads become equal the axes lose any preferred direction and the ratio tends to ½."
    >
      <div className="mx-auto max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[query]}
              labels={['query']}
              colour={t.tab1}
              constrain={inBox([-6, 6], [-6, 6])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ qx: p[0], qy: p[1] })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── Manifold learning on a Swiss roll ───────────────────────────────────────────────────────────────────────────

/**
 * n points of the Swiss roll (sklearn's make_swiss_roll with height 8): t = 1.5π(1 + 2u) along the spiral, a height
 * uniform on [0, 8], Gaussian noise of standard deviation 0.1 on every coordinate.
 */
function swissRoll(n: number): { x: Rows; t: number[] } {
  const t = toFlat(uniform(keyFromPath(0, 'lab/embed/roll', 't'), [n])).map((u) => 1.5 * Math.PI * (1 + 2 * u))
  const h = toFlat(uniform(keyFromPath(0, 'lab/embed/roll', 'height'), [n])).map((u) => 8 * u)
  const noise = mul(normal(keyFromPath(0, 'lab/embed/roll', 'noise'), [n, 3]), 0.1)
  return { x: toArray(add(swissRollEmbedding(t, h), noise)) as Rows, t }
}

const distances = (x: Rows) => toArray(squareform(pdist(x))) as Rows
const METHODS = {
  pca: { label: 'PCA', run: (x: Rows) => toArray(pca.with({ nComponents: 2 }).fit({ x }).transform(x)) as Rows },
  mds: { label: 'classical MDS', run: (x: Rows) => classicalMds(distances(x), 2).embedding },
  smacof: {
    label: 'metric MDS (SMACOF)',
    run: (x: Rows) => mds.with({ variant: 'metric', maxIter: 100 }).fit({ x }).params.embedding,
  },
  kpca: {
    label: 'kernel PCA (RBF, ℓ = 4)',
    run: (x: Rows) => toArray(kernelPca(gram(rbfKernel({ lengthScale: 4 }), x), { nComponents: 2 }).projections) as Rows,
  },
  isomap: { label: 'Isomap (k = 8)', run: (x: Rows) => isomap({ nNeighbors: 8 }).fit({ x }).params.embedding },
  eigenmaps: {
    label: 'Laplacian eigenmaps (k = 10)',
    // scikit-learn's neighbour count includes the point itself: 10 others are 11 here.
    run: (x: Rows) => spectralEmbedding({ nNeighbors: 11 }).fit({ x }).params.embedding,
  },
  lle: {
    label: 'LLE (k = 10)',
    run: (x: Rows) => locallyLinearEmbedding({ nNeighbors: 10 }).fit({ x }).params.embedding,
  },
} as const
type MethodName = keyof typeof METHODS
const METHOD_OPTIONS = (Object.keys(METHODS) as MethodName[]).map((value) => ({ value, label: METHODS[value].label }))
/** Colour bands along the roll: the points are drawn in this many sets, each one colour of the sequential ramp. */
const BANDS = 16

/** A range fixed when `key` changes and kept while it stays the same (aifn `hold: 'initial'` with a key). */
function useRangeAtKey(fit: Range, key: string): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  if (held.key !== key) {
    setHeld({ key, range: fit })
    return fit
  }
  return held.range
}

export function ManifoldSpecimen() {
  const mode = useColourMode()
  const { values, set } = useParams({ method: 'isomap' as MethodName })
  const method = values.method
  const data = useMemo(() => swissRoll(300), [])
  const embedded = useMemo(() => {
    const rows = METHODS[method].run(data.x)
    return { x: rows.map((r) => r[0]), y: rows.map((r) => r[1]) }
  }, [method, data])
  const bands = useMemo((): PointSet[] => {
    const ramp = sequentialRamp('blues', mode)
    const lo = Math.min(...data.t)
    const hi = Math.max(...data.t)
    const band = data.t.map((v) => Math.min(BANDS - 1, Math.floor((BANDS * (v - lo)) / Math.max(1e-6, hi - lo))))
    return Array.from({ length: BANDS }, (_, b) => {
      const idx = band.flatMap((v, i) => (v === b ? [i] : []))
      return {
        name: 'points',
        x: idx.map((i) => embedded.x[i]),
        y: idx.map((i) => embedded.y[i]),
        colour: interpolateColours(ramp, 0.25 + (0.75 * (b + 0.5)) / BANDS),
        size: 6,
      }
    }).filter((s) => s.x.length > 0)
  }, [data, embedded, mode])
  const xRange = useRangeAtKey(fitRange(embedded.x), method)
  const yRange = useRangeAtKey(fitRange(embedded.y), method)
  const build = useCallback(
    (fig: Figure) =>
      cartesian([points(bands)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: 'z₀', limits: xRange },
        y: { label: 'z₁', limits: yRange },
      }),
    [bands, xRange, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Unrolling a Swiss roll"
      purpose="Every method maps the 3-D roll to the plane; the colour is the position along the roll, which a method that follows the manifold spreads out in order."
      controls={<Select label="method" value={method} options={METHOD_OPTIONS} onChange={(m) => set({ method: m })} />}
      caption="Linear methods (PCA, classical and metric MDS on straight-line distances) flatten the roll onto itself and mix the colours. Isomap measures distances along the neighbour graph and unrolls it into a strip; Laplacian eigenmaps and LLE keep neighbourhoods but distort the strip's proportions."
    >
      <ResponsiveChart aspect={720 / 400} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}

// ── t-SNE and UMAP, step by step ────────────────────────────────────────────────────────────────────────────────

const NEIGHBOUR_METHODS = [
  { value: 'tsne', label: 't-SNE (exact)' },
  { value: 'umap', label: 'UMAP' },
] as const
type NeighbourMethod = (typeof NEIGHBOUR_METHODS)[number]['value']
const FRAMES = [
  { value: 'run', label: 'whole run' },
  { value: 'grow', label: 'grow only' },
  { value: 'step', label: 'each step' },
] as const
type Frame = (typeof FRAMES)[number]['value']
const DIGIT_NAMES = Array.from({ length: 8 }, (_, c) => `digit ${c}`)
const TSNE_ITERATIONS = 1000
const UMAP_EPOCHS = 200

/** Noisy 5 × 7 digit glyphs (35 values, the engine's digit font), classes 0 to 7: pixels flipped, then noise added. */
function glyphDigits(perClass: number, flip: number, noise: number, classes = 8): { x: Rows; y: number[] } {
  const font = toFlat(digitFont())
  const n = classes * perClass
  const u = toFlat(uniform(keyFromPath(0, 'lab/embed/digits', 'flips'), [n, 35]))
  const e = toFlat(normal(keyFromPath(0, 'lab/embed/digits', 'noise'), [n, 35]))
  const y = Array.from({ length: n }, (_, i) => Math.floor(i / perClass))
  const x = y.map((d, i) =>
    Array.from({ length: 35 }, (_, p) => {
      const ink = font[d * 35 + p]
      return (u[i * 35 + p] < flip ? 1 - ink : ink) + noise * e[i * 35 + p]
    }),
  )
  return { x, y }
}

type Layouts = { index: number[]; steps: Rows[]; cost: number[]; label: string }

/** Every 10th of 1000 exact t-SNE iterations, or every 2nd of 200 UMAP epochs, as a sliced generator. */
function* layouts(x: Rows, method: NeighbourMethod, perplexity: number, neighbours: number): Generator<number, Layouts> {
  const index: number[] = []
  const steps: Rows[] = []
  const cost: number[] = []
  if (method === 'tsne') {
    const h = { ...tsne.hyper, perplexity, init: 'random' as const, method: 'exact' as const, maxIter: TSNE_ITERATIONS }
    const setup = tsneSetup(x, h, keyFromPath(0, 'lab/tsne'))
    const algorithm = tsneAlgorithm(setup.p, setup.start, {
      learningRate: setup.learningRate,
      earlyExaggeration: h.earlyExaggeration,
      exaggerationIter: h.exaggerationIter,
    })
    for (const { t, state } of iterate(algorithm, { maxSteps: TSNE_ITERATIONS })) {
      if (t % 10 === 0) {
        index.push(t)
        steps.push(state.y)
        cost.push(state.kl)
        yield t / TSNE_ITERATIONS
      }
    }
    return { index, steps, cost, label: 'KL(P ‖ Q)' }
  }
  const h = { ...umap.hyper, nNeighbors: neighbours, nEpochs: UMAP_EPOCHS }
  const setup = umapSetup(x, h, keyFromPath(0, 'lab/umap'))
  const algorithm = umapAlgorithm(setup.weights, setup.start, {
    nEpochs: h.nEpochs,
    a: setup.a,
    b: setup.b,
    negativeSampleRate: h.negativeSampleRate,
    learningRate: h.learningRate,
  })
  for (const { t, state } of iterate(algorithm, { maxSteps: UMAP_EPOCHS, key: keyFromPath(0, 'lab/umap', 'layout') })) {
    if (t % 2 === 0) {
      index.push(t)
      steps.push(state.y)
      // The rate the epoch that reached step t used: α₀ (1 − (t − 1) / epochs), and α₀ at the start.
      cost.push(h.learningRate * (t === 0 ? 1 : 1 - (t - 1) / UMAP_EPOCHS))
      yield t / UMAP_EPOCHS
    }
  }
  return { index, steps, cost, label: 'learning rate' }
}

export function NeighbourEmbeddingSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    method: 'tsne' as NeighbourMethod,
    perplexity: 15,
    neighbours: 12,
    frame: 'run' as Frame,
  })
  const { method, frame, perplexity, neighbours } = values
  const data = useMemo(() => glyphDigits(18, 0.08, 0.15), [])
  const job = useJob<Layouts>({
    inputs: [method, perplexity, neighbours, data],
    stages: [
      {
        name: method === 'tsne' ? 't-SNE iterations' : 'UMAP epochs',
        run: () => layouts(data.x, method, perplexity, neighbours),
      },
    ],
  })
  const [last, setLast] = useState<Layouts | undefined>(undefined)
  if (job.result !== undefined && job.result !== last) setLast(job.result)
  const run = job.result ?? last
  const count = run?.steps.length ?? 1
  const pb = usePlayback(count, { fps: 30 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const k = Math.min(pb.frame, count - 1)
  const e = run?.steps[k]
  // The layout spreads out over the run (t-SNE starts at a spread of 1e-4), so refitting every frame makes the axes jump.
  // 'whole run' fixes them to the extent of every recorded step; 'grow' widens and never shrinks; 'step' refits.
  const runRange = useMemo((): Range => {
    let lo = Infinity
    let hi = -Infinity
    for (const rows of run?.steps ?? [])
      for (const r of rows) {
        lo = Math.min(lo, r[0], r[1])
        hi = Math.max(hi, r[0], r[1])
      }
    if (!Number.isFinite(lo)) return [-1, 1]
    const pad = 0.05 * (hi - lo || 1)
    return [lo - pad, hi + pad]
  }, [run])
  const stepRange = useMemo((): Range => fitRange(e ? e.flat() : [-1, 1]), [e])
  const key = `${method}:${perplexity}:${neighbours}`
  const grown = useHeldRange(stepRange, key)
  const limits = frame === 'run' ? runRange : frame === 'grow' ? grown : stepRange
  const running = job.phase === 'running'
  const build = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = e
        ? DIGIT_NAMES.map((name, c) => {
            const idx = data.y.flatMap((v, i) => (v === c ? [i] : []))
            return {
              name,
              x: idx.map((i) => e[i][0]),
              y: idx.map((i) => e[i][1]),
              colour: slot(t, c),
              size: 6,
              opacity: running ? 0.4 : 1,
            }
          })
        : []
      return cartesian(sets.length ? [points(sets)] : [lines([{ x: limits, y: limits, colour: 'transparent' }])], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: 'z₀', limits },
        y: { label: 'z₁', limits },
      })
    },
    [e, data, limits, running, t],
  )
  const stepName = method === 'tsne' ? 'iteration' : 'epoch'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="t-SNE and UMAP layouts, iteration by iteration"
      purpose="Both place points so that neighbours in the input stay neighbours in the plane: t-SNE by gradient descent on KL(P ‖ Q), UMAP by sampled attractive and repulsive moves on a fuzzy neighbour graph."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Choice label="method" value={method} options={NEIGHBOUR_METHODS} onChange={(m) => set({ method: m })} />
            {method === 'tsne' ? (
              <NumberField
                label="perplexity"
                value={perplexity}
                onChange={(v) => set({ perplexity: v })}
                min={3}
                max={40}
                step={1}
                integer
              />
            ) : (
              <NumberField
                label="neighbours"
                value={neighbours}
                onChange={(v) => set({ neighbours: v })}
                min={3}
                max={40}
                step={1}
                integer
              />
            )}
            <Choice label="axes frame" value={frame} options={FRAMES} onChange={(f) => set({ frame: f })} />
          </div>
          <Player
            controller={pb}
            stamp={(f) =>
              running ? `computing… ${Math.round(100 * job.progress)}%` : `${stepName} ${run?.index[Math.min(f, count - 1)] ?? 0}`
            }
          />
        </div>
      }
      readouts={[
        { label: stepName, value: String(run?.index[k] ?? '—') },
        { label: run?.label ?? 'cost', value: run ? formatValue(run.cost[k]) : '—' },
        { label: 'points', value: String(data.x.length) },
      ]}
      caption="Noisy 5 × 7 digit glyphs (35 dimensions), classes 0 to 7, coloured by digit. t-SNE's first 250 iterations exaggerate P, which pulls clusters apart early; UMAP starts from a spectral layout and its learning rate falls to zero. Press play from iteration 0 (the random or spectral start). The axes are fixed to the whole run's extent by default, so the layout's growth shows (t-SNE's tiny random start is a dot at first); “grow only” widens them as the layout spreads, and “each step” refits every frame, since only relative positions matter."
    >
      <div className="mx-auto max-w-2xl">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
