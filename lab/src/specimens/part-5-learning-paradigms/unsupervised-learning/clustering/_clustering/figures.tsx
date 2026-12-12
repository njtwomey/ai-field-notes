/**
 * Clustering specimens on omai-engine's `cluster` and `mixture` modules: Lloyd's algorithm stepped from centroids the
 * reader places (`lloydAlgorithm`), EM for a Gaussian mixture (`gaussianEmAlgorithm`), the dendrogram of
 * agglomerative merges with a cut (`linkageMatrix`, `cutTree`), DBSCAN with the OPTICS reachability plot (`dbscan`,
 * `opticsOrdering`) and spectral clustering against k-means (`spectralClusteringEmbedding` + `kMeans`).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  affinityMatrix,
  cutTree,
  dbscan,
  kMeans,
  linkageMatrix,
  lloydAlgorithm,
  opticsOrdering,
  spectralClusteringEmbedding,
} from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { circles, makeBlobs, moons } from 'omai-engine/datasets'
import { connectedComponents, fromAdjacency, normalisedLaplacian } from 'omai-engine/graph'
import { componentLabels, gaussianEmAlgorithm } from 'omai-engine/mixture'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { eigvalsh } from 'omai-engine/numerics/linalg'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, histogram, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { slot, type Vec2 } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

type Rows = number[][]
const columns = (x: Rows) => ({ x0: x.map((r) => r[0]), x1: x.map((r) => r[1]) })
const MARKERS = ['circle', 'rect', 'triangle', 'diamond', 'pin', 'arrow', 'roundRect', 'circle']

/** One point set per group (aifn `Points group groupNames`): group g in palette slot g; empty groups skipped. */
function grouped(t: Tokens, x: number[], y: number[], group: ArrayLike<number>, names: readonly string[], size = 7) {
  return names
    .map((name, g): PointSet => {
      const idx = x.flatMap((_, i) => (group[i] === g ? [i] : []))
      return {
        name,
        x: idx.map((i) => x[i]),
        y: idx.map((i) => y[i]),
        colour: slot(t, g),
        symbol: MARKERS[g % MARKERS.length],
        size,
      }
    })
    .filter((s) => (s.x as number[]).length > 0)
}

/** Four blobs of unequal spread: the data of the centroid and mixture figures. */
const blobData = (): Rows =>
  toArray(
    makeBlobs(keyFromPath(0, 'lab/cluster/blobs'), {
      centers: [
        [-3, -2],
        [2.5, -2.5],
        [0, 2.5],
        [4, 2],
      ],
      counts: [60, 60, 50, 40],
      sd: [0.8, 1.1, 0.7, 0.5],
    }).data.x,
  ) as Rows

// ── k-means ───────────────────────────────────────────────────────────────────────────────────────────────────────

const START: Vec2[] = [
  [-1, 4],
  [0, 3.5],
  [1, 4],
  [2, 3.5],
]
const KMEANS_STEPS = 50
const KMEANS_NAMES = ['cluster 0', 'cluster 1', 'cluster 2', 'cluster 3']

export function KMeansSpecimen() {
  const t = useTokens()
  const data = useMemo(() => blobData(), [])
  const cols = useMemo(() => columns(data), [data])
  const [start, setStart] = useState<Vec2[]>(START)
  // State 0 is the start with its first assignment; each later state is one Lloyd step.
  const run = useMemo(
    () => Array.from(iterate(lloydAlgorithm(data, start), { maxSteps: KMEANS_STEPS }), (s) => s.state),
    [data, start],
  )
  const pb = usePlayback(run.length, { fps: 2 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const k = Math.min(pb.frame, run.length - 1)
  const state = run[k]
  const best = useMemo(
    () =>
      kMeans.with({ nClusters: 4, nInit: 10 }).fit({ x: data }, { key: keyFromPath(0, 'lab/kmeans'), explain: false })
        .params.inertia,
    [data],
  )
  const empty = state.centres.flatMap((_, j) => (state.labels.includes(j) ? [] : [j]))
  const converged = k === run.length - 1 && run.length - 1 < KMEANS_STEPS
  const build = useCallback(
    (fig: Figure) => {
      const paths = run.slice(0, k + 1).map((s) => s.centres)
      const tracks: Curve[] = [0, 1, 2, 3].map((j) => ({
        name: `centroid path ${j}`,
        x: paths.map((p) => p[j][0]),
        y: paths.map((p) => p[j][1]),
        colour: slot(t, j),
        markers: true,
        width: 1.5,
      }))
      return cartesian(
        [
          points(grouped(t, cols.x0, cols.x1, state.labels, KMEANS_NAMES, 6)),
          lines(tracks),
          points([
            {
              name: 'centroids',
              x: state.centres.map((c) => c[0]),
              y: state.centres.map((c) => c[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₀', limits: [-6, 7] }, y: { label: 'x₁', limits: [-6, 6] } },
      )
    },
    [run, k, state, cols, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Lloyd's algorithm from centroids you place"
      purpose="Each step moves every centroid to the mean of its points, then reassigns every point to its nearest centroid; the inertia never rises, but where it settles depends on the start."
      playback={pb}
      controls={<Player controller={pb} stamp={(f) => `step ${Math.min(f, run.length - 1)} of ${run.length - 1}`} />}
      readouts={[
        { label: 'step', value: `${k} of ${run.length - 1}` },
        { label: 'inertia', value: formatValue(state.inertia) },
        { label: 'best of 10 k-means++ restarts', value: formatValue(best) },
        { label: 'converged', value: converged ? 'yes' : 'no' },
        { label: 'empty clusters', value: empty.length ? empty.join(', ') : 'none' },
      ]}
      caption="Drag the four starting centroids (the first points of each path; step 0 shows them with their first assignment). The start decides which local optimum Lloyd's algorithm reaches: place two starts inside one blob and the run ends with two centroids sharing it and one straddling two blobs, at a higher inertia than the best k-means++ restart."
    >
      <ResponsiveChart
        aspect={720 / 420}
        narrowAspect={1}
        build={build}
        overlay={
          <DraggablePoints
            points={start}
            labels={start.map((_, j) => `start ${j}`)}
            colour={(i) => slot(t, i)}
            onChange={(pts) => setStart(pts.map((p): Vec2 => [p[0], p[1]]))}
          />
        }
      />
    </FigureFrame>
  )
}

// ── Gaussian mixtures by EM ─────────────────────────────────────────────────────────────────────────────────────

const COVARIANCES = [
  { value: 'full', label: 'full' },
  { value: 'diag', label: 'diagonal' },
  { value: 'spherical', label: 'spherical' },
] as const
type CovarianceType = (typeof COVARIANCES)[number]['value']
const COMPONENT_NAMES = ['component 0', 'component 1', 'component 2', 'component 3']

export function MixtureSpecimen() {
  const t = useTokens()
  const data = useMemo(() => blobData(), [])
  const cols = useMemo(() => columns(data), [data])
  const { values, set } = useParams({ covariance: 'full' as CovarianceType })
  const covariance = values.covariance
  const run = useMemo(() => {
    const em = gaussianEmAlgorithm(
      data,
      {
        weights: [0.25, 0.25, 0.25, 0.25],
        means: START.map((p) => [p[0], p[1]]),
        covariances: START.map(() => [
          [4, 0],
          [0, 4],
        ]),
      },
      { covarianceType: covariance, tol: 1e-6 },
    )
    // omai's state t holds the parameters after t M-steps beside the responsibilities and log-likelihood of the
    // parameters before them: step t reads its parameters from state t and the rest from state t + 1.
    const raw = Array.from(iterate(em, { maxSteps: 201 }), (s) => s.state)
    return raw.slice(0, -1).map((s, i) => ({
      weights: s.weights,
      means: s.means,
      covariances: s.covariances,
      resp: raw[i + 1].resp,
      logLikelihood: raw[i + 1].logLikelihood,
    }))
  }, [data, covariance])
  const pb = usePlayback(run.length, { fps: 10 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const k = Math.min(pb.frame, run.length - 1)
  const state = run[k]
  const owner = useMemo(() => componentLabels(state.resp), [state])
  const ll = useMemo(() => ({ x: run.map((_, i) => i), y: run.map((s) => s.logLikelihood) }), [run])
  const xLimits = useMemo((): Range => niceRange(padRange(extentOf(cols.x0) ?? [0, 1], 0.05)), [cols])
  const yLimits = useMemo((): Range => niceRange(padRange(extentOf(cols.x1) ?? [0, 1], 0.05)), [cols])
  const llLimits = useMemo((): Range => niceRange(padRange(extentOf(ll.y) ?? [-1, 0], 0.05)), [ll])
  const buildData = useCallback(
    (fig: Figure) => {
      const rings: Curve[] = state.means.flatMap((m, j) =>
        [1, 2].map((sd): Curve => {
          const ring = toArray(covarianceEllipse([m[0], m[1]], state.covariances[j], { nStd: sd }).points) as Rows
          const e = [...ring, ring[0]]
          return {
            name: `component ${j}`,
            x: e.map((p) => p[0]),
            y: e.map((p) => p[1]),
            colour: slot(t, j),
            dash: sd === 2 ? 'dashed' : 'solid',
          }
        }),
      )
      return cartesian([points(grouped(t, cols.x0, cols.x1, owner, COMPONENT_NAMES, 6)), lines(rings)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: 'x₀', limits: xLimits },
        y: { label: 'x₁', limits: yLimits },
      })
    },
    [state, owner, cols, xLimits, yLimits, t],
  )
  const buildLl = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'mean log-likelihood', x: ll.x, y: ll.y, colour: t.tab0 }]),
          points([{ name: 'now', x: [k], y: [ll.y[k]], colour: t.fg, symbol: 'diamond', size: 11 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step', limits: [0, Math.max(1, run.length - 1)] },
          y: { label: 'log-likelihood', limits: llLimits },
        },
      ),
    [ll, k, run, llLimits, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EM for a Gaussian mixture"
      purpose="The E-step gives each point a responsibility for each component; the M-step refits every weight, mean and covariance to those soft assignments, and the log-likelihood rises every step."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <Choice
            label="covariances"
            value={covariance}
            options={COVARIANCES}
            onChange={(c) => set({ covariance: c })}
          />
          <Player controller={pb} stamp={(f) => `step ${Math.min(f, run.length - 1)} of ${run.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: `${k} of ${run.length - 1}` },
        { label: 'mean log-likelihood', value: formatValue(state.logLikelihood) },
        { label: 'weights', value: state.weights.map((w) => w.toFixed(2)).join(', ') },
      ]}
      caption="Ellipses are the 1σ (solid) and 2σ (dashed) contours of each component; points take the colour of their most responsible component. The mean log-likelihood rises every step. Diagonal covariances keep the ellipses axis-aligned, spherical ones keep them round."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 360} narrowAspect={1} build={buildData} />
        <ResponsiveChart aspect={720 / 140} narrowAspect={360 / 140} build={buildLl} />
      </div>
    </FigureFrame>
  )
}

// ── Agglomerative clustering ────────────────────────────────────────────────────────────────────────────────────

type LinkageRow = [number, number, number, number]
const LINKAGES = [
  { value: 'single', label: 'single' },
  { value: 'complete', label: 'complete' },
  { value: 'average', label: 'average' },
  { value: 'ward', label: 'Ward' },
] as const
type Linkage = (typeof LINKAGES)[number]['value']
const DATASETS = [
  { value: 'blobs', label: 'blobs' },
  { value: 'moons', label: 'moons' },
] as const
type DendrogramData = (typeof DATASETS)[number]['value']
const CLUSTER_NAMES = Array.from({ length: 8 }, (_, c) => `cluster ${c}`)

/**
 * The dendrogram as segments per cluster: each merge draws its two verticals and its bar at its height; a merge at or
 * below the cut takes the colour of its cluster, a merge above it is muted. Leaves sit at x = 0, 1, … in tree order.
 */
function dendrogramCurves(t: Tokens, merges: LinkageRow[], n: number, labels: number[], cut: number): Curve[] {
  const pos = new Array<number>(2 * n - 1).fill(0)
  const firstLeaf = new Array<number>(2 * n - 1).fill(0)
  const height = (id: number) => (id < n ? 0 : merges[id - n][2])
  let next = 0
  const place = (id: number) => {
    if (id < n) {
      pos[id] = next++
      firstLeaf[id] = id
      return
    }
    const [a, b] = merges[id - n]
    place(a)
    place(b)
    pos[id] = (pos[a] + pos[b]) / 2
    firstLeaf[id] = firstLeaf[a]
  }
  place(2 * n - 2)
  const groups = new Map<number, { x: number[]; y: number[] }>()
  merges.forEach(([a, b, h], m) => {
    const g = h <= cut ? labels[firstLeaf[n + m]] % 8 : -1
    const seg = groups.get(g) ?? { x: [], y: [] }
    seg.x.push(pos[a], pos[a], pos[b], pos[b], Number.NaN)
    seg.y.push(height(a), h, h, height(b), Number.NaN)
    groups.set(g, seg)
  })
  return [...groups.entries()].map(([g, s]) => ({
    name: g < 0 ? 'above the cut' : CLUSTER_NAMES[g],
    x: s.x,
    y: s.y,
    colour: g < 0 ? t.muted : slot(t, g),
    width: 1.5,
  }))
}

export function DendrogramSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ dataset: 'blobs' as DendrogramData, method: 'ward' as Linkage })
  const { dataset, method } = values
  const data = useMemo(
    () =>
      dataset === 'blobs'
        ? (toArray(
            makeBlobs(keyFromPath(0, 'lab/cluster/dendrogram'), {
              centers: [
                [-2, 0],
                [2, 0],
                [0, 3],
              ],
              counts: [12, 12, 12],
              sd: 0.6,
            }).data.x,
          ) as Rows)
        : (toArray(
            generate(moons, { knobs: { n: 40, noise: 0.06 }, key: keyFromPath(0, 'lab/cluster/dendrogram-moons') })
              .data.x,
          ) as Rows),
    [dataset],
  )
  const n = data.length
  const Z = useMemo(() => linkageMatrix(data, method) as LinkageRow[], [data, method])
  const heights = Z.map((r) => r[2])
  const top = heights[heights.length - 1] ?? 1
  // The cut starts between the last two merges (two or three clusters); a new tree resets it there.
  const [cut, setCut] = useState<{ tree: LinkageRow[]; at: number } | null>(null)
  const at = cut && cut.tree === Z ? cut.at : (heights[heights.length - 2] + heights[heights.length - 3]) / 2
  const onCut = (h: number) => setCut({ tree: Z, at: Math.max(0, Math.min(top * 1.05, h)) })
  const labels = useMemo(() => cutTree(Z, n, { height: at }), [Z, n, at])
  const clusters = new Set(labels).size
  const cols = useMemo(() => columns(data), [data])
  const buildTree = useCallback(
    (fig: Figure) =>
      cartesian([lines(dendrogramCurves(t, Z, n, labels, at))], {
        figure: fig,
        legend: false,
        x: { label: 'leaves in tree order', limits: [-1, n], show: false },
        y: { label: 'merge height', limits: [0, top * 1.05] },
      }),
    [Z, n, labels, at, top, t],
  )
  const buildPoints = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            grouped(
              t,
              cols.x0,
              cols.x1,
              labels.map((l) => l % 8),
              CLUSTER_NAMES,
            ),
          ),
        ],
        { figure: fig, aspect: 'equal', legend: false, x: { label: 'x₀' }, y: { label: 'x₁' } },
      ),
    [cols, labels, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The dendrogram and the cut"
      purpose="Agglomerative clustering merges the two closest clusters at each step; cutting the tree at a height undoes every merge above it, and the linkage decides which shapes survive."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <Choice label="data" value={dataset} options={DATASETS} onChange={(d) => set({ dataset: d })} />
          <Select label="linkage" value={method} options={LINKAGES} onChange={(m) => set({ method: m })} />
          <NumberField label="cut height" value={at} onChange={onCut} min={0} max={top * 1.05} step={0.01} />
        </div>
      }
      readouts={[
        { label: 'clusters at the cut', value: String(clusters) },
        { label: 'points', value: String(n) },
        { label: 'top merge', value: formatValue(top) },
      ]}
      caption="Drag the cut: clusters below it take one colour in the tree and among the points. Single linkage chains along the moons and recovers them; Ward and complete linkage prefer compact groups and split each moon."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          aspect={430 / 320}
          build={buildTree}
          overlay={
            <DraggableLine axis="y" value={at} min={0} max={top * 1.05} label="cut" onChange={onCut} />
          }
        />
        <ResponsiveChart aspect={290 / 320} build={buildPoints} />
      </div>
    </FigureFrame>
  )
}

// ── DBSCAN and OPTICS ───────────────────────────────────────────────────────────────────────────────────────────

export function DbscanSpecimen() {
  const t = useTokens()
  const data = useMemo(
    () =>
      toArray(generate(moons, { knobs: { n: 200, noise: 0.08 }, key: keyFromPath(0, 'lab/cluster/dbscan') }).data.x) as Rows,
    [],
  )
  const { values, set } = useParams({ eps: 0.15, minSamples: 5 })
  const { eps, minSamples } = values
  const model = useMemo(() => {
    const { labels, roles } = dbscan.with({ eps, minSamples }).fit({ x: data }, { explain: false }).params
    return { labels, roles, clusters: new Set(labels.filter((l) => l >= 0)).size }
  }, [data, eps, minSamples])
  const order = useMemo(() => opticsOrdering(data, { minSamples }), [data, minSamples])
  const cols = useMemo(() => columns(data), [data])
  const groups = useMemo(() => {
    const { labels, roles } = model
    const pick = (f: (i: number) => boolean) => {
      const idx = cols.x0.map((_, i) => i).filter(f)
      return { idx, x: idx.map((i) => cols.x0[i]), y: idx.map((i) => cols.x1[i]) }
    }
    const core = pick((i) => roles[i] === 'core')
    return {
      core: { ...core, group: core.idx.map((i) => labels[i] % 8) },
      border: pick((i) => roles[i] === 'border'),
      noise: pick((i) => labels[i] < 0),
    }
  }, [model, cols])
  const reach = useMemo(() => {
    const r = order.reachability
    const bars = order.ordering.map((p) => (Number.isFinite(r[p]) ? r[p] : Number.NaN))
    const top = Math.max(...bars.filter(Number.isFinite)) * 1.1
    return { x: order.ordering.map((_, i) => i), y: bars.map((b) => (Number.isFinite(b) ? b : top)), top }
  }, [order])
  const counts = { core: groups.core.idx.length, border: groups.border.idx.length, noise: groups.noise.idx.length }
  const buildData = useCallback(
    (fig: Figure) => {
      const core = grouped(t, groups.core.x, groups.core.y, groups.core.group, CLUSTER_NAMES, 7)
      const { border, noise } = groups
      return cartesian(
        [
          ...(noise.x.length > 0
            ? [points([{ name: 'noise', x: noise.x, y: noise.y, colour: t.muted, size: 6, opacity: 0.7 }])]
            : []),
          ...(core.length > 0 ? [points(core)] : []),
          // Border points as rings: an ink disc with a smaller disc of the background over it.
          ...(border.x.length > 0
            ? [
                points([{ name: 'border', x: border.x, y: border.y, colour: t.fg, size: 10, outline: false }]),
                points([{ name: 'border', x: border.x, y: border.y, colour: t.bg, size: 7, outline: false }]),
              ]
            : []),
        ],
        { figure: fig, aspect: 'equal', legend: false, x: { label: 'x₀' }, y: { label: 'x₁' } },
      )
    },
    [groups, t],
  )
  const buildReach = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(reach.x, {
            bins: reach.x.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: reach.y,
            name: 'reachability',
            colour: t.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'OPTICS order', limits: [-0.5, reach.x.length - 0.5] },
          y: { label: 'reachability', limits: [0, reach.top] },
        },
      ),
    [reach, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="DBSCAN's ε and OPTICS reachability"
      purpose="A core point has at least minSamples points within ε; clusters are chains of core points plus the border points they reach. OPTICS orders the points so that every ε can be read off one reachability plot."
      controls={
        <ControlPanel columns={2}>
          <NumberField
            label="ε"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.03}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="minSamples"
            value={minSamples}
            onChange={(v) => set({ minSamples: v })}
            min={2}
            max={15}
            step={1}
            integer
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'clusters', value: String(model.clusters) },
        { label: 'core', value: String(counts.core) },
        { label: 'border', value: String(counts.border) },
        { label: 'noise', value: String(counts.noise) },
      ]}
      caption="Drag the ε line on the reachability plot: each valley below the line is a cluster, and bars above it start a new cluster or are noise. Core points are filled by cluster, border points ringed, noise grey. Too small an ε shatters the moons; too large merges them."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 330} narrowAspect={1.1} build={buildData} />
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={350 / 220}
          build={buildReach}
          overlay={
            <DraggableLine
              axis="y"
              value={eps}
              min={0.03}
              max={0.5}
              step={0.01}
              label="ε"
              onChange={(y) => set({ eps: Math.max(0.03, Math.min(0.5, y)) })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── Spectral clustering ─────────────────────────────────────────────────────────────────────────────────────────

/**
 * Ng–Jordan–Weiss spectral clustering into two clusters with the affinity exp(−|x − y|² / 2ℓ²) (zero diagonal): the
 * row-normalised spectral embedding and k-means on it, the top eigenvalues of the normalised affinity
 * D^(−1/2) W D^(−1/2) (one minus the smallest of the normalised Laplacian) and the connected components of the graph.
 */
function spectralFit(x: Rows, lengthscale: number, k = 2) {
  const n = x.length
  const gamma = 1 / (2 * lengthscale * lengthscale)
  const w = affinityMatrix(x, 'rbf', { gamma })
  for (let i = 0; i < n; i++) w[i * n + i] = 0
  const affinity = fromStorage(Float64Array.from(w), [n, n], 'float64')
  const laplacian = toFlat(eigvalsh(normalisedLaplacian(affinity))).slice(0, k)
  const { data } = spectralClusteringEmbedding(x, { nClusters: k, affinity: 'rbf', gamma })
  const embedding = Array.from({ length: n }, (_, i) => Array.from(data.slice(i * k, (i + 1) * k)))
  const labels = kMeans
    .with({ nClusters: k, nInit: 10 })
    .fit({ x: embedding }, { key: keyFromPath(0, 'lab/spectral'), explain: false }).params.labels
  return {
    labels,
    eigenvalues: laplacian.map((e) => 1 - e),
    components: connectedComponents(fromAdjacency(affinity)).count,
  }
}

export function SpectralSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ lengthscale: 0.1 })
  const { lengthscale } = values
  const data = useMemo(
    () =>
      toArray(
        generate(circles, { knobs: { n: 200, noise: 0.05, factor: 0.5 }, key: keyFromPath(0, 'lab/cluster/spectral') })
          .data.x,
      ) as Rows,
    [],
  )
  const cols = useMemo(() => columns(data), [data])
  const kmLabels = useMemo(
    () =>
      kMeans.with({ nClusters: 2 }).fit({ x: data }, { key: keyFromPath(0, 'lab/spectral/km'), explain: false }).params
        .labels,
    [data],
  )
  const sc = useMemo(() => spectralFit(data, lengthscale), [data, lengthscale])
  const panel = useCallback(
    (labels: number[], label: string) => (fig: Figure) =>
      cartesian([points(grouped(t, cols.x0, cols.x1, labels, ['cluster 0', 'cluster 1']))], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label },
        y: { label: 'x₁' },
      }),
    [cols, t],
  )
  const buildKm = useMemo(() => panel(kmLabels, 'x₀ (k-means)'), [panel, kmLabels])
  const buildSc = useMemo(() => panel(sc.labels, 'x₀ (spectral)'), [panel, sc])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectral clustering against k-means"
      purpose="k-means cuts the plane into convex cells, so it cannot separate nested rings; spectral clustering runs k-means on the top eigenvectors of the normalised affinity, where the rings are far apart."
      controls={
        <NumberField
          label="affinity lengthscale ℓ"
          value={lengthscale}
          onChange={(v) => set({ lengthscale: v })}
          min={0.03}
          max={1}
          step={0.01}
        />
      }
      readouts={[
        { label: 'eigenvalues', value: sc.eigenvalues.map((v) => v.toFixed(4)).join(', ') },
        { label: 'graph components', value: String(sc.components) },
      ]}
      caption="With a short lengthscale the affinity links only neighbours along each ring, the second eigenvalue is close to 1 and spectral clustering finds the rings. Lengthen ℓ and the affinity links across the gap; the partition degrades towards k-means'."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart square build={buildKm} />
        <ResponsiveChart square build={buildSc} />
      </div>
    </FigureFrame>
  )
}
