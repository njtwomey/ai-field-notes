import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { type ActionConstraints, medianAbsoluteDeviations } from 'omai-engine/explain'
import { expit } from 'omai-engine/numerics/special'
import { keyFromPath } from 'omai-engine/random'
import { gaussianKde } from 'omai-engine/stats'
import { fromStorage, type Tensor, toFlat } from 'omai-engine/tensor'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useOverlay,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import {
  diceSet,
  faceDataGraph,
  faceGraph,
  type FaceGraphKind,
  faceSearch,
  feasibilityTask,
  growingSpheresRecord,
  trainClassifier,
  wachterPath as wachterSearch,
} from '../_shared/counterfactual-search'

const XR: [number, number] = [-3, 3]
const YR: [number, number] = [-2.2, 2.4]
const GX = Array.from({ length: 61 }, (_, i) => XR[0] + ((XR[1] - XR[0]) * i) / 60)
const GY = Array.from({ length: 47 }, (_, i) => YR[0] + ((YR[1] - YR[0]) * i) / 46)
const GRID_POINTS = Float64Array.from(GY.flatMap((y) => GX.map((x) => [x, y])).flat())

const sigmoidOf = (z: Float64Array) => Float64Array.from(toFlat(expit(z)))
/** A key for a query point: its coordinates to two decimals. */
const queryPath = (q: readonly number[]) => `${Math.round(q[0] * 100)}/${Math.round(q[1] * 100)}`

const fmt = (v: number | null | undefined, digits = 3) =>
  v !== null && v !== undefined && Number.isFinite(v) ? String(Number(v.toPrecision(digits))) : '—'

type GraphType = FaceGraphKind
const GRAPH_OPTIONS: { value: GraphType; label: string }[] = [
  { value: 'kde', label: 'ε-graph with KDE density weights' },
  { value: 'knn', label: 'k-NN graph with local density weights' },
  { value: 'epsilon', label: 'ε-graph with Euclidean lengths' },
]

/** Readouts in titled groups, drawn under the chart. */
function ReadoutGroups(props: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="mt-3 flex flex-col gap-3">
      {props.groups.map((g) => (
        <div key={g.title}>
          <div className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** A click on the chart, in data coordinates. */
function ClickPicker({ onPick }: { onPick: (p: [number, number]) => void }) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      cursor="pointer"
      onPointerDown={(e) => {
        const [x, y] = dataOf(e)
        onPick([x, y])
      }}
    />
  )
}

/** One curve through many segments, broken by NaN between them. */
const segmentCurve = (segs: readonly { from: readonly number[]; to: readonly number[] }[]) => ({
  x: segs.flatMap((s) => [s.from[0], s.to[0], NaN]),
  y: segs.flatMap((s) => [s.from[1], s.to[1], NaN]),
})

const RING = Array.from({ length: 121 }, (_, k) => (2 * Math.PI * k) / 120)

/** Circles of the given radii around a centre, as one NaN-broken curve. */
const circles = (centre: readonly number[], radii: readonly number[]) => ({
  x: radii.flatMap((rad) => [...RING.map((a) => centre[0] + rad * Math.cos(a)), NaN]),
  y: radii.flatMap((rad) => [...RING.map((a) => centre[1] + rad * Math.sin(a)), NaN]),
})

const AXES = {
  aspect: 'equal' as const,
  x: { label: 'x₁', limits: XR },
  y: { label: 'x₂', limits: YR },
}

export function CounterfactualExplorer() {
  const tk = useTokens()
  // ── 1. Data and Model Controls ──
  const [pointCount, setPointCount] = useState(300)
  const [dataSeed, setDataSeed] = useState(0)
  const [hiddenWidth, setHiddenWidth] = useState(16)
  const [trainSteps, setTrainSteps] = useState(300)

  // ── 2. FACE Search Controls ──
  const [graphType, setGraphType] = useState<GraphType>('kde')
  const [epsilon, setEpsilon] = useState(0.45)
  const [densityThreshold, setDensityThreshold] = useState(0.25)
  const [targetProbability, setTargetProbability] = useState(0.75)

  // ── 3. Actionability Constraints ──
  const [fixX1, setFixX1] = useState(false)
  const [fixX2, setFixX2] = useState(false)
  const [upX2, setUpX2] = useState(false)

  // ── 4. Method Overlays ──
  const [showWachter, setShowWachter] = useState(true)
  const [showDice, setShowDice] = useState(true)
  const [showFace, setShowFace] = useState(true)
  const [showEdges, setShowEdges] = useState(false)

  // ── 5. Query Point Selection ──
  const [query, setQuery] = useState<[number, number]>([-1.6, 0.6])

  // ── 6. Growing Spheres Controls ──
  const [gsRadius, setGsRadius] = useState(0.4)
  const [gsSamples, setGsSamples] = useState(250)

  // ── Data Generation ──
  const data = useMemo(
    () => feasibilityTask(keyFromPath(0, `counterfactual-explanations/data/${dataSeed}`), pointCount),
    [dataSeed, pointCount],
  )
  const X = data.x
  const y = data.y
  const n = y.length

  // ── Model Training ──
  const net = useMemo(
    () =>
      trainClassifier(X, y, {
        width: hiddenWidth,
        steps: trainSteps,
        key: keyFromPath(0, `counterfactual-explanations/model/${dataSeed}`),
      }),
    [X, y, hiddenWidth, trainSteps, dataSeed],
  )

  // Scale (MAD) and Actionability constraints
  const scale = useMemo(() => medianAbsoluteDeviations(fromStorage(X, [n, 2], 'float64')), [X, n])
  const constraints = useMemo((): ActionConstraints => {
    const immutable = [fixX1 ? 0 : -1, fixX2 ? 1 : -1].filter((i) => i >= 0)
    return { immutable, monotone: upX2 ? { 1: 'increase' } : {} }
  }, [fixX1, fixX2, upX2])

  // ── Decision Field & Point Probabilities ──
  const field = useMemo(() => {
    const p = sigmoidOf(net.logits(GRID_POINTS))
    return GY.map((_, r) => Array.from(p.subarray(r * GX.length, (r + 1) * GX.length)))
  }, [net])

  const probability = useMemo(() => sigmoidOf(net.logits(X)), [net, X])

  // ── Relative KDE Density Field ──
  const kde = useMemo(() => {
    const fit = gaussianKde(fromStorage(X, [n, 2], 'float64'))
    const top = Math.max(...toFlat(fit.logpdf(fromStorage(X, [n, 2], 'float64'))))
    // Relative density at points given as flat (x₁, x₂) pairs.
    const at = (points: Float64Array) =>
      Float64Array.from(toFlat(fit.logpdf(fromStorage(points, [points.length / 2, 2], 'float64'))), (l) =>
        Math.min(1, Math.exp(l - top)),
      )
    const g = at(GRID_POINTS)
    return { fit, at, grid: GY.map((_, r) => Array.from(g.subarray(r * GX.length, (r + 1) * GX.length))) }
  }, [X, n])

  // Probability at query
  const queryProb = useMemo(() => sigmoidOf(net.logits(Float64Array.from(query)))[0], [net, query])

  // ── FACE Graph & Dijkstra Search ──
  // The edges among the data do not depend on the query, so a drag only adds the query's own edges.
  const dataGraph = useMemo(
    () => faceDataGraph(X, { graph: graphType, epsilon, k: 8, constraints, kde: kde.fit }),
    [X, graphType, epsilon, constraints, kde],
  )
  const graph = useMemo(() => faceGraph(dataGraph, query), [dataGraph, query])

  const faceResult = useMemo(
    () =>
      faceSearch(graph, probability, {
        predictionThreshold: targetProbability,
        densityThreshold,
      }),
    [graph, probability, targetProbability, densityThreshold],
  )

  // ── Wachter & DiCE Recourse ──
  const gradientMethods = useMemo(() => {
    const tp = targetProbability
    const wachter = wachterSearch(net.logit, query, {
      target: Math.log(tp / (1 - tp)),
      tolerance: 0.2,
      scales: scale,
      constraints,
      maxIterations: 80,
      maxRounds: 12,
    })
    const dice = diceSet(net.logit, query, {
      count: 3,
      steps: 250,
      scales: scale,
      constraints,
      key: keyFromPath(0, `counterfactual-explanations/dice/${queryPath(query)}`),
    })
    return { wachter, dice }
  }, [net, query, targetProbability, scale, constraints])

  // Point projection helper
  const pts = (rows: number[]) => rows.map((i) => (i === n ? query : [X[2 * i], X[2 * i + 1]]))
  const facePath = faceResult.index >= 0 ? pts(faceResult.path) : null
  const wachterPath = gradientMethods.wachter.path
  const diceRows = gradientMethods.dice

  // ── Counterfactual Summary Metrics ──
  const ends = useMemo(() => {
    const list: { name: string; at: number[] }[] = []
    list.push({ name: 'Wachter', at: gradientMethods.wachter.counterfactual })
    diceRows.forEach((r, k) => list.push({ name: `DiCE ${k + 1}`, at: r }))
    if (faceResult.counterfactual) list.push({ name: 'FACE', at: faceResult.counterfactual })

    const coords = Float64Array.from(list.flatMap((e) => e.at))
    const dens = kde.at(coords)
    const prob = sigmoidOf(net.logits(coords))
    return list.map((e, k) => ({
      ...e,
      density: dens[k],
      probability: prob[k],
      distance: Math.hypot(e.at[0] - query[0], e.at[1] - query[1]),
    }))
  }, [gradientMethods, diceRows, faceResult, net, kde, query])

  // ── FACE Edge Segments ──
  const edgeSegments = useMemo(() => {
    if (!showEdges) return []
    const P = (i: number) => (i === n ? query : [X[2 * i], X[2 * i + 1]])
    return graph.edges
      .filter(([a, b]) => a < b || graph.edges.length < 3000)
      .map(([a, b]) => ({ from: P(a) as [number, number], to: P(b) as [number, number] }))
  }, [graph, showEdges, X, n, query])

  // ── Growing Spheres Simulation ──
  const gsResult = useMemo(() => {
    const classify = (Z: Tensor) =>
      fromStorage(
        Float64Array.from(toFlat(net.logit(Z)), (v) => (v > 0 ? 1 : 0)),
        [Z.shape[0] ?? 0],
        'float64',
      )
    return growingSpheresRecord(classify, query, {
      radius: gsRadius,
      samples: gsSamples,
      constraints,
      key: keyFromPath(0, `counterfactual-explanations/spheres/${queryPath(query)}`),
    })
  }, [net, query, gsRadius, gsSamples, constraints])

  const gsLayers = gsResult.layers
  const gsPlayback = usePlayback(Math.max(1, gsLayers.length))
  const activeGsStep = Math.min(gsPlayback.frame, Math.max(0, gsLayers.length - 1))
  const lastGsLayer = gsLayers[activeGsStep]
  const isFinalGsStep = activeGsStep === gsLayers.length - 1
  const gsSampleCoords = gsResult.samples

  // Snap to nearest dataset point when clicked
  const handlePlotClick = (clicked: [number, number]) => {
    let best = 0
    let minDist = Infinity
    for (let i = 0; i < n; i++) {
      const d2 = (X[2 * i] - clicked[0]) ** 2 + (X[2 * i + 1] - clicked[1]) ** 2
      if (d2 < minDist) {
        minDist = d2
        best = i
      }
    }
    setQuery([X[2 * best], X[2 * best + 1]])
  }

  // ── Chart layers ──
  const backdrop = useMemo(
    () => [
      ...(field
        ? [
            heatmap(field, { x: GX, y: GY, ramp: palette.sequential, range: [0, 1], label: 'P(y = 1)', opacity: 0.35 }),
            contours(field, { x: GX, y: GY, levels: [0.5], colour: tk.fg, labels: false }),
          ]
        : []),
      contours(kde.grid, {
        x: GX,
        y: GY,
        levels: [Math.max(0.01, densityThreshold)],
        colour: tk.muted,
        labels: false,
      }),
    ],
    [field, kde, densityThreshold, tk],
  )
  const dataByClass = useMemo(
    () =>
      [0, 1].map((c) => {
        const rows = y.flatMap((label, i) => (label === c ? [i] : []))
        return { x: rows.map((i) => X[2 * i]), y: rows.map((i) => X[2 * i + 1]) }
      }),
    [X, y],
  )

  const buildRecourse = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...backdrop,
          ...(edgeSegments.length > 0
            ? [lines([{ ...segmentCurve(edgeSegments), colour: tk.muted, width: 0.6 }])]
            : []),
          points([
            { name: 'Class 0', ...dataByClass[0], colour: tk.tab0, size: 4, opacity: 0.6 },
            { name: 'Class 1', ...dataByClass[1], colour: tk.tab1, size: 4, opacity: 0.6 },
          ]),
          ...(showWachter
            ? [
                lines([
                  {
                    name: 'Wachter Trajectory',
                    x: wachterPath.map((p) => p[0]),
                    y: wachterPath.map((p) => p[1]),
                    colour: tk.tab3,
                    width: 2,
                  },
                ]),
              ]
            : []),
          ...(showWachter
            ? [
                points([
                  {
                    name: 'Wachter CF',
                    x: [gradientMethods.wachter.counterfactual[0]],
                    y: [gradientMethods.wachter.counterfactual[1]],
                    colour: tk.tab3,
                    size: 11,
                  },
                ]),
              ]
            : []),
          ...(showDice
            ? [
                lines([
                  {
                    name: 'DiCE Recourse',
                    ...segmentCurve(diceRows.map((r) => ({ from: query, to: r }))),
                    colour: tk.tab4,
                    dash: 'dashed',
                    width: 1.5,
                  },
                ]),
                points([
                  {
                    name: 'DiCE CFs',
                    x: diceRows.map((r) => r[0]),
                    y: diceRows.map((r) => r[1]),
                    colour: tk.tab4,
                    size: 10,
                    symbol: 'triangle',
                  },
                ]),
              ]
            : []),
          ...(showFace && facePath
            ? [
                lines([
                  {
                    name: 'FACE Path',
                    x: facePath.map((p) => p[0]),
                    y: facePath.map((p) => p[1]),
                    colour: tk.tab5,
                    width: 2.5,
                    markers: true,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, ...AXES },
      ),
    [
      backdrop,
      edgeSegments,
      dataByClass,
      showWachter,
      wachterPath,
      gradientMethods,
      showDice,
      diceRows,
      query,
      showFace,
      facePath,
      tk,
    ],
  )

  const buildSpheres = useCallback(
    (fig: Figure) => {
      const shells = circles(
        query,
        gsLayers.slice(0, activeGsStep + 1).map((l) => l.outer),
      )
      const sampleClass =
        isFinalGsStep && gsResult.samples.length > 0
          ? Array.from(net.logits(gsResult.samples), (v) => (v > 0 ? 1 : 0))
          : []
      const samplesOf = (c: number) => {
        const rows = sampleClass.flatMap((label, i) => (label === c ? [i] : []))
        return { x: rows.map((i) => gsSampleCoords[2 * i]), y: rows.map((i) => gsSampleCoords[2 * i + 1]) }
      }
      return cartesian(
        [
          points([
            {
              name: 'Observed Data',
              x: Array.from({ length: X.length / 2 }, (_, i) => X[2 * i]),
              y: Array.from({ length: X.length / 2 }, (_, i) => X[2 * i + 1]),
              colour: tk.muted,
              size: 4,
              opacity: 0.6,
            },
          ]),
          ...(gsLayers.length > 0 ? [lines([{ ...shells, colour: tk.muted, width: 1 }])] : []),
          ...(sampleClass.length > 0
            ? [
                points([
                  { name: 'Class 0', ...samplesOf(0), colour: tk.tab0, size: 4, opacity: 0.6 },
                  { name: 'Class 1', ...samplesOf(1), colour: tk.tab1, size: 4, opacity: 0.6 },
                ]),
              ]
            : []),
          points([
            { name: 'Query x', x: [query[0]], y: [query[1]], colour: tk.fg, size: 12 },
            ...(isFinalGsStep && gsResult.enemy
              ? [
                  {
                    name: 'Nearest Enemy',
                    x: [gsResult.enemy[0]],
                    y: [gsResult.enemy[1]],
                    colour: tk.fg,
                    size: 12,
                    symbol: 'diamond',
                  },
                ]
              : []),
            ...(isFinalGsStep && gsResult.sparse
              ? [
                  {
                    name: 'Sparse Enemy',
                    x: [gsResult.sparse[0]],
                    y: [gsResult.sparse[1]],
                    colour: tk.fg,
                    size: 12,
                    symbol: 'triangle',
                  },
                ]
              : []),
          ]),
        ],
        { figure: fig, ...AXES },
      )
    },
    [X, gsLayers, activeGsStep, isFinalGsStep, gsResult, net, gsSampleCoords, query, tk],
  )

  return (
    <div className="space-y-8">
      {/* ── Figure 1: Gradient Recourse vs Manifold Paths (FACE) ── */}
      <FigureFrame
        width="fill"
        height="auto"
        title="Counterfactual Recourse: Shortest Change vs Feasible Manifold Path"
        purpose="Wachter et al. and DiCE find the nearest points classified as the target class, which can lie in empty, out-of-distribution space; FACE walks only along short edges between observed data points, weighted to prefer dense regions, ensuring a realistic, reachable counterfactual."
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · Data and Architecture" columns={2}>
              <NumberField
                label="Sample Count n"
                value={pointCount}
                onChange={setPointCount}
                min={100}
                max={1000}
                step={50}
                integer
                ladder={[200, 300, 600]}
              />
              <NumberField
                label="Random Seed"
                value={dataSeed}
                onChange={setDataSeed}
                min={0}
                max={50}
                step={1}
                integer
                ladder={[0, 1, 2, 5]}
              />
              <NumberField
                label="Hidden Units"
                value={hiddenWidth}
                onChange={setHiddenWidth}
                min={4}
                max={64}
                step={4}
                integer
                ladder={[8, 16, 32]}
              />
              <NumberField
                label="Training Steps"
                value={trainSteps}
                onChange={setTrainSteps}
                min={100}
                max={1500}
                step={50}
                integer
                ladder={[200, 300, 600]}
              />
            </ControlPanel>

            <ControlPanel title="2 · FACE Feasibility Graph" columns={2}>
              <Select label="Graph Type" value={graphType} onChange={setGraphType} options={GRAPH_OPTIONS} />
              <NumberField
                label="Max Edge Length ε"
                value={epsilon}
                onChange={setEpsilon}
                min={0.1}
                max={1.5}
                step={0.05}
                ladder={[0.3, 0.45, 0.7]}
              />
              <NumberField
                label="Min Density Threshold t_d"
                value={densityThreshold}
                onChange={setDensityThreshold}
                min={0.01}
                max={0.9}
                step={0.05}
                ladder={[0.1, 0.25, 0.5]}
              />
              <NumberField
                label="Target Probability t_p"
                value={targetProbability}
                onChange={setTargetProbability}
                min={0.5}
                max={0.99}
                step={0.05}
                ladder={[0.65, 0.75, 0.9]}
              />
            </ControlPanel>

            <ControlPanel title="3 · Actionability Constraints" columns={2}>
              <Toggle label="x₁ Immutable" value={fixX1} onChange={setFixX1} />
              <Toggle label="x₂ Immutable" value={fixX2} onChange={setFixX2} />
              <Toggle label="x₂ May Only Rise (Recourse)" value={upX2} onChange={setUpX2} />
            </ControlPanel>

            <ControlPanel title="4 · Visible Methods & Overlays" columns={2}>
              <Toggle label="Wachter (Gradient L1)" value={showWachter} onChange={setShowWachter} />
              <Toggle label="DiCE (Diverse DPP)" value={showDice} onChange={setShowDice} />
              <Toggle label="FACE (Feasible Graph)" value={showFace} onChange={setShowFace} />
              <Toggle label="FACE Graph Edges" value={showEdges} onChange={setShowEdges} />
            </ControlPanel>
          </div>
        }
        caption="Feasibility dataset: class 0 (left blob) and class 1 (right blob) joined by a high-density data corridor along the lower arc; the central gap is completely empty (off-manifold). Background: fitted MLP probability P(y = 1) with decision boundary at 0.5. Thin contour: relative KDE density threshold t_d. Drag the circular query handle or click any point to set x. Wachter minimises prediction error plus L1 distance, cutting directly across the empty gap. DiCE discovers 3 diverse alternatives, also in the empty space. FACE (Poyiadzi et al., 2020) navigates exclusively through observed data along high-density graph paths via Dijkstra's algorithm. Turn on 'x₂ may only rise' to forbid moving through the downward corridor."
      >
        <ResponsiveChart
          aspect={1.3}
          build={buildRecourse}
          overlay={
            <>
              <ClickPicker onPick={handlePlotClick} />
              <DraggablePoints
                points={[query]}
                onChange={(p) => {
                  const q = p[0]
                  if (q) setQuery([q[0], q[1]])
                }}
                colour={tk.fg}
                labels={['x']}
              />
            </>
          }
        />
        <ReadoutGroups
          groups={[
            {
              title: 'Query Point x (drag handle or click data point)',
              items: [
                { label: 'Coordinates (x₁, x₂)', value: `(${fmt(query[0], 3)}, ${fmt(query[1], 3)})` },
                { label: 'P(y = 1) at x', value: fmt(queryProb, 3) },
                { label: 'FACE Reachable Candidates', value: String(faceResult.candidates.length) },
                { label: 'FACE Path Cost', value: faceResult.index >= 0 ? fmt(faceResult.cost, 3) : '—' },
              ],
            },
            {
              title: 'Methods Comparison: P(y = 1) · Distance · Relative Density',
              items: [
                ...ends.map((e) => ({
                  label: e.name,
                  value: `${fmt(e.probability, 2)} · ${fmt(e.distance, 2)} · ${fmt(e.density, 2)}`,
                })),
                ...(faceResult.index < 0
                  ? [{ label: 'FACE', value: 'No reachable path meeting density & probability' }]
                  : []),
              ],
            },
          ]}
        />
      </FigureFrame>

      {/* ── Figure 2: Growing Spheres Concentric Shell Search ── */}
      <FigureFrame
        width="fill"
        height="auto"
        title="Growing Spheres: Shell Generation and Feature Sparsification"
        purpose="Growing Spheres (Laugel et al., 2018) samples uniformly inside concentric spherical shells around x until an enemy instance (opposite class) is discovered; it then sparsifies the change by resetting features back to x whenever the prediction remains inverted."
        playback={gsPlayback}
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · Spherical Search" columns={2}>
              <NumberField
                label="Initial Radius η"
                value={gsRadius}
                onChange={setGsRadius}
                min={0.1}
                max={3.0}
                step={0.05}
                ladder={[0.2, 0.4, 0.8]}
              />
              <NumberField
                label="Samples Per Shell m"
                value={gsSamples}
                onChange={setGsSamples}
                min={50}
                max={2000}
                step={50}
                integer
                ladder={[100, 250, 500]}
              />
            </ControlPanel>
            <ControlPanel title="2 · Shell Playback">
              <Player controller={gsPlayback} stamp={(p) => `Shell ${p + 1} of ${gsLayers.length}`} />
            </ControlPanel>
          </div>
        }
        caption="Growing Spheres evaluates concentric shells of thickness η growing outward from x. When enemies are found inside the initial radius, it halves η; otherwise it increments shell radiuses until opposite-class instances are found. At the final shell, the nearest enemy is projected onto coordinate axes to test whether individual feature changes can be dropped (sparse enemy)."
      >
        <ResponsiveChart aspect={1.3} build={buildSpheres} />
        <ReadoutGroups
          groups={[
            {
              title: 'Search Shell Progress',
              items: [
                { label: 'Total Shells Evaluated', value: String(gsLayers.length) },
                { label: 'Model Forward Calls', value: String(gsResult.evaluations) },
                {
                  label: 'Current Shell Radius',
                  value: lastGsLayer ? `${fmt(lastGsLayer.inner, 2)} < r ≤ ${fmt(lastGsLayer.outer, 2)}` : '—',
                },
                { label: 'Enemies Discovered in Shell', value: lastGsLayer ? String(lastGsLayer.enemies) : '—' },
              ],
            },
            {
              title: 'Discovered Recourse',
              items: [
                {
                  label: 'Nearest Enemy',
                  value: gsResult.enemy ? `(${fmt(gsResult.enemy[0], 3)}, ${fmt(gsResult.enemy[1], 3)})` : '—',
                },
                {
                  label: 'Sparse Enemy',
                  value: gsResult.sparse ? `(${fmt(gsResult.sparse[0], 3)}, ${fmt(gsResult.sparse[1], 3)})` : '—',
                },
              ],
            },
          ]}
        />
      </FigureFrame>
    </div>
  )
}
