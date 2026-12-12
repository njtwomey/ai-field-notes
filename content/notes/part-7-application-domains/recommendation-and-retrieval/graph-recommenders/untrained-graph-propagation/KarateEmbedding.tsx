import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { karateClub } from 'omai-engine/datasets'
import { normalisedAdjacency } from 'omai-engine/graph'
import { linearModel } from 'omai-engine/linear'
import { silhouetteSamples } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, matmul, mean, tanh, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** Zachary's karate club: 34 members, 78 friendships (0-indexed, as in networkx's karate_club_graph). */
const KARATE = karateClub().graphs[0]
const EDGES = toArray(KARATE.edges) as [number, number][]
/** Faction after the split: 0 = Mr. Hi (the instructor, node 0), 1 = the officer (node 33). */
const FACTION = KARATE.nodeLabels ? toFlat(KARATE.nodeLabels) : []
const N = FACTION.length
const SEEDS = 50

type Matrix = number[][]

/** Â = D̃^{-1/2} (A + I) D̃^{-1/2}, the GCN propagation matrix with self-loops. */
const AHAT: Value = (() => {
  const A = Array.from({ length: N }, () => new Array<number>(N).fill(0))
  for (const [i, j] of EDGES) {
    A[i][j] = 1
    A[j][i] = 1
  }
  return normalisedAdjacency(A, { selfLoops: true })
})()

type Mode = 'gcn' | 'linear'

/**
 * Untrained embeddings of the 34 nodes in 2-D. 'gcn': X = I and K layers H ← tanh(Â H W) with Gaussian (Glorot-scaled)
 * weights, widths 34 → 4 → … → 2. 'linear': Â^K R with a random Gaussian projection R ∈ ℝ^{34×2}. K = 0 gives a random
 * projection of the identity, i.e. random points.
 */
function embed(mode: Mode, K: number, seed: number): Matrix {
  const r = new Generator(keyFromPath(0, seed))
  if (K === 0) return toArray(r.normal([N, 2])) as Matrix
  if (mode === 'linear') {
    let H: Value = r.normal([N, 2])
    for (let k = 0; k < K; k++) H = matmul(AHAT, H)
    return toArray(H) as Matrix
  }
  const widths = [N, ...Array<number>(K - 1).fill(4), 2]
  let H: Value = AHAT // Â · I
  for (let l = 0; l < K; l++) {
    const W = r.normal([widths[l], widths[l + 1]], 0, Math.sqrt(2 / (widths[l] + widths[l + 1])))
    H = tanh(matmul(l === 0 ? AHAT : matmul(AHAT, H), W))
  }
  return toArray(H) as Matrix
}

const standardise = (Z: Matrix): Matrix => {
  const out = Z.map((row) => [...row])
  for (let c = 0; c < 2; c++) {
    const m = Z.reduce((s, row) => s + row[c], 0) / N
    const sd = Math.sqrt(Z.reduce((s, row) => s + (row[c] - m) ** 2, 0) / N) || 1
    out.forEach((row) => (row[c] = (row[c] - m) / sd))
  }
  return out
}

/**
 * Training accuracy of a logistic regression on the standardised 2-D points. A tiny ridge penalty keeps the fit finite
 * when the factions are linearly separable.
 */
function probeAccuracy(Z: Matrix): number {
  const X = standardise(Z)
  const { intercept, coef } = linearModel({ family: 'binomial', alpha: 1e-4 }).fit({ x: X, y: FACTION }).params
  const correct = X.filter((x, i) => (coef[0] * x[0] + coef[1] * x[1] + intercept > 0 ? 1 : 0) === FACTION[i]).length
  return correct / N
}

/** Mean silhouette of the two factions in the embedding (Euclidean). */
const silhouette = (Z: Matrix): number => item(mean(silhouetteSamples(Z, FACTION)))

/** A force-directed reference layout (Fruchterman–Reingold), computed once. */
const FORCE: Matrix = (() => {
  const r = new Generator(3)
  const P = Array.from({ length: N }, () => [item(r.uniform([])) - 0.5, item(r.uniform([])) - 0.5])
  const k = 1 / Math.sqrt(N)
  for (let it = 0; it < 300; it++) {
    const t = 0.1 * (1 - it / 300)
    const D = P.map(() => [0, 0])
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        if (i === j) continue
        const dx = P[i][0] - P[j][0]
        const dy = P[i][1] - P[j][1]
        const d = Math.max(Math.hypot(dx, dy), 1e-3)
        D[i][0] += ((dx / d) * k * k) / d
        D[i][1] += ((dy / d) * k * k) / d
      }
    for (const [i, j] of EDGES) {
      const dx = P[i][0] - P[j][0]
      const dy = P[i][1] - P[j][1]
      const d = Math.max(Math.hypot(dx, dy), 1e-3)
      const f = (d * d) / k
      D[i][0] -= (dx / d) * f
      D[i][1] -= (dy / d) * f
      D[j][0] += (dx / d) * f
      D[j][1] += (dy / d) * f
    }
    P.forEach((p, i) => {
      const len = Math.max(Math.hypot(D[i][0], D[i][1]), 1e-9)
      p[0] += (D[i][0] / len) * Math.min(len, t)
      p[1] += (D[i][1] / len) * Math.min(len, t)
    })
  }
  return standardise(P)
})()

const FACTION_NAMES = ["Mr. Hi's faction", "officer's faction"]

/** The friendships as one polyline broken by NaN, and the members as one point set per faction. */
function graphLayers(Z: Matrix, t: Tokens) {
  const ex: number[] = []
  const ey: number[] = []
  for (const [i, j] of EDGES) (ex.push(Z[i][0], Z[j][0], Number.NaN), ey.push(Z[i][1], Z[j][1], Number.NaN))
  const colours = [t.tab0, t.tab1]
  return [
    lines([{ name: 'friendships', x: ex, y: ey, colour: t.muted, width: 1, opacity: 0.6 }]),
    points(
      FACTION_NAMES.map((name, f) => {
        const members = Z.filter((_, i) => FACTION[i] === f)
        return { name, x: members.map((z) => z[0]), y: members.map((z) => z[1]), colour: colours[f], size: 7 }
      }),
    ),
  ]
}

/** An axis range that only grows. */
function useHeldRange(values: number[]): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [-1, 1], 0.05))
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const MODES: { value: Mode; label: string }[] = [
  { value: 'gcn', label: 'tanh GCN' },
  { value: 'linear', label: 'linear Â^K R' },
]

/** Zachary's karate club embedded by an untrained GCN or by linear propagation, coloured by the real split. */
export function KarateEmbedding() {
  const t = useTokens()
  const { values, set } = useParams({ layers: 3, seed: 1, mode: 'gcn' as Mode })
  const { layers, seed, mode } = values

  const Z = useMemo(() => standardise(embed(mode, layers, seed)), [mode, layers, seed])
  const meanProbe = useMemo(() => {
    let s = 0
    for (let k = 1; k <= SEEDS; k++) s += probeAccuracy(embed(mode, layers, 1000 + k))
    return s / SEEDS
  }, [mode, layers])

  const xRange = useHeldRange(Z.map((z) => z[0]))
  const yRange = useHeldRange(Z.map((z) => z[1]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(graphLayers(Z, t), {
        figure: fig,
        x: { label: 'dimension 1', limits: xRange },
        y: { label: 'dimension 2', limits: yRange },
      }),
    [Z, xRange, yRange, t],
  )
  const buildReference = useCallback(
    (fig: Figure) =>
      cartesian(graphLayers(FORCE, t), {
        figure: fig,
        x: { show: false, splitLine: false },
        y: { show: false, splitLine: false },
      }),
    [t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="An untrained GCN on Zachary's karate club"
      controls={
        <>
          <NumberField
            label="propagation layers K"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={0}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="random seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <Choice label="propagation" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
        </>
      }
      readouts={[
        { label: 'linear-probe accuracy, this seed', value: formatNumber(probeAccuracy(Z)) },
        { label: `mean over ${SEEDS} seeds`, value: formatNumber(meanProbe) },
        { label: 'silhouette', value: formatNumber(silhouette(Z)) },
      ]}
      caption="Each member of the club is placed at the 2-D output of a graph network whose weights were never trained, and coloured by the faction they joined when the club split. Grey lines are friendships. With 0 layers the points are a random projection and the factions are mixed; each propagation layer averages every node with its neighbours, and after two or three layers the two factions separate. Linear propagation, Â^K R with a random projection R, does the same without any non-linearity. Step the layers and the random seed with the arrows; the right panel is a force-directed drawing of the same graph for reference."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={350 / 320} build={build} />
        <ResponsiveChart className="min-w-0" aspect={350 / 320} build={buildReference} />
      </div>
    </FigureFrame>
  )
}
