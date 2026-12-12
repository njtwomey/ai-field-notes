/**
 * Toy manifolds in three dimensions and the embedding methods of the dimensionality-reduction method explorer. The data
 * come from omai-engine's generators (`swissRoll`, `sCurve`, `moons`, `makeBlobs`) or are composed from its random
 * draws (the tilted circle); every embedding is one omai-engine call (`pca`, `classicalMds`, `kernelPca`, `isomap`,
 * `spectralEmbedding`, `diffusionMap`, `tsne`, `umap`), scored by its `trustworthiness` and `continuity`.
 */
import { generate } from 'omai-engine/data'
import { makeBlobs, moons, sCurve, swissRoll } from 'omai-engine/datasets'
import { pca } from 'omai-engine/decomposition'
import { gram, kernelPca as kernelPcaOf, rbfKernel } from 'omai-engine/kernels'
import { classicalMds, continuity, isomap, spectralEmbedding, trustworthiness, tsne, umap } from 'omai-engine/manifold'
import { pdist, squareform } from 'omai-engine/numerics/geometry'
import { eigh } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'

export type Rows = number[][]

export type Manifold = {
  x: Rows
  /** Intrinsic coordinate used for colouring: position along the manifold, or a cluster label. */
  t: number[]
  /** True when `t` is a cluster label rather than a continuous coordinate. */
  labelled: boolean
  /** The two data axes that show the shape best. */
  view: [number, number]
}

export type DatasetId = 'swiss-roll' | 's-curve' | 'moons' | 'blobs' | 'circle'

/**
 * A manifold generator of the engine: rows and the coordinate along the sheet (its regression target). The height of
 * the Swiss roll (0 to 21 in scikit-learn's version) is scaled to 0 to 10, so 240 points cover the sheet densely enough
 * for a neighbour graph to follow it.
 */
function sheet(generator: typeof swissRoll | typeof sCurve, n: number, seed: number, height = 1): Manifold {
  const g = generate(generator, { knobs: { n, noise: 0 }, key: keyFromPath(0, seed) })
  const x = (toArray(g.data.x) as Rows).map(([a, b, c]) => [a, height * b, c])
  return { x, t: Array.from(toFlat(g.data.y)), labelled: false, view: [0, 2] }
}

/** The engine's two moons (noise 0.08, uniform angles) tilted out of the plane by 0.6 rad about the first axis. */
function moons3d(n: number, seed: number): Manifold {
  const g = generate(moons, { knobs: { n, noise: 0.08, spacing: 'random' }, key: keyFromPath(0, seed) })
  const r = new Generator(keyFromPath(1, seed))
  const c = Math.cos(0.6)
  const s = Math.sin(0.6)
  const x = (toArray(g.data.x) as Rows).map(([u, v]) => {
    const w = 0.08 * item(r.normal([]))
    return [u, c * v - s * w, s * v + c * w]
  })
  return { x, t: Array.from(toFlat(g.data.y)), labelled: true, view: [0, 1] }
}

/** Three Gaussian blobs of standard deviations 0.6, 1.2 and 0.6 at (0, 0, 0), (4, 0, 0) and (0, 8, 2). */
function blobs3d(n: number, seed: number): Manifold {
  const centers = [
    [0, 0, 0],
    [4, 0, 0],
    [0, 8, 2],
  ]
  const g = makeBlobs(keyFromPath(0, seed), { centers, n, sd: [0.6, 1.2, 0.6] })
  return { x: toArray(g.data.x) as Rows, t: Array.from(toFlat(g.data.y)), labelled: true, view: [0, 1] }
}

/** A unit circle in a tilted plane with noise of standard deviation 0.1 in every coordinate. */
function noisyCircle(n: number, seed: number): Manifold {
  const r = new Generator(keyFromPath(0, seed))
  const x: Rows = []
  const t: number[] = []
  for (let i = 0; i < n; i++) {
    const a = 2 * Math.PI * item(r.uniform([]))
    const [u, v] = [Math.cos(a), Math.sin(a)]
    x.push([u + 0.1 * item(r.normal([])), 0.5 * v + 0.1 * item(r.normal([])), 0.866 * v + 0.1 * item(r.normal([]))])
    t.push(a)
  }
  return { x, t, labelled: false, view: [0, 2] }
}

export function manifold(id: DatasetId, n: number, seed = 3): Manifold {
  switch (id) {
    case 'swiss-roll':
      return sheet(swissRoll, n, seed, 10 / 21)
    case 's-curve':
      return sheet(sCurve, n, seed)
    case 'moons':
      return moons3d(n, seed)
    case 'blobs':
      return blobs3d(n, seed)
    case 'circle':
      return noisyCircle(n, seed)
  }
}

/** Euclidean distances between rows. */
export function distances(x: Rows): number[][] {
  return toArray(squareform(pdist(x))) as number[][]
}

/** Mean distance from each point to its k-th nearest neighbour: a local length scale for kernels. */
export function kthDistance(d: number[][], k: number): number {
  return d.reduce((s, row) => s + ([...row].sort((a, b) => a - b)[k] ?? 0), 0) / d.length
}

export type MethodId = 'pca' | 'mds' | 'kpca' | 'isomap' | 'le' | 'dm' | 'tsne' | 'umap'

/**
 * The two-dimensional embedding of the rows by one engine method. k is the neighbourhood size of the graph methods
 * (Isomap, Laplacian eigenmaps, UMAP); kernel PCA uses a Gaussian kernel of width twice the mean distance to the k-th
 * neighbour, and the diffusion map a Gaussian kernel exp(−d²/ε) with √ε that mean distance. t-SNE uses perplexity 30.
 * Isomap needs a connected neighbour graph: when it is not, `y` is null.
 */
export function embed(method: MethodId, x: Rows, d: number[][], k: number, seed = 1): { y: Rows | null } {
  const key = keyFromPath(2, seed)
  switch (method) {
    case 'pca':
      return { y: toArray(pca.with({ nComponents: 2 }).fit({ x }).transform(x)) as Rows }
    case 'mds':
      return { y: classicalMds(d, 2).embedding }
    case 'kpca': {
      const kp = kernelPcaOf(gram(rbfKernel({ lengthScale: 2 * kthDistance(d, k) }), x))
      return { y: (toArray(kp.projections) as Rows).map((r) => [r[0] ?? 0, r[1] ?? 0]) }
    }
    case 'isomap':
      try {
        return { y: isomap({ nNeighbors: k }).fit({ x }).params.embedding }
      } catch {
        return { y: null }
      }
    case 'le':
      return { y: spectralEmbedding({ nNeighbors: k + 1 }).fit({ x }).params.embedding }
    case 'dm':
      return { y: neighbourDiffusionMap(d, k) }
    case 'tsne':
      return { y: tsne.with({ perplexity: 30, maxIter: 500 }).fit({ x }, { key }).params.embedding }
    case 'umap':
      return { y: umap.with({ nNeighbors: k }).fit({ x }, { key }).params.embedding }
  }
}

/** The symmetrised k-nearest-neighbour graph as neighbour sets. */
function neighbourSets(d: number[][], k: number): Set<number>[] {
  const adj = d.map(() => new Set<number>())
  d.forEach((row, i) => {
    const nearest = row
      .map((v, j) => [v, j] as const)
      .filter(([, j]) => j !== i)
      .sort((a, b) => a[0] - b[0])
      .slice(0, k)
    for (const [, j] of nearest) {
      adj[i].add(j)
      adj[j].add(i)
    }
  })
  return adj
}

/**
 * Diffusion map (α = 1, diffusion time 1) with the Gaussian kernel exp(−d²/σ²), σ the mean distance to the k-th
 * neighbour, truncated to the symmetrised k-nearest-neighbour graph plus self-loops: with a few hundred points, a dense
 * kernel wide enough to connect the sheet also leaks between the layers of a roll. The Markov matrix is diagonalised
 * through its symmetric conjugate S = D^(−1/2) K D^(−1/2) with the engine's `eigh`; coordinates are the second and third
 * right eigenvectors D^(−1/2) v scaled by their eigenvalues. Stands in for a neighbour-truncated kernel in the engine's
 * `diffusionMap`, which keeps the dense kernel.
 */
export function neighbourDiffusionMap(d: number[][], k: number): Rows {
  const n = d.length
  const sigma = kthDistance(d, k)
  const adj = neighbourSets(d, k)
  const kern = d.map((row, i) =>
    row.map((v, j) => (i === j || adj[i].has(j) ? Math.exp(-(v * v) / (sigma * sigma)) : 0)),
  )
  // α = 1: divide out the sampling density so that the geometry, not the density, drives the diffusion.
  const q = kern.map((r) => r.reduce((s, v) => s + v, 0))
  const k1 = kern.map((r, i) => r.map((v, j) => v / (q[i] * q[j])))
  const deg = k1.map((r) => r.reduce((s, v) => s + v, 0))
  const vol = deg.reduce((s, v) => s + v, 0)
  const sym = k1.map((r, i) => r.map((v, j) => v / Math.sqrt(deg[i] * deg[j])))
  // eigh sorts ascending: the trivial eigenvalue 1 is last, the next two precede it.
  const { eigenvalues, eigenvectors } = eigh(sym)
  const values = toFlat(eigenvalues)
  const vectors = toArray(eigenvectors) as number[][]
  return Array.from({ length: n }, (_, i) =>
    [n - 2, n - 3].map(
      (c) => ((vectors[i][c] ?? 0) / Math.sqrt(deg[i])) * Math.max(values[c] ?? 0, 0) * Math.sqrt(vol),
    ),
  )
}

/** Trustworthiness and continuity of an embedding at neighbourhood size k (both 1 for a perfect embedding). */
export function neighbourQuality(x: Rows, y: Rows, k: number): { trust: number; cont: number } {
  return { trust: trustworthiness(x, y, k), cont: continuity(x, y, k) }
}

/**
 * Accuracy of the best linear split of two labelled groups in the plane: project onto Fisher's direction
 * S_W⁻¹(m₁ − m₀) and try every threshold.
 */
export function linearSplitAccuracy(z: Rows, labels: number[]): number {
  const mean = (g: number) => {
    const pts = z.filter((_, i) => labels[i] === g)
    return [0, 1].map((k) => pts.reduce((s, p) => s + p[k], 0) / pts.length)
  }
  const m = [mean(0), mean(1)]
  const s = [
    [1e-12, 0],
    [0, 1e-12],
  ]
  z.forEach((p, i) => {
    const c = m[labels[i]]
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) s[a][b] += (p[a] - c[a]) * (p[b] - c[b])
  })
  const det = s[0][0] * s[1][1] - s[0][1] * s[1][0]
  const dm = [m[1][0] - m[0][0], m[1][1] - m[0][1]]
  const w = [(s[1][1] * dm[0] - s[0][1] * dm[1]) / det, (-s[1][0] * dm[0] + s[0][0] * dm[1]) / det]
  const proj = z.map((p, i) => [w[0] * p[0] + w[1] * p[1], labels[i]]).sort((a, b) => a[0] - b[0])
  // Sweep the threshold: everything at or below position i is called group 0.
  let best = 0
  let zerosBelow = 0
  const ones = labels.filter((l) => l === 1).length
  let onesBelow = 0
  for (let i = -1; i < proj.length; i++) {
    if (i >= 0 && proj[i][1] === 0) zerosBelow++
    else if (i >= 0) onesBelow++
    const correct = zerosBelow + (ones - onesBelow)
    best = Math.max(best, correct, labels.length - correct)
  }
  return best / labels.length
}
