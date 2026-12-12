/**
 * Figure code for BIRCH, composed from omai-engine calls: a stream of points from three Gaussian blobs (`makeBlobs`),
 * the clustering-feature tree after each insertion (`birchAlgorithm` through `iterate`, `birchLeaves`), and the final
 * global clustering of the leaf subclusters by Ward agglomeration (`birch`), scored by `adjustedRandScore`.
 */
import { birch, birchAlgorithm, birchLeaves, type BirchState, type CfSubcluster } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { adjustedRandScore } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** 120 points from three blobs of 40 (sd 0.6, centres (0, 0), (4, 0) and (2, 3.5)) in a random order, and their blobs. */
export function blobStream(seed: number): { x: number[][]; y: number[] } {
  const { data } = makeBlobs(keyFromPath(0, seed), {
    centers: [
      [0, 0],
      [4, 0],
      [2, 3.5],
    ],
    sd: 0.6,
    counts: [40, 40, 40],
  })
  return { x: toArray(data.x) as number[][], y: Array.from(toFlat(data.y), Number) }
}

/** A subcluster summarised for drawing: its count, centroid LS / N and radius √(SS / N − ‖LS / N‖²). */
export interface SubclusterView {
  readonly n: number
  readonly centre: [number, number]
  readonly radius: number
}

export function subclusterView(cf: CfSubcluster): SubclusterView {
  const c: [number, number] = [cf.ls[0] / cf.n, cf.ls[1] / cf.n]
  const r2 = cf.ss / cf.n - (c[0] * c[0] + c[1] * c[1])
  return { n: cf.n, centre: c, radius: Math.sqrt(Math.max(0, r2)) }
}

/** A node of the tree laid out for the site `Diagram`: grid position, depth, points below it, entries, its parent. */
export interface TreeNodeView {
  readonly id: number
  readonly x: number
  readonly depth: number
  readonly points: number
  readonly entries: number
  readonly leaf: boolean
  readonly parent: number
}

/** The tree of a state laid out top-down: leaves left to right in the order of a depth-first walk, parents centred. */
export function treeLayout(state: BirchState): TreeNodeView[] {
  const out: TreeNodeView[] = []
  let nextLeaf = 0
  const walk = (id: number, depth: number, parent: number): number => {
    const node = state.nodes[id]
    const points = node.subs.reduce((s, c) => s + c.n, 0)
    if (node.leaf || node.subs.every((s) => s.child < 0)) {
      const x = nextLeaf++
      out.push({ id, x, depth, points, entries: node.subs.length, leaf: true, parent })
      return x
    }
    const xs = node.subs.map((s) => walk(s.child, depth + 1, id))
    const x = (Math.min(...xs) + Math.max(...xs)) / 2
    out.push({ id, x, depth, points, entries: node.subs.length, leaf: false, parent })
    return x
  }
  if (state.nodes.length) walk(state.root, 0, -1)
  return out
}

/** One frame of the stream: how many points are in, the leaf subclusters and the tree. */
export interface BirchFrame {
  readonly inserted: number
  readonly subclusters: SubclusterView[]
  readonly tree: TreeNodeView[]
  readonly height: number
}

/** Every state of BIRCH on the stream, one insertion per frame, and the final Ward clustering of the subclusters. */
export function birchRun(
  x: number[][],
  y: number[],
  threshold: number,
  branchingFactor: number,
): { frames: BirchFrame[]; labels: number[]; subclusterLabels: number[]; ari: number } {
  const frames: BirchFrame[] = []
  for (const { state } of iterate(birchAlgorithm(x, { threshold, branchingFactor }), { maxSteps: x.length })) {
    const tree = treeLayout(state)
    frames.push({
      inserted: state.inserted,
      subclusters: birchLeaves(state).map(subclusterView),
      tree,
      height: tree.length ? Math.max(...tree.map((t) => t.depth)) + 1 : 0,
    })
  }
  const fit = birch.with({ threshold, branchingFactor, nClusters: 3 }).fit({ x })
  return {
    frames,
    labels: fit.params.labels,
    subclusterLabels: fit.params.subclusterLabels,
    ari: adjustedRandScore(y, fit.params.labels).estimate.value,
  }
}
