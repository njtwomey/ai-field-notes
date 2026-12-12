/**
 * Linear regions of a ReLU network, composed from omai-engine calls: run the network layer by layer on a set of
 * points, record which ReLU units are active at each point, and number the distinct activation patterns. Points with
 * the same pattern lie in the same linear region, where the network is one affine function. Stands in for a missing
 * engine method (activationPatterns and linearRegions in omai-engine/nn; see OMAI_ENGINE_GAPS.md, section
 * foundations-1).
 */

import type { Module } from 'omai-engine/nn'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'

export type Patterns = {
  /** The region number of each point, in order of first appearance. */
  ids: number[]
  /** The number of distinct activation patterns among the points. */
  count: number
}

/** The activation pattern of every point under a sequential network built from Linear and ReLU modules. */
export function activationPatterns(net: Module, points: readonly (readonly number[])[]): Patterns {
  const n = points.length
  const codes = new Array<string>(n).fill('')
  let h: Value = tensor(points.map((p) => [...p]))
  for (const [, child] of net.children()) {
    // children() types each child as Module<never, unknown>; a sequential perceptron's children map tensors to tensors.
    const layer = child as unknown as Module
    h = layer.forward(h)
    if (layer.kind !== 'ReLU') continue
    const a = toFlat(h)
    const w = h.shape[1]
    for (let p = 0; p < n; p++) {
      let s = ''
      for (let j = 0; j < w; j++) s += a[p * w + j] > 0 ? '1' : '0'
      codes[p] += s
    }
  }
  const index = new Map<string, number>()
  const ids = codes.map((c) => {
    let id = index.get(c)
    if (id === undefined) index.set(c, (id = index.size))
    return id
  })
  return { ids, count: index.size }
}

/** Zaslavsky's count: m lines in general position cut the plane into 1 + m + m(m − 1)/2 regions. */
export const planeRegions = (m: number): number => 1 + m + (m * (m - 1)) / 2

/** Montúfar's lower bound on the most regions of L hidden layers of width m ≥ 2 on 2 inputs. */
export const deepPlaneRegionsLowerBound = (m: number, depth: number): number =>
  Math.floor(m / 2) ** (2 * (depth - 1)) * planeRegions(m)
