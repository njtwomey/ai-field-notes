import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, points, type PointSet } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select } from 'omai-render/react'
import { interpolateColours } from 'omai-render/theme'
import { swissRollEmbedding } from 'omai-engine/datasets'
import { pca } from 'omai-engine/decomposition'
import { gram, kernelPca, rbfKernel } from 'omai-engine/kernels'
import { classicalMds, isomap, locallyLinearEmbedding, mds, spectralEmbedding } from 'omai-engine/manifold'
import { pdist, squareform } from 'omai-engine/numerics/geometry'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { add, mul, toArray, toFlat } from 'omai-engine/tensor'
import { fitRange } from '../../_shared/charts'

const METHOD_OPTIONS = [
  { value: 'lle', label: 'LLE (Locally Linear Embedding)' },
  { value: 'isomap', label: 'Isomap' },
  { value: 'eigenmaps', label: 'Laplacian eigenmaps' },
  { value: 'pca', label: 'PCA' },
  { value: 'mds', label: 'classical MDS' },
  { value: 'smacof', label: 'metric MDS (SMACOF)' },
  { value: 'kpca', label: 'kernel PCA (RBF, ℓ = 4)' },
] as const

type MethodKey = (typeof METHOD_OPTIONS)[number]['value']

/** Colour bands along the roll: the points are drawn in this many sets, each one colour of the sequential ramp. */
const BANDS = 16

/**
 * n points of the Swiss roll (sklearn's make_swiss_roll with height 8): t = 1.5π(1 + 2u) along the spiral, a height
 * uniform on [0, 8], Gaussian noise of standard deviation 0.1 on every coordinate. Rows and the position t of each.
 */
function swissRoll(n: number): { x: number[][]; t: number[] } {
  const t = toFlat(uniform(keyFromPath(0, 'content/embed/swiss-roll', 't'), [n])).map(
    (u) => 1.5 * Math.PI * (1 + 2 * u),
  )
  const h = toFlat(uniform(keyFromPath(0, 'content/embed/swiss-roll', 'height'), [n])).map((u) => 8 * u)
  const noise = mul(normal(keyFromPath(0, 'content/embed/swiss-roll', 'noise'), [n, 3]), 0.1)
  return { x: toArray(add(swissRollEmbedding(t, h), noise)) as number[][], t }
}

/** A range fixed when `key` changes and kept while it stays the same. */
function useRangeAtKey(fit: Range, key: string): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  if (held.key !== key) {
    setHeld({ key, range: fit })
    return fit
  }
  return held.range
}

export function ManifoldExplorer() {
  const [method, setMethod] = useState<MethodKey>('lle')
  const [kNeighbours, setKNeighbours] = useState(10)
  const [nPoints, setNPoints] = useState(300)

  const data = useMemo(() => swissRoll(nPoints), [nPoints])

  const embedded = useMemo(() => {
    const x = data.x
    const distances = () => toArray(squareform(pdist(x))) as number[][]
    let rows: number[][]
    switch (method) {
      case 'pca':
        rows = toArray(pca.with({ nComponents: 2 }).fit({ x }).transform(x)) as number[][]
        break
      case 'mds':
        rows = classicalMds(distances(), 2).embedding
        break
      case 'smacof':
        // SMACOF from the classical MDS configuration, at most 80 Guttman transforms.
        rows = mds
          .with({ variant: 'metric', maxIter: 80, eps: 1e-9, init: classicalMds(distances(), 2).embedding })
          .fit({ x }).params.embedding
        break
      case 'kpca':
        rows = toArray(kernelPca(gram(rbfKernel({ lengthScale: 4 }), x), { nComponents: 2 }).projections) as number[][]
        break
      case 'isomap':
        rows = isomap({ nNeighbors: kNeighbours }).fit({ x }).params.embedding
        break
      case 'eigenmaps':
        // scikit-learn's neighbour count includes the point itself: k others are k + 1 here.
        rows = spectralEmbedding({ nNeighbors: kNeighbours + 1 }).fit({ x }).params.embedding
        break
      case 'lle':
      default:
        rows = locallyLinearEmbedding({ nNeighbors: kNeighbours }).fit({ x }).params.embedding
        break
    }
    return { x: rows.map((r) => r[0]), y: rows.map((r) => r[1]) }
  }, [method, kNeighbours, data])

  // One point set per band of t, coloured along the sequential ramp, all under one legend name.
  const bands = useMemo((): PointSet[] => {
    const t = data.t
    const lo = Math.min(...t)
    const hi = Math.max(...t)
    const band = t.map((v) => Math.min(BANDS - 1, Math.floor((BANDS * (v - lo)) / Math.max(1e-6, hi - lo))))
    return Array.from({ length: BANDS }, (_, b) => {
      const idx = band.flatMap((v, i) => (v === b ? [i] : []))
      return {
        name: 'points',
        x: idx.map((i) => embedded.x[i]),
        y: idx.map((i) => embedded.y[i]),
        colour: interpolateColours(palette.sequential, (b + 0.5) / BANDS),
      }
    }).filter((s) => s.x.length > 0)
  }, [data, embedded])

  const xRange = useRangeAtKey(fitRange(embedded.x), method)
  const yRange = useRangeAtKey(fitRange(embedded.y), method)

  const build = useCallback(
    (fig: Figure) =>
      cartesian([points(bands)], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'z₀', limits: xRange },
        y: { label: 'z₁', limits: yRange },
      }),
    [bands, xRange, yRange],
  )

  const isNeighbourMethod = method === 'lle' || method === 'isomap' || method === 'eigenmaps'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Unrolling the Swiss roll: linear vs manifold embeddings"
      purpose="Every method maps the 3-D Swiss roll to the 2-D plane. Point colour represents intrinsic position along the roll spiral. A successful manifold embedding unwraps the spiral into a continuous strip, preserving the rainbow ordering."
      controls={
        <>
          <Select label="Method" options={METHOD_OPTIONS} value={method} onChange={setMethod} />
          {isNeighbourMethod && (
            <NumberField
              label="Neighbours k"
              value={kNeighbours}
              onChange={setKNeighbours}
              min={4}
              max={30}
              step={1}
              integer
              ladder={[6, 8, 10, 15, 20]}
            />
          )}
          <NumberField
            label="Points n"
            value={nPoints}
            onChange={setNPoints}
            min={100}
            max={600}
            step={50}
            integer
            ladder={[150, 300, 450]}
          />
        </>
      }
      readouts={[
        { label: 'Method', value: METHOD_OPTIONS.find((m) => m.value === method)?.label ?? method },
        { label: 'Sample size', value: String(nPoints) },
        ...(isNeighbourMethod ? [{ label: 'k (neighbours)', value: String(kNeighbours) }] : []),
      ]}
      caption="Linear methods (PCA, classical and metric MDS on Euclidean distances) project opposite layers of the spiral onto each other and mix colours. Isomap uses shortest graph paths to unroll the sheet into a rectangular sheet; LLE and Laplacian eigenmaps reconstruct local patches, unfolding the manifold without requiring global Euclidean distance preservation."
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
