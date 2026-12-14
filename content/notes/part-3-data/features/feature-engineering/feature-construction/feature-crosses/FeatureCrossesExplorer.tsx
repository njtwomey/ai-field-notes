import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const SAMPLE_SIZE = 120

type ModelTypeOption = 'linear_raw' | 'binned_cross' | 'hashed_cross'

const MODEL_TYPE_OPTIONS: { value: ModelTypeOption; label: string }[] = [
  { value: 'linear_raw', label: 'linear model without crosses (additive only)' },
  { value: 'binned_cross', label: 'binned feature cross ($K \\times K$ grid bins)' },
  { value: 'hashed_cross', label: 'hashed feature cross ($B$ hash buckets)' },
]

export function FeatureCrossesExplorer() {
  const { values, set } = useParams({ modelType: 'linear_raw' as ModelTypeOption, numBins: 4, hashBuckets: 8 })

  const results = useMemo(() => {
    const rng = new Generator(7)
    const pointsX1: number[] = []
    const pointsX2: number[] = []
    const trueLabels: number[] = []

    // 120 points on a 2x2 XOR checkerboard:
    // If sign(X1) * sign(X2) > 0 => class 1 (red), else class 0 (blue)
    for (let i = 0; i < SAMPLE_SIZE; i++) {
      const quad = i % 4
      let cx = 1
      let cy = 1
      let label = 1
      if (quad === 1) {
        cx = -1
        cy = 1
        label = 0
      } else if (quad === 2) {
        cx = -1
        cy = -1
        label = 1
      } else if (quad === 3) {
        cx = 1
        cy = -1
        label = 0
      }

      const x1 = cx * 1.1 + item(rng.normal([], 0, 0.35))
      const x2 = cy * 1.1 + item(rng.normal([], 0, 0.35))
      pointsX1.push(x1)
      pointsX2.push(x2)
      trueLabels.push(label)
    }

    const K = values.numBins
    const B = values.hashBuckets
    let correct = 0
    let paramCount = 2
    let collisionCount = 0

    const predClasses: number[] = []

    if (values.modelType === 'linear_raw') {
      // Pure additive linear model: w0 + w1*X1 + w2*X2
      // For XOR, best linear hyperplane achieves 50% accuracy!
      // Pure additive linear model: w0 + w1*X1 + w2*X2
      // For XOR, best linear hyperplane achieves 50% accuracy!
      paramCount = 2
      for (let i = 0; i < SAMPLE_SIZE; i++) {
        // Linear separator cannot separate XOR: predicts majority or diagonal
        // Linear separator cannot separate XOR: predicts majority or diagonal
        const pred = pointsX1[i] + pointsX2[i] > 0 ? 1 : 0
        predClasses.push(pred)
        if (pred === trueLabels[i]) correct++
      }
    } else if (values.modelType === 'binned_cross') {
      // Binned cross: discretize X1 and X2 into K intervals in [-2.5, 2.5]
      // Full grid has K * K parameters
      // Binned cross: discretize X1 and X2 into K intervals in [-2.5, 2.5]
      // Full grid has K * K parameters
      paramCount = K * K

      // Learn cell weights by majority vote in each (b1, b2) cell
      const cellVotes: { [key: string]: { pos: number; neg: number } } = {}
      for (let i = 0; i < SAMPLE_SIZE; i++) {
        const b1 = Math.min(K - 1, Math.max(0, Math.floor(((pointsX1[i] + 2.5) / 5.0) * K)))
        const b2 = Math.min(K - 1, Math.max(0, Math.floor(((pointsX2[i] + 2.5) / 5.0) * K)))
        const key = `${b1}_${b2}`
        if (!cellVotes[key]) cellVotes[key] = { pos: 0, neg: 0 }
        if (trueLabels[i] === 1) cellVotes[key].pos++
        else cellVotes[key].neg++
      }

      for (let i = 0; i < SAMPLE_SIZE; i++) {
        const b1 = Math.min(K - 1, Math.max(0, Math.floor(((pointsX1[i] + 2.5) / 5.0) * K)))
        const b2 = Math.min(K - 1, Math.max(0, Math.floor(((pointsX2[i] + 2.5) / 5.0) * K)))
        const key = `${b1}_${b2}`
        const v = cellVotes[key] || { pos: 0, neg: 0 }
        const pred = v.pos >= v.neg ? 1 : 0
        predClasses.push(pred)
        if (pred === trueLabels[i]) correct++
      }
    } else {
      // Hashed feature cross: hash (b1, b2) into B buckets
      // Hashed feature cross: hash (b1, b2) into B buckets
      paramCount = B
      const bucketOccupants: { [b: number]: Set<string> } = {}
      const bucketVotes: { [b: number]: { pos: number; neg: number } } = {}

      for (let i = 0; i < SAMPLE_SIZE; i++) {
        const b1 = Math.min(K - 1, Math.max(0, Math.floor(((pointsX1[i] + 2.5) / 5.0) * K)))
        const b2 = Math.min(K - 1, Math.max(0, Math.floor(((pointsX2[i] + 2.5) / 5.0) * K)))
        const key = `${b1}_${b2}`
        // Simple hash function
        const hash = Math.abs((b1 * 31 + b2 * 17 + 7) % B)
        if (!bucketOccupants[hash]) bucketOccupants[hash] = new Set()
        bucketOccupants[hash].add(key)

        if (!bucketVotes[hash]) bucketVotes[hash] = { pos: 0, neg: 0 }
        if (trueLabels[i] === 1) bucketVotes[hash].pos++
        else bucketVotes[hash].neg++
      }

      // Count collisions (buckets with >1 active cell key)
      for (let b = 0; b < B; b++) {
        if (bucketOccupants[b] && bucketOccupants[b].size > 1) {
          collisionCount += bucketOccupants[b].size - 1
        }
      }

      for (let i = 0; i < SAMPLE_SIZE; i++) {
        const b1 = Math.min(K - 1, Math.max(0, Math.floor(((pointsX1[i] + 2.5) / 5.0) * K)))
        const b2 = Math.min(K - 1, Math.max(0, Math.floor(((pointsX2[i] + 2.5) / 5.0) * K)))
        const hash = Math.abs((b1 * 31 + b2 * 17 + 7) % B)
        const v = bucketVotes[hash] || { pos: 0, neg: 0 }
        const pred = v.pos >= v.neg ? 1 : 0
        predClasses.push(pred)
        if (pred === trueLabels[i]) correct++
      }
    }

    const accuracy = correct / SAMPLE_SIZE

    // Separate into true positive, false, etc. for visualizer
    const class0X: number[] = []
    const class0Y: number[] = []
    const class1X: number[] = []
    const class1Y: number[] = []

    for (let i = 0; i < SAMPLE_SIZE; i++) {
      if (trueLabels[i] === 0) {
        class0X.push(pointsX1[i])
        class0Y.push(pointsX2[i])
      } else {
        class1X.push(pointsX1[i])
        class1Y.push(pointsX2[i])
      }
    }

    return {
      class0X,
      class0Y,
      class1X,
      class1Y,
      accuracy,
      paramCount,
      collisionCount,
    }
  }, [values.modelType, values.numBins, values.hashBuckets])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'ground truth class 0 (blue quadrants)',
              x: results.class0X,
              y: results.class0Y,
              colour: t.tab0,
              size: 5,
            },
          ]),
          points([
            {
              name: 'ground truth class 1 (orange quadrants)',
              x: results.class1X,
              y: results.class1Y,
              colour: t.tab1,
              size: 5,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'XOR feature space and observation classes',
          x: { label: 'feature $x_1$', limits: [-2.5, 2.5] as [number, number] },
          y: { label: 'feature $x_2$', limits: [-2.5, 2.5] as [number, number] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Non-linear decision boundaries via binned and hashed feature crosses"
      caption="Evaluating linear models on a 2D non-linear XOR checkerboard. A standard linear model without crosses can only learn a planar hyperplane, capping accuracy at 50%. Discretizing continuous coordinates and constructing Cartesian crosses ($\mathrm{bin}(x_1) \times \mathrm{bin}(x_2)$) creates $K^2$ synthetic terms, allowing a linear model to learn independent cell weights and achieve 100% accuracy. Hashing crosses into $B$ fixed buckets bounds memory at scale, trading mild collision noise for constant storage."
      controls={
        <>
          <Select
            label="feature representation"
            value={values.modelType}
            options={MODEL_TYPE_OPTIONS}
            onChange={(v) => set({ modelType: v })}
          />
          <NumberField
            label="bins per dimension $K$"
            value={values.numBins}
            onChange={(v) => set({ numBins: v })}
            min={2}
            max={6}
            step={1}
            integer
          />
          <NumberField
            label="hash table size $B$"
            value={values.hashBuckets}
            onChange={(v) => set({ hashBuckets: v })}
            min={4}
            max={32}
            integer
          />
        </>
      }
      readouts={[
        { label: 'model accuracy', value: `${(results.accuracy * 100).toFixed(1)}%` },
        { label: 'feature parameters', value: `${results.paramCount} weights` },
        {
          label: 'hash collisions',
          value: values.modelType === 'hashed_cross' ? `${results.collisionCount} collisions` : 'None (exact)',
        },
        { label: 'expressivity', value: results.accuracy > 0.85 ? 'Non-linear Separable' : 'Linearly Underfitting' },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
