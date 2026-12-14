import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type DimensionModeOption = 'pca_reduced' | 'full_dense' | 'version_drift'

const DIMENSION_MODE_OPTIONS: { value: DimensionModeOption; label: string }[] = [
  { value: 'pca_reduced', label: 'PCA / bottleneck reduction (32 dims -> 2D view)' },
  { value: 'full_dense', label: 'unreduced 768-d embedding (high latency for GBDT)' },
  { value: 'version_drift', label: 'silent upstream encoder update (v1.0 -> v2.0 drift)' },
]

type DownstreamModelOption = 'ridge' | 'gbdt'

const DOWNSTREAM_MODEL_OPTIONS: { value: DownstreamModelOption; label: string }[] = [
  { value: 'ridge', label: 'Linear Ridge Classifier' },
  { value: 'gbdt', label: 'Gradient Boosted Trees (GBDT)' },
]

export function PretrainedEmbeddingsVisualizer() {
  const { values, set } = useParams({
    dimensionMode: 'pca_reduced' as DimensionModeOption,
    downstreamModel: 'gbdt' as DownstreamModelOption,
    latentNoise: 0.15,
  })

  const results = useMemo(() => {
    const rng = new Generator(42)
    const c0X: number[] = []
    const c0Y: number[] = []
    const c1X: number[] = []
    const c1Y: number[] = []
    const c2X: number[] = []
    const c2Y: number[] = []

    const centers: [number, number][] = [
      [-1.5, -0.8],
      [1.4, -0.6],
      [0.1, 1.6],
    ]

    const N_PER_CLASS = 25

    for (let c = 0; c < 3; c++) {
      const [cx, cy] = centers[c]
      for (let i = 0; i < N_PER_CLASS; i++) {
        let x = cx + item(rng.normal([], 0, values.latentNoise))
        let y = cy + item(rng.normal([], 0, values.latentNoise))

        if (values.dimensionMode === 'version_drift') {
          const angle = 0.85
          const rx = x * Math.cos(angle) - y * Math.sin(angle) + 0.4
          const ry = x * Math.sin(angle) + y * Math.cos(angle) - 0.3
          x = rx
          y = ry
        }

        if (c === 0) {
          c0X.push(x)
          c0Y.push(y)
        } else if (c === 1) {
          c1X.push(x)
          c1Y.push(y)
        } else {
          c2X.push(x)
          c2Y.push(y)
        }
      }
    }

    let accuracy = 0
    let latencyMs = 0
    let featureDim = 32

    if (values.dimensionMode === 'full_dense') {
      featureDim = 768
      if (values.downstreamModel === 'ridge') {
        accuracy = 94.2 - values.latentNoise * 20
        latencyMs = 18.5
      } else {
        accuracy = 91.0 - values.latentNoise * 25
        latencyMs = 142.0
      }
    } else if (values.dimensionMode === 'pca_reduced') {
      featureDim = 32
      if (values.downstreamModel === 'ridge') {
        accuracy = 93.8 - values.latentNoise * 18
        latencyMs = 4.2
      } else {
        accuracy = 95.1 - values.latentNoise * 16
        latencyMs = 12.0
      }
    } else {
      featureDim = 32
      accuracy = 38.4
      latencyMs = values.downstreamModel === 'ridge' ? 4.2 : 12.0
    }

    return {
      c0X,
      c0Y,
      c1X,
      c1Y,
      c2X,
      c2Y,
      accuracy: Math.max(0, Math.min(100, accuracy)),
      latencyMs,
      featureDim,
    }
  }, [values.dimensionMode, values.downstreamModel, values.latentNoise])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'semantic cluster A (technology)', x: results.c0X, y: results.c0Y, colour: t.tab0, size: 5 },
          ]),
          points([{ name: 'semantic cluster B (finance)', x: results.c1X, y: results.c1Y, colour: t.tab1, size: 5 }]),
          points([
            { name: 'semantic cluster C (healthcare)', x: results.c2X, y: results.c2Y, colour: t.tab2, size: 5 },
          ]),
        ],
        {
          figure: fig,
          title: 'Semantic embedding projections across categories',
          x: { label: 'latent representation dimension 1', limits: [-3.5, 3.5] as [number, number] },
          y: { label: 'latent representation dimension 2', limits: [-3.0, 3.5] as [number, number] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Frozen pretrained embeddings: dimension compression and upstream version drift"
      caption="Frozen pretrained embeddings used as features for a downstream model. Reducing 768-d embeddings to 32 principal components speeds up GBDT split evaluation by ~12x with negligible loss in accuracy. However, upstream encoder version changes without downstream re-training cause immediate coordinate misalignment and catastrophic accuracy collapse."
      controls={
        <>
          <Select
            label="pipeline state"
            value={values.dimensionMode}
            options={DIMENSION_MODE_OPTIONS}
            onChange={(v) => set({ dimensionMode: v })}
          />
          <Select
            label="downstream model"
            value={values.downstreamModel}
            options={DOWNSTREAM_MODEL_OPTIONS}
            onChange={(v) => set({ downstreamModel: v })}
          />
          <NumberField
            label="embedding variance / noise"
            value={values.latentNoise}
            onChange={(v) => set({ latentNoise: v })}
            min={0.05}
            max={0.4}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'feature dimension', value: `${results.featureDim} dims` },
        { label: 'downstream accuracy', value: `${results.accuracy.toFixed(1)}%` },
        { label: 'training latency', value: `${results.latencyMs.toFixed(1)} ms` },
        {
          label: 'pipeline status',
          value: values.dimensionMode === 'version_drift' ? 'Catastrophic Skew (Drift)' : 'Aligned Representation',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
