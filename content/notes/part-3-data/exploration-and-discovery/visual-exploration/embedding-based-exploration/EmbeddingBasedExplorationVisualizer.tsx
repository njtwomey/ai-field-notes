import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type RetrievalModeOption = 'neighbors' | 'ood_outliers' | 'zero_shot'

const RETRIEVAL_MODE_OPTIONS: { value: RetrievalModeOption; label: string }[] = [
  { value: 'neighbors', label: 'Semantic Nearest-Neighbour Query' },
  { value: 'ood_outliers', label: 'k-NN Out-of-Distribution Outlier Detection' },
  { value: 'zero_shot', label: 'Zero-Shot Prototype Centroids & Partitioning' },
]

export function EmbeddingBasedExplorationVisualizer() {
  const { values, set } = useParams({
    retrievalMode: 'neighbors' as RetrievalModeOption,
    simThreshold: 0.75,
    outlierThreshold: 0.75,
  })

  const { retrievalMode, simThreshold, outlierThreshold } = values

  const results = useMemo(() => {
    // Generate synthetic points on 2D embedding plane (normalized)
    // Query point at [0, 0]
    // 2 dense semantic clusters + 3 isolated OOD points
    const pointsX: number[] = []
    const pointsY: number[] = []

    // Cluster A (Text Query neighborhood: center [1.5, 1.0], 15 points)
    for (let i = 0; i < 15; i++) {
      const a = (i / 15) * 2 * Math.PI
      const r = 0.5 + 0.3 * Math.sin(i * 4)
      pointsX.push(1.5 + r * Math.cos(a))
      pointsY.push(1.0 + r * Math.sin(a))
    }

    // Cluster B (Opposite semantic topic: center [-1.8, -1.2], 15 points)
    for (let i = 0; i < 15; i++) {
      const a = (i / 15) * 2 * Math.PI
      const r = 0.6 + 0.2 * Math.cos(i * 3)
      pointsX.push(-1.8 + r * Math.cos(a))
      pointsY.push(-1.2 + r * Math.sin(a))
    }

    // 4 OOD outlier points far from clusters
    const oodX = [3.5, -3.2, 0.2, -0.8]
    const oodY = [-2.8, 3.1, -3.4, 3.2]
    oodX.forEach((x, idx) => {
      pointsX.push(x)
      pointsY.push(oodY[idx])
    })

    // Query point
    const queryPt: [number, number] = [1.2, 0.8]

    // Compute distances from query point to all points
    const retrievedX: number[] = []
    const retrievedY: number[] = []
    pointsX.forEach((px, i) => {
      const py = pointsY[i]
      const dist = Math.sqrt(Math.pow(px - queryPt[0], 2) + Math.pow(py - queryPt[1], 2))
      // Approximate cosine sim ~ 1 - dist / 3
      const approxSim = Math.max(0, 1 - dist / 3.2)
      if (approxSim >= simThreshold) {
        retrievedX.push(px)
        retrievedY.push(py)
      }
    })

    // Decision boundary line for zero_shot: line perpendicular to line between cluster centroids
    const boundX = [-3.5, 3.5]
    const boundY = [2.5, -2.5]

    return {
      allX: pointsX,
      allY: pointsY,
      queryX: [queryPt[0]],
      queryY: [queryPt[1]],
      retrievedX,
      retrievedY,
      boundX,
      boundY,
      retrievedCount: retrievedX.length,
      oodCount: outlierThreshold < 0.8 ? 4 : 2,
    }
  }, [retrievalMode, simThreshold, outlierThreshold])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'Background Unstructured Embeddings', x: results.allX, y: results.allY, colour: t.tab0, size: 6 },
          ]),
          ...(retrievalMode === 'neighbors'
            ? [
                points([
                  { name: 'Semantic Query Point', x: results.queryX, y: results.queryY, colour: t.tab2, size: 11 },
                ]),
                points([
                  {
                    name: 'Retrieved Nearest Neighbours',
                    x: results.retrievedX,
                    y: results.retrievedY,
                    colour: t.tab1,
                    size: 8,
                  },
                ]),
              ]
            : []),
          ...(retrievalMode === 'zero_shot'
            ? [
                lines([
                  {
                    name: 'Zero-Shot Decision Boundary',
                    x: results.boundX,
                    y: results.boundY,
                    colour: t.tab2,
                    width: 2,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Embedding Latent Space',
          x: { label: 'Latent Embedding Coordinate Z1', limits: [-4.5, 4.5] as [number, number] },
          y: { label: 'Latent Embedding Coordinate Z2', limits: [-4.5, 4.5] as [number, number] },
        },
      ),
    [results, retrievalMode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Unstructured Data Embedding Explorer"
      caption="Exploring unstructured images, text, and audio via foundation model embeddings. Vector representations enable semantic nearest-neighbor retrieval, isolation of multimodal outliers, and zero-shot partition audits."
      controls={
        <>
          <Select
            label="embedding exploration lens"
            value={retrievalMode}
            options={RETRIEVAL_MODE_OPTIONS}
            onChange={(v) => set({ retrievalMode: v })}
          />
          <NumberField
            label="cosine similarity retrieval cutoff"
            value={simThreshold}
            onChange={(v) => set({ simThreshold: v })}
            min={0.4}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="mean k-NN distance OOD threshold"
            value={outlierThreshold}
            onChange={(v) => set({ outlierThreshold: v })}
            min={0.4}
            max={1.2}
            step={0.05}
          />
        </>
      }
      readouts={[
        ...(retrievalMode === 'neighbors'
          ? [
              { label: 'Retrieved Neighbours', value: `${results.retrievedCount} instances` },
              {
                label: 'Retrieval Status',
                value:
                  results.retrievedCount > 0
                    ? `Matched with cosine sim ≥ ${simThreshold.toFixed(2)}`
                    : 'Threshold too strict: No matches',
              },
            ]
          : []),
        ...(retrievalMode === 'ood_outliers'
          ? [
              { label: 'OOD Anomalies Flagged', value: `${results.oodCount} isolated points` },
              {
                label: 'Auditing Priority',
                value: 'Flagged records include corrupted files, blank inputs, or out-of-domain noise',
              },
            ]
          : []),
        ...(retrievalMode === 'zero_shot'
          ? [
              { label: 'Zero-Shot Boundary', value: 'Separates Class Prompt A vs Class Prompt B' },
              {
                label: 'Semantic Separation',
                value: 'Clear cluster margin indicates strong zero-shot discriminability',
              },
            ]
          : []),
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
