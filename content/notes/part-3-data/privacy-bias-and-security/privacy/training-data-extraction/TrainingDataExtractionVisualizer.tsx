import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ModelScale = '7b' | '70b'

const MODEL_SCALE_OPTIONS: { value: ModelScale; label: string }[] = [
  { value: '70b', label: '70B Parameter Model (High memorization capacity)' },
  { value: '7b', label: '7B Parameter Model (Moderate memorization capacity)' },
]

type DedupState = 'raw' | 'deduplicated'

const DEDUP_STATE_OPTIONS: { value: DedupState; label: string }[] = [
  { value: 'raw', label: 'Raw Web Crawl (Unfiltered duplicates $C \\in [1, 40]$)' },
  { value: 'deduplicated', label: 'Deduplicated Corpus (Near-dedup caps $C = 1$: Lee 2022)' },
]

export function TrainingDataExtractionVisualizer() {
  const { values, set } = useParams({
    modelScale: '70b' as ModelScale,
    dedupState: 'raw' as DedupState,
    duplicationCount: 10,
  })

  const results = useMemo(() => {
    // Generate extraction probability curves across duplication count C in [1, 40]
    const cGrid: number[] = []
    const prob70bGrid: number[] = []
    const prob7bGrid: number[] = []

    for (let c = 1; c <= 40; c++) {
      cGrid.push(c)
      // Super-linear scaling: P(extract | C) = 1 - exp(-k * C^1.4)
      const p70 = Math.min(100, 100 * (1 - Math.exp(-0.045 * c ** 1.35)))
      const p7 = Math.min(100, 100 * (1 - Math.exp(-0.015 * c ** 1.25)))
      prob70bGrid.push(p70)
      prob7bGrid.push(p7)
    }

    // Evaluated at user slider
    const effectiveC = values.dedupState === 'deduplicated' ? 1 : values.duplicationCount
    const is70b = values.modelScale === '70b'

    const currentProb = is70b
      ? Math.min(100, 100 * (1 - Math.exp(-0.045 * effectiveC ** 1.35)))
      : Math.min(100, 100 * (1 - Math.exp(-0.015 * effectiveC ** 1.25)))

    let riskLevel = 'Low Risk (< 5% extraction)'
    if (currentProb > 60) {
      riskLevel = 'Critical (High Verbatim Extraction Risk)'
    } else if (currentProb > 25) {
      riskLevel = 'Elevated Risk'
    }

    return {
      cGrid,
      activeGrid: is70b ? prob70bGrid : prob7bGrid,
      effectiveC,
      currentProb,
      riskLevel,
    }
  }, [values.modelScale, values.dedupState, values.duplicationCount])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'verbatim extraction probability curve $P(\\text{extract} \\mid C)$',
              x: results.cGrid,
              y: results.activeGrid,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current sequence operating point',
              x: [results.effectiveC],
              y: [results.currentProb],
              colour: t.tab1,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Extraction probability as a function of training duplication count',
          x: { label: 'sequence occurrence frequency in training corpus $C$ (duplicates)', limits: [1, 40] },
          y: { label: 'verbatim training data extraction probability (%)', limits: [0, 105] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training-data extraction: duplicate amplification and super-linear memorization"
      caption="Evaluating training data extraction risk in large language models. The probability of extracting a verbatim training sequence scales super-linearly with its duplication count $C$ in the pretraining corpus. Larger models (70B) memorize duplicated sequences at significantly lower thresholds. Applying MinHash deduplication caps sequence multiplicity to $C = 1$, suppressing extraction risk by over 80%."
      controls={
        <>
          <Select
            label="model capacity"
            value={values.modelScale}
            options={MODEL_SCALE_OPTIONS}
            onChange={(v) => set({ modelScale: v })}
          />
          <Select
            label="corpus preprocessing"
            value={values.dedupState}
            options={DEDUP_STATE_OPTIONS}
            onChange={(v) => set({ dedupState: v })}
          />
          <NumberField
            label="raw sequence duplicate count $C$"
            value={values.duplicationCount}
            onChange={(v) => set({ duplicationCount: v })}
            min={1}
            max={40}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'effective duplicate count', value: `${results.effectiveC} copies in corpus` },
        { label: 'verbatim extraction probability', value: `${results.currentProb.toFixed(1)}%` },
        { label: 'privacy risk classification', value: results.riskLevel },
        {
          label: 'deduplication benefit',
          value:
            values.dedupState === 'deduplicated' ? 'Protected by Deduplication (C=1)' : 'Unmitigated Duplication Risk',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
