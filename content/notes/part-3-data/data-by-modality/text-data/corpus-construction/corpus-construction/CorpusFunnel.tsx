import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

const ARCHETYPES = {
  fineweb: {
    label: 'FineWeb (aggressive web decanting)',
    baseTokens: 100,
    heuristicRetention: 0.58,
    qualityRetention: 0.72,
    dedupRetention: 0.62,
    piiRetention: 0.98,
  },
  refinedweb: {
    label: 'RefinedWeb (strict dedup & filtering)',
    baseTokens: 100,
    heuristicRetention: 0.52,
    qualityRetention: 0.68,
    dedupRetention: 0.55,
    piiRetention: 0.97,
  },
  c4: {
    label: 'C4 (heuristic-only pipeline)',
    baseTokens: 100,
    heuristicRetention: 0.61,
    qualityRetention: 0.9,
    dedupRetention: 0.85,
    piiRetention: 0.96,
  },
} as const

type ArchetypeKey = keyof typeof ARCHETYPES

const PROFILES: { value: ArchetypeKey; label: string }[] = [
  { value: 'fineweb', label: 'FineWeb (high-grade web filtering)' },
  { value: 'refinedweb', label: 'RefinedWeb (strict MinHash dedup)' },
  { value: 'c4', label: 'C4 (heuristic cleanup)' },
]

const STAGES = ['1. Raw Crawl', '2. Heuristics', '3. Quality Filter', '4. Deduplication', '5. PII Scrubbing']

export function CorpusFunnel() {
  const tk = useTokens()
  const { values, set } = useParams({ archetype: 'fineweb' as ArchetypeKey, qualityCutoff: 0.75, dedupStrictness: 0.6 })
  const { archetype, qualityCutoff, dedupStrictness } = values
  const config = ARCHETYPES[archetype]

  const stageData = useMemo(() => {
    const raw = config.baseTokens
    const afterHeuristics = raw * config.heuristicRetention
    const afterQuality = afterHeuristics * (config.qualityRetention * (qualityCutoff / 0.75))
    const afterDedup = afterQuality * (config.dedupRetention * (dedupStrictness / 0.6))
    const finalTokens = afterDedup * config.piiRetention

    const values = [raw, afterHeuristics, afterQuality, afterDedup, finalTokens]
    return {
      values,
      retentionRate: (finalTokens / raw) * 100,
      tokensDiscarded: raw - finalTokens,
    }
  }, [config, qualityCutoff, dedupStrictness])

  const build = useCallback(
    (fig: Figure) =>
      cartesian([bars(STAGES, [{ name: 'remaining tokens', values: stageData.values, colour: tk.tab0 }])], {
        figure: fig,
        title: 'remaining tokens at each pipeline stage',
        x: { label: 'pipeline stage' },
        y: { label: 'relative token volume (%)', limits: [0, 110] },
      }),
    [stageData, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Token attrition through the web corpus curation funnel"
      caption="Token volume attrition across five successive stages of web corpus construction, starting from raw web crawl dumps (100%). Heuristic cleaning strips boilerplate and navigation fragments. Perplexity and fastText quality filters discard machine-translated and low-quality text. MinHash and exact line deduplication eliminate widespread web repetition, followed by PII scrubbing. Adjust the quality and deduplication strictness sliders to see their compounding impact on yield."
      controls={
        <>
          <Select
            label="pipeline profile"
            value={archetype}
            options={PROFILES}
            onChange={(v) => set({ archetype: v })}
          />
          <NumberField
            label="quality filter pass rate"
            value={qualityCutoff}
            onChange={(v) => set({ qualityCutoff: v })}
            min={0.5}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="dedup retention rate"
            value={dedupStrictness}
            onChange={(v) => set({ dedupStrictness: v })}
            min={0.4}
            max={0.9}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'final retention', value: `${stageData.retentionRate.toFixed(1)}%` },
        { label: 'tokens discarded', value: `${stageData.tokensDiscarded.toFixed(1)}%` },
        { label: 'dominant reduction', value: 'heuristics & dedup' },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
