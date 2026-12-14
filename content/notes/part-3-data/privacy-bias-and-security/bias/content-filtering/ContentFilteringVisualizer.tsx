import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type FilteringStrategyOption = 'blocklist' | 'classifier' | 'contextual'

const FILTERING_STRATEGY_OPTIONS: { value: FilteringStrategyOption; label: string }[] = [
  { value: 'classifier', label: 'Toxicity Classifier (e.g. Perspective API threshold: Gehman et al. 2020)' },
  { value: 'blocklist', label: 'Static Keyword Blocklist (e.g. C4 "bad-words.py": Dodge et al. 2021)' },
  { value: 'contextual', label: 'Dialect-Aware Contextual Filter (Disambiguated reclamation)' },
]

export function ContentFilteringVisualizer() {
  const { values, set } = useParams({ filteringStrategy: 'classifier' as FilteringStrategyOption, threshold: 0.5 })

  const results = useMemo(() => {
    // Generate FPR curves for AAVE vs SAE across threshold tau in [0.1, 0.9]
    const tauGrid: number[] = []
    const aaveFprGrid: number[] = []
    const saeFprGrid: number[] = []

    for (let t = 0.1; t <= 0.9; t += 0.05) {
      tauGrid.push(t)
      let aFpr = 0
      let sFpr = 0

      if (values.filteringStrategy === 'blocklist') {
        // Static blocklist has fixed high error rates independent of threshold
        aFpr = 14.5
        sFpr = 2.1
      } else if (values.filteringStrategy === 'contextual') {
        // Contextual reduces dialect disparity gap
        aFpr = 18.0 * Math.exp(-3.2 * t) + 1.2
        sFpr = 8.0 * Math.exp(-3.5 * t) + 0.5
      } else {
        // Standard classifier exhibits strong false positive penalty on AAVE
        aFpr = 48.0 * Math.exp(-2.8 * t) + 3.0
        sFpr = 16.0 * Math.exp(-3.5 * t) + 0.8
      }

      aaveFprGrid.push(aFpr)
      saeFprGrid.push(sFpr)
    }

    const t = values.threshold
    let trueToxicRemoved = 0
    let currentAaveFpr = 0
    let currentSaeFpr = 0
    let lgbtqExclusionRate = 0

    if (values.filteringStrategy === 'blocklist') {
      trueToxicRemoved = 62.0
      currentAaveFpr = 14.5
      currentSaeFpr = 2.1
      lgbtqExclusionRate = 34.0 // High false positive on sex-ed and queer terms
    } else if (values.filteringStrategy === 'contextual') {
      trueToxicRemoved = Math.min(98, 100 * (1.0 - 0.45 * t))
      currentAaveFpr = 18.0 * Math.exp(-3.2 * t) + 1.2
      currentSaeFpr = 8.0 * Math.exp(-3.5 * t) + 0.5
      lgbtqExclusionRate = 4.2
    } else {
      trueToxicRemoved = Math.min(99, 105 * (1.0 - 0.55 * t))
      currentAaveFpr = 48.0 * Math.exp(-2.8 * t) + 3.0
      currentSaeFpr = 16.0 * Math.exp(-3.5 * t) + 0.8
      lgbtqExclusionRate = 18.5 * Math.exp(-1.8 * t)
    }

    const disparityRatio = currentAaveFpr / Math.max(0.1, currentSaeFpr)

    return {
      tauGrid,
      aaveFprGrid,
      saeFprGrid,
      currentTau: t,
      trueToxicRemoved,
      currentAaveFpr,
      currentSaeFpr,
      lgbtqExclusionRate,
      disparityRatio,
    }
  }, [values.filteringStrategy, values.threshold])

  const tk = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'African American Vernacular English (AAVE) false discard',
              x: results.tauGrid,
              y: results.aaveFprGrid,
              colour: tk.tab1,
              width: 2.5,
            },
          ]),
          lines([
            {
              name: 'Standard American English (SAE) false discard',
              x: results.tauGrid,
              y: results.saeFprGrid,
              colour: tk.tab0,
              width: 2,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'current AAVE operating point',
              x: [results.currentTau],
              y: [results.currentAaveFpr],
              colour: tk.tab1,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Benign false discard rate on AAVE vs standard English',
          x: { label: 'classifier toxicity threshold tau', limits: [0.1, 0.9] as [number, number] },
          y: { label: 'false positive discard rate on benign text (%)', limits: [0, 45] as [number, number] },
        },
      ),
    [results, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Toxicity filtering, dialect disparities, and collateral corpus erasure"
      caption="Evaluating collateral damage in pre-training data sanitization. Keyword blocklists (e.g. C4 bad-words list: Dodge et al. 2021) and automated toxicity classifiers (Gehman et al. 2020) disproportionately tag African American Vernacular English (AAVE) and LGBTQ+ health/identity documentation as toxic. While aggressive thresholds eliminate overt hate speech, they induce a 3-4x higher false positive rate on minority dialects, systematically erasing marginalized communities from language model pre-training corpora."
      controls={
        <>
          <Select
            label="filtering mechanism"
            value={values.filteringStrategy}
            options={FILTERING_STRATEGY_OPTIONS}
            onChange={(v) => set({ filteringStrategy: v })}
          />
          <NumberField
            label="classifier toxicity threshold ($\tau$)"
            value={values.threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.1}
            max={0.9}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'toxic text eliminated (recall)', value: `${results.trueToxicRemoved.toFixed(1)}%` },
        { label: 'AAVE false discard rate', value: `${results.currentAaveFpr.toFixed(1)}%` },
        { label: 'disparity ratio (AAVE / SAE)', value: `${results.disparityRatio.toFixed(1)}x higher penalty` },
        { label: 'LGBTQ+ resource exclusion', value: `${results.lgbtqExclusionRate.toFixed(1)}% purged` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
