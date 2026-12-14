import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type GeneralisationLevel = 'raw' | 'moderate' | 'broad' | 'high_dim_collapse'

const GENERALISATION_LEVEL_OPTIONS: { value: GeneralisationLevel; label: string }[] = [
  { value: 'moderate', label: 'Moderate Generalisation (Age [10y bins], ZIP 3-digit: k=4)' },
  { value: 'broad', label: 'Broad Generalisation (Age [30y bins], ZIP state: k=10)' },
  { value: 'high_dim_collapse', label: 'High-Dimension Collapse (Curse of dimensionality: Aggarwal 2005)' },
  { value: 'raw', label: 'Raw Unprotected Records (Exact age, 5-digit ZIP: k=1)' },
]

type EnforceLdiversity = 'no' | 'yes'

const ENFORCE_LDIVERSITY_OPTIONS: { value: EnforceLdiversity; label: string }[] = [
  { value: 'yes', label: 'Enforce l-diversity (l >= 2 sensitive values per group)' },
  { value: 'no', label: 'No l-diversity (vulnerable to homogeneity attacks)' },
]

export function KAnonymityVisualizer() {
  const { values, set } = useParams({
    generalisationLevel: 'moderate' as GeneralisationLevel,
    enforceLdiversity: 'yes' as EnforceLdiversity,
    targetK: 4,
  })

  const results = useMemo(() => {
    // Pareto curve of Privacy k vs Retained Machine Learning Utility (%)
    const kGrid: number[] = []
    const utilityCurve: number[] = []

    for (let k = 1; k <= 15; k++) {
      kGrid.push(k)
      // Exponential loss of utility as k increases (Aggarwal 2005)
      const u = Math.max(5, 100 * Math.exp(-0.22 * (k - 1)))
      utilityCurve.push(u)
    }

    let achievedK = 1
    let diversityL = 1
    let utilityPct = 100
    let homogeneityRisk = 'Critical (100% Certainty)'

    if (values.generalisationLevel === 'raw') {
      achievedK = 1
      diversityL = 1
      utilityPct = 99.0
      homogeneityRisk = 'Critical (Unique Records)'
    } else if (values.generalisationLevel === 'moderate') {
      achievedK = Math.max(values.targetK, 4)
      diversityL = values.enforceLdiversity === 'yes' ? 3 : 1
      utilityPct = values.enforceLdiversity === 'yes' ? 68.0 : 78.5
      homogeneityRisk = values.enforceLdiversity === 'yes' ? 'Safe (l >= 3)' : 'Homogeneity Attack (l = 1)'
    } else if (values.generalisationLevel === 'broad') {
      achievedK = Math.max(values.targetK, 10)
      diversityL = 4
      utilityPct = 38.0
      homogeneityRisk = 'Safe (High Entropy)'
    } else {
      // Aggarwal high-dimensional collapse
      achievedK = 25
      diversityL = 6
      utilityPct = 8.5 // Most cells suppressed to global root
      homogeneityRisk = 'Safe but Zero Analytical Utility'
    }

    // Points representing equivalence classes (Group size on Y, Group index on X)
    const groupX: number[] = []
    const groupSizes: number[] = []
    const N_GROUPS = 8

    for (let g = 0; g < N_GROUPS; g++) {
      groupX.push(g)
      let sz = achievedK
      if (values.generalisationLevel === 'moderate') {
        sz = achievedK + (g % 3)
      } else if (values.generalisationLevel === 'broad') {
        sz = achievedK + (g % 5) * 2
      } else if (values.generalisationLevel === 'raw') {
        sz = 1
      } else {
        sz = 30 + g * 4
      }
      groupSizes.push(sz)
    }

    return {
      kGrid,
      utilityCurve,
      achievedK,
      diversityL,
      utilityPct,
      homogeneityRisk,
      groupX,
      groupSizes,
    }
  }, [values.generalisationLevel, values.enforceLdiversity, values.targetK])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'utility decay curve as k increases',
              x: results.kGrid,
              y: results.utilityCurve,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current operating anonymity and utility',
              x: [Math.min(15, results.achievedK)],
              y: [results.utilityPct],
              colour: t.tab1,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'The fundamental Pareto frontier: Privacy k vs Analytical Utility',
          x: { label: 'anonymity threshold k (equivalence group minimum cardinality)', limits: [1, 15] },
          y: { label: 'retained dataset utility for downstream ML (%)', limits: [0, 105] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="k-anonymity, l-diversity, and the curse of dimensionality in disclosure control"
      caption="Evaluating k-anonymity and l-diversity in tabular disclosure control. While k-anonymity groups records into clusters of at least $k$ records via attribute generalization and suppression, identical sensitive values within a cluster remain vulnerable to homogeneity attacks. Enforcing l-diversity resolves homogeneity, but as attribute dimensionality increases, Aggarwal's curse of dimensionality forces generalization hierarchies to collapse, destroying downstream machine learning utility."
      controls={
        <>
          <Select
            label="anonymisation transformation"
            value={values.generalisationLevel}
            options={GENERALISATION_LEVEL_OPTIONS}
            onChange={(v) => set({ generalisationLevel: v })}
          />
          <Select
            label="l-diversity constraint"
            value={values.enforceLdiversity}
            options={ENFORCE_LDIVERSITY_OPTIONS}
            onChange={(v) => set({ enforceLdiversity: v })}
          />
          <NumberField
            label="minimum k threshold"
            value={values.targetK}
            onChange={(v) => set({ targetK: v })}
            min={2}
            max={12}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'achieved k-anonymity', value: `k = ${results.achievedK} records` },
        { label: 'sensitive diversity l', value: `l = ${results.diversityL} distinct values` },
        { label: 'retained ML utility', value: `${results.utilityPct.toFixed(1)}%` },
        { label: 'disclosure risk', value: results.homogeneityRisk },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
