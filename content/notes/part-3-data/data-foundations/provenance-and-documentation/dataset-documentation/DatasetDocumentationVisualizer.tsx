import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type DatasetMaturity = 'raw_scrape' | 'academic_dump' | 'enterprise_datasheet'

const DATASET_MATURITY_OPTIONS: { value: DatasetMaturity; label: string }[] = [
  { value: 'raw_scrape', label: 'Uncurated Web Scrape (Zero documentation, high liability)' },
  { value: 'academic_dump', label: 'Academic Benchmark (Paper published, ambiguous license)' },
  { value: 'enterprise_datasheet', label: 'Audited Enterprise Asset (Full Gebru et al. Datasheet)' },
]

export function DatasetDocumentationVisualizer() {
  const { values, set } = useParams({ datasetMaturity: 'academic_dump' as DatasetMaturity, complianceHurdle: 70 })

  const results = useMemo(() => {
    // 5 pillars of Gebru et al. 2021 Datasheet standard:
    // 1: Motivation & Intent, 2: Composition & Labels, 3: Collection & Consent, 4: Cleaning & Pipeline, 5: Licensing & Distribution
    const pillars = [1, 2, 3, 4, 5]

    let scores: number[] = []
    let license = ''
    let piiRisk = ''

    if (values.datasetMaturity === 'raw_scrape') {
      scores = [15, 20, 10, 25, 5]
      license = 'High Risk (Implied copyright / ToS breach)'
      piiRisk = 'Severe (Unchecked raw user telemetry)'
    } else if (values.datasetMaturity === 'academic_dump') {
      scores = [80, 65, 50, 60, 45]
      license = 'Ambiguous (CC-BY-NC / Non-commercial conflict)'
      piiRisk = 'Moderate (Anonymized without formal verification)'
    } else {
      scores = [98, 95, 92, 94, 96]
      license = 'Verified (Apache 2.0 / Commercial safe)'
      piiRisk = 'Low (Automated redaction + signed consent)'
    }

    const hurdle = values.complianceHurdle
    const hurdleLine = pillars.map(() => hurdle)

    const avgScore = scores.reduce((a, b) => a + b, 0) / scores.length
    const passesAudit = avgScore >= hurdle && scores.every((s) => s >= hurdle - 15)

    return {
      pillars,
      scores,
      hurdleLine,
      avgScore,
      passesAudit,
      license,
      piiRisk,
    }
  }, [values.complianceHurdle, values.datasetMaturity])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'Pillar Audit Score', x: results.pillars, y: results.scores, colour: t.tab0, size: 8 }]),
          lines([{ name: 'Pillar Trajectory', x: results.pillars, y: results.scores, colour: t.tab0, width: 2 }]),
          lines([
            {
              name: 'Enterprise Compliance Hurdle',
              x: results.pillars,
              y: results.hurdleLine,
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Datasheet Pillar Compliance vs Hurdle',
          x: {
            label: 'Datasheet Audit Pillar (1: Intent, 2: Composition, 3: Collection, 4: Cleaning, 5: Licensing)',
            limits: [0.8, 5.2],
          },
          y: { label: 'Governance Completeness Score (%)', limits: [0, 105] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dataset Provenance, Datasheet Completeness and Governance Auditing"
      caption="Audit scores of a dataset on five datasheet pillars, from intent and composition to collection, cleaning and licensing (blue), against the compliance threshold (green, dashed), from illustrative values for three levels of documentation: an uncurated web scrape, an academic benchmark and an audited enterprise dataset with a full datasheet (Gebru et al. 2021). A dataset passes when its mean score reaches the threshold and no pillar falls more than 15 points below it. At the defaults the academic benchmark scores 60% on average and is blocked by a threshold of 70%."
      controls={
        <>
          <Select
            label="documentation regime"
            value={values.datasetMaturity}
            options={DATASET_MATURITY_OPTIONS}
            onChange={(v) => set({ datasetMaturity: v })}
          />
          <NumberField
            label="production compliance threshold score (%)"
            value={values.complianceHurdle}
            onChange={(v) => set({ complianceHurdle: v })}
            min={40}
            max={90}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Overall Audit Score', value: `${results.avgScore.toFixed(0)}%` },
        {
          label: 'Compliance Decision',
          value: results.passesAudit ? 'Approved for Production' : 'Blocked by Governance',
        },
        { label: 'Licensing Risk', value: results.license },
        { label: 'Personal Data / PII Risk', value: results.piiRisk },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
