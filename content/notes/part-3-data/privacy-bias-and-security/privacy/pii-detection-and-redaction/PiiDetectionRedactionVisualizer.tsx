import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type DetectorType = 'regex_rules' | 'ner_model' | 'hybrid_ensemble'

const DETECTOR_TYPE_OPTIONS: { value: DetectorType; label: string }[] = [
  { value: 'hybrid_ensemble', label: 'Hybrid Ensemble (Regex + NER + Context Verifier)' },
  { value: 'ner_model', label: 'Neural NER Token Classifier (RoBERTa / Presidio)' },
  { value: 'regex_rules', label: 'Regex Patterns & Checksums (Strict syntactic rules)' },
]

type SanitizationAction = 'surrogate' | 'hard_mask'

const SANITIZATION_ACTION_OPTIONS: { value: SanitizationAction; label: string }[] = [
  { value: 'surrogate', label: 'Surrogate replacement (Synthetic entities: preserves LM perplexity)' },
  { value: 'hard_mask', label: 'Hard token masking ([REDACTED]: degrades language syntax)' },
]

export function PiiDetectionRedactionVisualizer() {
  const { values, set } = useParams({
    detectorType: 'hybrid_ensemble' as DetectorType,
    sanitizationAction: 'surrogate' as SanitizationAction,
    corpusVolumeThousand: 100,
  })

  const results = useMemo(() => {
    // Total PII entities assumes ~0.5 PII entities per document
    const totalPii = values.corpusVolumeThousand * 500

    let precision = 0.98
    let recall = 0.65

    if (values.detectorType === 'regex_rules') {
      precision = 0.99
      recall = 0.62 // Misses unstructured names, clinic names, unusual address formats
    } else if (values.detectorType === 'ner_model') {
      precision = 0.93
      recall = 0.89 // Catches names, but misses rare spellings and edge phone numbers
    } else {
      precision = 0.96
      recall = 0.975 // State-of-the-art hybrid ensemble
    }

    const detectedPii = Math.round(totalPii * recall)
    const falseNegatives = totalPii - detectedPii // Leaked PII!
    const falsePositives = Math.round((detectedPii * (1 - precision)) / precision)

    // Language modeling perplexity degradation
    // Hard masking creates unnatural syntax breaks; surrogate replacement maintains smooth grammar
    const perplexityPenalty =
      values.sanitizationAction === 'hard_mask'
        ? 4.2 + (detectedPii / 100000) * 1.5
        : 0.3 + (detectedPii / 100000) * 0.1

    // Curve data: Recall vs Residual Leaks as volume scales from 10k to 500k
    const volGrid: number[] = []
    const leaksGrid: number[] = []
    for (let v = 10; v <= 500; v += 20) {
      volGrid.push(v)
      const leaks = Math.round(v * 500 * (1 - recall))
      leaksGrid.push(leaks)
    }

    return {
      totalPii,
      detectedPii,
      falseNegatives,
      falsePositives,
      precision,
      recall,
      perplexityPenalty,
      volGrid,
      leaksGrid,
      currentLeaks: falseNegatives,
    }
  }, [values.detectorType, values.sanitizationAction, values.corpusVolumeThousand])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'unredacted PII leakage trajectory (false negatives)',
              x: results.volGrid,
              y: results.leaksGrid,
              colour: t.tab1,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current operating scale leakage',
              x: [values.corpusVolumeThousand],
              y: [results.currentLeaks],
              colour: t.tab1,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Unsanitized PII entity leakage as a function of corpus scale',
          x: { label: 'corpus document volume (thousands of records)', limits: [0, 500] },
          y: {
            label: 'residual exposed PII entities (false negatives)',
            limits: [0, Math.max(1000, results.leaksGrid[results.leaksGrid.length - 1] * 1.1)],
          },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Automated PII detection and redaction: recall limits, residual leakage, and syntax preservation"
      caption="Evaluating PII detection pipelines on pretraining text corpora. Because detection recall is never 100%, scaling corpus volume linearly multiplies the absolute number of leaked PII records: even an ensemble achieving 97.5% recall leaves over 1,250 real personal identities exposed per 100,000 documents. Furthermore, surrogate replacement preserves natural language perplexity, whereas hard masking ([REDACTED]) degrades syntactic dependencies."
      controls={
        <>
          <Select
            label="detection strategy"
            value={values.detectorType}
            options={DETECTOR_TYPE_OPTIONS}
            onChange={(v) => set({ detectorType: v })}
          />
          <Select
            label="sanitization mechanism"
            value={values.sanitizationAction}
            options={SANITIZATION_ACTION_OPTIONS}
            onChange={(v) => set({ sanitizationAction: v })}
          />
          <NumberField
            label="corpus volume (thousands of documents)"
            value={values.corpusVolumeThousand}
            onChange={(v) => set({ corpusVolumeThousand: v })}
            min={10}
            max={500}
            step={10}
            integer
          />
        </>
      }
      readouts={[
        { label: 'detector recall', value: `${(results.recall * 100).toFixed(1)}%` },
        { label: 'detector precision', value: `${(results.precision * 100).toFixed(1)}%` },
        { label: 'unredacted PII leakage', value: `${results.falseNegatives.toLocaleString()} exposed entities` },
        {
          label: 'LM perplexity impact',
          value:
            values.sanitizationAction === 'surrogate'
              ? `Minimal (+${results.perplexityPenalty.toFixed(2)} PPL)`
              : `Degraded (+${results.perplexityPenalty.toFixed(2)} PPL)`,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
