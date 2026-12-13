import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type Mode = 'wer_sensitivity' | 'numeral_rules' | 'disfluency_impact'

const MODES: { value: Mode; label: string }[] = [
  {
    value: 'wer_sensitivity',
    label: 'Evaluation Sensitivity: Normalization Pipeline vs Measured WER (Radford 2023)',
  },
  {
    value: 'numeral_rules',
    label: 'Non-Standard Words: Digit Formats vs Verbalized Spoken Length (Sproat 2001)',
  },
  { value: 'disfluency_impact', label: 'Disfluency Mismatch: False Deletions vs Ground Truth Retention' },
]

export function TranscriptNormalisationVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'wer_sensitivity' as Mode,
    acousticErrorBase: 8,
    nswDensity: 8,
  })

  const { visualizerMode, acousticErrorBase, nswDensity } = values

  const results = useMemo(() => {
    if (visualizerMode === 'wer_sensitivity') {
      // 5 progressive normalization stages:
      // 1: Raw verbatim (punctuated, capitalized, digits)
      // 2: Lowercase only
      // 3: Punctuation stripped
      // 4: Number verbalization ($5 -> five dollars)
      // 5: Full Whisper normalizer (spelling harmonization + contraction expansion)
      const stages = [1, 2, 3, 4, 5]
      // Penalty added by formatting mismatches depends on nswDensity
      const formatPenalty = nswDensity * 0.9
      const werScores = [
        acousticErrorBase + formatPenalty * 2.2,
        acousticErrorBase + formatPenalty * 1.6,
        acousticErrorBase + formatPenalty * 1.0,
        acousticErrorBase + formatPenalty * 0.35,
        acousticErrorBase, // True underlying acoustic WER
      ]
      const cleanAcousticBaseline = stages.map(() => acousticErrorBase)

      const rawWER = werScores[0]
      const fullyNormalizedWER = werScores[4]
      const phantomGap = rawWER - fullyNormalizedWER

      return {
        x: stages,
        y: werScores,
        baseline: cleanAcousticBaseline,
        stat1: `Acoustic base WER: ${acousticErrorBase}%`,
        stat2: `Raw unnormalized WER: ${rawWER.toFixed(1)}%`,
        stat3: `Phantom WER gap: +${phantomGap.toFixed(1)}%`,
        warning:
          phantomGap >= 8
            ? 'Severe evaluation distortion: Over 50% of reported word errors stem from formatting discrepancies, not acoustic mistakes'
            : 'Standardized normalization isolates genuine acoustic speech recognition performance',
        axisXLabel: 'Normalization Stage (1=Raw, 3=No Punct, 4=Numbers, 5=Whisper Norm)',
        axisYLabel: 'Measured Word Error Rate WER (%)',
        xRange: [0.8, 5.2] as [number, number],
        yRange: [0, Math.max(...werScores) * 1.15] as [number, number],
      }
    } else if (visualizerMode === 'numeral_rules') {
      // Numeric formats: 1: Cardinal (42), 2: Ordinal (1st), 3: Currency ($100), 4: Year (1998), 5: Decimals (3.14), 6: Time (8:45)
      const formats = [1, 2, 3, 4, 5, 6]
      const writtenTokenCount = [1, 1, 1, 1, 1, 1]
      // Verbalized spoken word counts:
      // "forty two" (2), "first" (1), "one hundred dollars" (3), "nineteen ninety eight" (3), "three point one four" (4), "eight forty five" (3)
      const spokenWordCounts = [2, 1, 3, 3, 4, 3]

      return {
        x: formats,
        y: spokenWordCounts,
        baseline: writtenTokenCount,
        stat1: 'Non-Standard Words (NSWs)',
        stat2: 'Mean word expansion: 2.7x',
        stat3: 'Verbalization Active',
        warning:
          'A single written digit token ($100) expands into multiple spoken words; evaluating without expansion creates false substitution errors',
        axisXLabel: 'Numeric Format Category (1=Card, 2=Ord, 3=$, 4=Year, 5=Dec, 6=Time)',
        axisYLabel: 'Equivalent Spoken Word Count',
        xRange: [0.5, 6.5] as [number, number],
        yRange: [0, 5.5] as [number, number],
      }
    } else {
      // Disfluency density per 100 words (0 to 12 filled pauses: um, uh, repetitions)
      const disfluencyCounts = [1, 2, 4, 6, 8, 10, 12]
      // If reference includes disfluencies but ASR omits them: Deletion error rate increases linearly
      const deletionErrorRate = disfluencyCounts.map((d) => (d / (100 + d)) * 100)
      const zeroDisfluencyBaseline = disfluencyCounts.map(() => 0)

      const currDelError = (nswDensity / (100 + nswDensity)) * 100

      return {
        x: disfluencyCounts,
        y: deletionErrorRate,
        baseline: zeroDisfluencyBaseline,
        stat1: `Disfluency rate: ${nswDensity} per 100 words`,
        stat2: `Induced deletion error: ${currDelError.toFixed(1)}%`,
        stat3: 'Disfluency Mismatch',
        warning:
          'If human reference transcripts retain "um" and "uh" but the ASR model suppresses them, deletion error increases directly',
        axisXLabel: 'Spoken Disfluencies per 100 Words (um, uh, repeats)',
        axisYLabel: 'Artificial Deletion Error Rate (%)',
        xRange: [0.5, 12.5] as [number, number],
        yRange: [0, 15] as [number, number],
      }
    }
  }, [visualizerMode, acousticErrorBase, nswDensity])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'wer_sensitivity'
                  ? 'True Acoustic Error Floor (Fully Normalized)'
                  : visualizerMode === 'numeral_rules'
                    ? 'Raw Written Representation (1 Token)'
                    : 'Zero Deletion Benchmark',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
            {
              name:
                visualizerMode === 'wer_sensitivity'
                  ? 'Measured Word Error Rate (WER)'
                  : visualizerMode === 'numeral_rules'
                    ? 'Expanded Spoken Word Count'
                    : 'False Deletion Error Rate (%)',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Evaluation Stages', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Transcript Normalization Profile',
          x: { label: results.axisXLabel, limits: results.xRange },
          y: { label: results.axisYLabel, limits: results.yRange },
        },
      ),
    [results, visualizerMode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Transcript Normalisation: Normalization Pipelines, Numeral Verbalization, and WER Sensitivity"
      caption="The impact of text normalization on ASR benchmarks: The dramatic swing in measured Word Error Rate across preprocessing stages, numeric verbalization expansion, and disfluency deletion penalties."
      controls={
        <>
          <Select
            width="fill"
            label="normalization perspective"
            value={visualizerMode}
            options={MODES}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="underlying acoustic WER (%)"
            value={acousticErrorBase}
            onChange={(v) => set({ acousticErrorBase: v })}
            min={4}
            max={20}
            step={1}
            integer
          />
          <NumberField
            label="non-standard words / numbers per 100 words"
            value={nswDensity}
            onChange={(v) => set({ nswDensity: v })}
            min={2}
            max={16}
            step={2}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Benchmark Setup', value: results.stat1 },
        { label: 'Observed Metric', value: results.stat2 },
        {
          label: (
            <>
              <span
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{ background: visualizerMode === 'wer_sensitivity' ? t.tab7 : t.tab0 }}
              />
              {visualizerMode === 'wer_sensitivity'
                ? 'Phantom WER'
                : visualizerMode === 'numeral_rules'
                  ? 'Expansion Status'
                  : 'Deletion Penalty'}
            </>
          ),
          value: results.stat3,
        },
        {
          label: (
            <>
              <span aria-hidden className="mr-1.5 inline-block size-2 rounded-full" style={{ background: t.tab3 }} />
              Evaluation Rule
            </>
          ),
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
