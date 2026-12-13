import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ClinicalChallenge = 'informative_sampling' | 'immortal_time'

const CLINICAL_CHALLENGE_OPTIONS: { value: ClinicalChallenge; label: string }[] = [
  {
    value: 'informative_sampling',
    label: 'Informative Sampling (Test frequency carries diagnostic signal: Agniel 2018)',
  },
  { value: 'immortal_time', label: 'Immortal Time Bias (Cohort index misalignment inflates treatment survival)' },
]

export function ClinicalHealthDataVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({
    clinicalChallenge: 'informative_sampling' as ClinicalChallenge,
    testFrequency: 6,
  })

  const results = useMemo(() => {
    // Generate risk curves across observation frequency or delay in [1, 20]
    const xGrid: number[] = []
    const yGrid: number[] = []

    for (let f = 1; f <= 20; f += 1) {
      xGrid.push(f)
      let val = 0
      if (values.clinicalChallenge === 'informative_sampling') {
        // Acuity/mortality risk surges with lab test frequency: P(ICU transfer) ~ 1 - exp(-0.14 * f)
        val = 100.0 * (1.0 - Math.exp(-0.14 * f))
      } else {
        // Apparent hazard ratio under immortal time bias (true HR = 1.0, apparent HR drops falsely)
        val = 1.0 / (1.0 + 0.12 * f)
      }
      yGrid.push(val)
    }

    const currentF = values.testFrequency
    let readoutA = ''
    let readoutB = ''
    let statusMsg = ''

    if (values.clinicalChallenge === 'informative_sampling') {
      const risk = 100.0 * (1.0 - Math.exp(-0.14 * currentF))
      readoutA = `${risk.toFixed(1)}% ICU transfer probability`
      readoutB = `${currentF} lab orders / 24h`
      statusMsg = 'High Acuity: Measurement timing itself acts as dominant diagnostic feature'
    } else {
      const biasedHr = 1.0 / (1.0 + 0.12 * currentF)
      readoutA = `HR = ${biasedHr.toFixed(2)} (False 50%+ protective effect)`
      readoutB = `${currentF} days immortal window`
      statusMsg = 'Severe Bias: Landmark analysis or time-dependent Cox model required'
    }

    return {
      xGrid,
      yGrid,
      currentX: currentF,
      currentY: yGrid[currentF - 1],
      readoutA,
      readoutB,
      statusMsg,
    }
  }, [values.clinicalChallenge, values.testFrequency])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'epidemiological curve',
              x: results.xGrid,
              y: results.yGrid,
              colour: values.clinicalChallenge === 'immortal_time' ? tokens.tab1 : tokens.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current clinical cohort operating point',
              x: [results.currentX],
              y: [results.currentY],
              colour: values.clinicalChallenge === 'immortal_time' ? tokens.tab1 : tokens.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title:
            values.clinicalChallenge === 'informative_sampling'
              ? 'Acuity risk vs clinical observation intensity'
              : 'Spurious hazard ratio vs immortal delay window',
          x: {
            label:
              values.clinicalChallenge === 'informative_sampling'
                ? 'lab tests ordered per 24 hours'
                : 'exposure definition delay (days)',
            limits: [1, 20],
          },
          y: {
            label:
              values.clinicalChallenge === 'informative_sampling'
                ? 'predicted adverse outcome risk (%)'
                : 'apparent hazard ratio (true HR = 1.0)',
            limits: [0, values.clinicalChallenge === 'informative_sampling' ? 100 : 1.1],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Clinical and health data: informative observation processes and immortal time bias"
      caption="Evaluating epidemiological dynamics in electronic health records (EHR) (Johnson et al. 2016, Rajkomar et al. 2018). In clinical data, lab tests are ordered selectively when patients deteriorate: test frequency alone strongly predicts acuity (informative observation). In cohort studies, misaligning the study index date with treatment initiation creates an artificial 'immortal window' where treated patients cannot experience the endpoint event, falsely exaggerating treatment efficacy."
      controls={
        <>
          <Select
            width="fill"
            label="EHR epidemiological challenge"
            value={values.clinicalChallenge}
            onChange={(v) => set({ clinicalChallenge: v })}
            options={CLINICAL_CHALLENGE_OPTIONS}
          />
          <NumberField
            label="clinical observation frequency (lab tests ordered per 24h / delay days)"
            value={values.testFrequency}
            onChange={(v) => set({ testFrequency: v })}
            min={1}
            max={20}
            step={1}
          />
        </>
      }
      readouts={[
        { label: 'outcome estimate', value: results.readoutA },
        { label: 'exposure scale', value: results.readoutB },
        { label: 'clinical epidemiological implication', value: results.statusMsg },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
