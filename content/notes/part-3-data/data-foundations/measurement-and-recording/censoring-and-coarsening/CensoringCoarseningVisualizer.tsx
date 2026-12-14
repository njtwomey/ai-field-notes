import { useCallback, useMemo } from 'react'
import { kaplanMeier } from 'omai-engine/survival'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ViewMode = 'survival_km' | 'scatter_censoring'

const VIEW_MODE_OPTIONS: { value: ViewMode; label: string }[] = [
  { value: 'survival_km', label: 'Kaplan-Meier Survival Probability S(t) vs Naive Empirical CDF' },
  { value: 'scatter_censoring', label: 'Censored Observations & Tobit Threshold Boundary' },
]

export function CensoringCoarseningVisualizer() {
  const { values, set } = useParams({ censoringThreshold: 30, viewMode: 'survival_km' as ViewMode })

  const results = useMemo(() => {
    // 30 deterministic survival durations (days)
    const trueTimes = [
      8, 11, 14, 16, 19, 21, 23, 25, 27, 28, 31, 33, 35, 36, 38, 40, 42, 44, 46, 48, 50, 52, 55, 58, 60, 63, 66, 70, 75,
      80,
    ]
    const C = values.censoringThreshold

    let numCensored = 0
    const observedTimes: number[] = []
    const eventFlags: number[] = [] // 1 = observed event, 0 = censored at C

    trueTimes.forEach((t) => {
      if (t <= C) {
        observedTimes.push(t)
        eventFlags.push(1)
      } else {
        observedTimes.push(C)
        eventFlags.push(0)
        numCensored += 1
      }
    })

    const censoringPct = (numCensored / trueTimes.length) * 100.0
    const trueMean = trueTimes.reduce((a, b) => a + b, 0) / trueTimes.length
    const naiveMean = observedTimes.reduce((a, b) => a + b, 0) / observedTimes.length

    // Kaplan-Meier curve calculation across grid t in [0..60]
    const tGrid: number[] = []
    const kmCurve: number[] = []
    const naiveCurve: number[] = []

    const km = kaplanMeier(observedTimes, eventFlags)
    // The product-limit step function at t: the survival after the last event time at or before t
    const survivalAt = (t: number): number => {
      let s = 1
      km.time.forEach((tk, k) => {
        if (tk <= t) s = km.survival[k] ?? s
      })
      return s
    }

    for (let curT = 0; curT <= 60; curT += 2) {
      tGrid.push(curT)

      // Naive survival: fraction of all 30 points that have observed time > curT
      const naiveSurv = observedTimes.filter((o) => o > curT).length / observedTimes.length
      naiveCurve.push(naiveSurv)

      kmCurve.push(curT <= C ? survivalAt(curT) : (kmCurve[kmCurve.length - 1] ?? survivalAt(curT)))
    }

    // For scatter plot: x = index 1..30, y = observedTime
    const xIndices = trueTimes.map((_, idx) => idx + 1)
    const cutoffLine = xIndices.map(() => C)

    return {
      tGrid,
      kmCurve,
      naiveCurve,
      xIndices,
      observedTimes,
      cutoffLine,
      trueMean,
      naiveMean,
      censoringPct,
      numCensored,
    }
  }, [values.censoringThreshold])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.viewMode === 'survival_km'
            ? [
                lines([
                  {
                    name: 'Kaplan-Meier $S(t)$ (Unbiased Censored Product)',
                    x: results.tGrid,
                    y: results.kmCurve,
                    colour: t.tab0,
                    width: 2.5,
                  },
                ]),
                lines([
                  {
                    name: 'Naive Empirical Retention',
                    x: results.tGrid,
                    y: results.naiveCurve,
                    colour: t.tab2,
                    width: 2,
                    dash: 'dashed',
                  },
                ]),
              ]
            : [
                points([
                  {
                    name: 'Observed Recorded Durations',
                    x: results.xIndices,
                    y: results.observedTimes,
                    colour: t.tab0,
                    size: 7,
                  },
                ]),
                lines([
                  {
                    name: 'Observation Window Cutoff $C$',
                    x: results.xIndices,
                    y: results.cutoffLine,
                    colour: t.tab2,
                    width: 2,
                    dash: 'dashed',
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          title: 'Censored Survival Profile vs Naive Complete-Case Distortion',
          x: {
            label: values.viewMode === 'survival_km' ? 'Duration / Timeline $t$ (Days)' : 'Entity Observation Index',
            limits: values.viewMode === 'survival_km' ? [0, 62] : [0.5, 30.5],
          },
          y: {
            label: values.viewMode === 'survival_km' ? 'Survival Probability $S(t)$' : 'Recorded Duration (Days)',
            limits: values.viewMode === 'survival_km' ? [0, 1.05] : [0, 60],
          },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Right-Censoring and Information Loss in Duration Telemetry"
      caption="Thirty entities with event times from 8 to 80 days are observed up to a cutoff $C$; an entity still without an event at $C$ is right-censored and recorded at $C$. The Kaplan-Meier view compares the product-limit survival curve $S(t)$ (blue), which counts a censored entity as at risk until $C$, with the naive share of recorded durations above $t$ (green, dashed), which drops to zero at $C$ because it treats every censored entity as an event there. The durations view shows each entity's recorded duration (blue) against the cutoff (green, dashed). The readouts compare the true mean duration with the mean of the recorded durations, which censoring biases downwards."
      controls={
        <>
          <NumberField
            label="study observation window cutoff $C$ (days)"
            value={values.censoringThreshold}
            onChange={(v) => set({ censoringThreshold: v })}
            min={15}
            max={50}
            step={1}
            integer
          />
          <Select
            label="censoring analysis"
            value={values.viewMode}
            options={VIEW_MODE_OPTIONS}
            onChange={(v) => set({ viewMode: v })}
          />
        </>
      }
      readouts={[
        { label: 'True Population Mean', value: `${results.trueMean.toFixed(1)} days` },
        {
          label: 'Naive Sample Mean',
          value: `${results.naiveMean.toFixed(1)} days (-${(results.trueMean - results.naiveMean).toFixed(1)}d downward bias)`,
        },
        {
          label: 'Right-Censored Volume',
          value: `${results.numCensored} of 30 units (${results.censoringPct.toFixed(0)}%)`,
        },
        {
          label: 'Estimator Recommendation',
          value: results.censoringPct > 20 ? 'Mandatory Tobit / Kaplan-Meier' : 'Standard OLS plausible',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
