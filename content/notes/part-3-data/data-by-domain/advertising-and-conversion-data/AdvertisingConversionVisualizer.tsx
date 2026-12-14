import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ModelingFocus = 'delayed_feedback' | 'negative_downsampling'

const MODELING_FOCUS_OPTIONS: { value: ModelingFocus; label: string }[] = [
  { value: 'delayed_feedback', label: 'Delayed Feedback Window (Attribution truncation: Chapelle 2014)' },
  { value: 'negative_downsampling', label: 'Negative Downsampling Calibration (He et al. 2014, McMahan et al. 2013)' },
]

export function AdvertisingConversionVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({ modelingFocus: 'delayed_feedback' as ModelingFocus, parameter: 7 })

  const results = useMemo(() => {
    // Generate trade-off curves across day horizon d in [1, 30]
    const xGrid: number[] = []
    const yGrid: number[] = []

    for (let d = 1; d <= 30; d += 1) {
      xGrid.push(d)
      let val = 0
      if (values.modelingFocus === 'delayed_feedback') {
        // Cumulative conversion percentage 1 - exp(-0.18 * d)
        val = 100.0 * (1.0 - Math.exp(-0.18 * d))
      } else {
        // Uncalibrated p' for a true conversion rate p = 0.01 with sampling rate w = 1 / d
        const pTrue = 0.01
        const w = 1.0 / d
        const pBiased = (pTrue * w) / (pTrue * w + (1.0 - pTrue) * w * w)
        val = pBiased * 100.0
      }
      yGrid.push(val)
    }

    const currentParam = values.parameter
    let capturedConversionPct = 0
    let falseNegativeRate = 0
    let calibratedStatus = ''

    if (values.modelingFocus === 'delayed_feedback') {
      capturedConversionPct = 100.0 * (1.0 - Math.exp(-0.18 * currentParam))
      falseNegativeRate = 100.0 - capturedConversionPct
      calibratedStatus = `Window captures ${capturedConversionPct.toFixed(1)}% of all delayed conversions`
    } else {
      const pTrue = 0.01
      const w = 1.0 / currentParam
      capturedConversionPct = (1.0 - w) * 100.0 // Negative data reduction percentage
      falseNegativeRate = (pTrue / (pTrue + (1.0 - pTrue) / w)) * 100.0
      calibratedStatus = `Calibration correction: p = p' / (p' + (1 - p') / ${w.toFixed(2)})`
    }

    return {
      xGrid,
      yGrid,
      currentX: currentParam,
      currentY: yGrid[currentParam - 1],
      capturedConversionPct,
      falseNegativeRate,
      calibratedStatus,
    }
  }, [values.modelingFocus, values.parameter])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'response curve', x: results.xGrid, y: results.yGrid, colour: tokens.tab0, width: 2.5 }]),
          points([
            {
              name: 'current operating point',
              x: [results.currentX],
              y: [results.currentY],
              colour: tokens.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title:
            values.modelingFocus === 'delayed_feedback'
              ? 'Conversion capture rate vs attribution window'
              : 'Probability distortion vs downsampling rate',
          x: {
            label:
              values.modelingFocus === 'delayed_feedback'
                ? 'attribution window duration (days)'
                : 'downsampling factor ($1 / w$)',
            limits: [1, 30],
          },
          y: {
            label:
              values.modelingFocus === 'delayed_feedback'
                ? 'cumulative conversions captured (%)'
                : 'calibrated probability distortion (%)',
            limits: [0, 105],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Advertising and conversion data: delayed feedback horizons and negative downsampling"
      caption="Evaluating conversion dynamics in ad ranking pipelines. Conversions arrive with substantial delays (hours to weeks) after ad impressions. Truncating the attribution window to 7 days captures about 72% of true conversions, introducing false negative bias on recent clicks (Chapelle 2014). For massive negative impression logs, downsampling negatives by rate $w$ accelerates training by 10-30x, requiring exact calibration correction $p = p' / (p' + (1 - p')/w)$ to restore unbiased probabilities (He et al. 2014, McMahan et al. 2013)."
      controls={
        <>
          <Select
            width="fill"
            label="ad data challenge"
            value={values.modelingFocus}
            onChange={(v) => set({ modelingFocus: v })}
            options={MODELING_FOCUS_OPTIONS}
          />
          <NumberField
            label="attribution window length (days) / downsample rate divisor"
            value={values.parameter}
            onChange={(v) => set({ parameter: v })}
            min={1}
            max={30}
            step={1}
          />
        </>
      }
      readouts={[
        { label: 'conversion capture rate', value: `${results.capturedConversionPct.toFixed(1)}%` },
        { label: 'censored false negative bias', value: `${results.falseNegativeRate.toFixed(1)}% uncaptured` },
        { label: 'calibration contract', value: results.calibratedStatus },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
