import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type AnalysisType = 'bars' | 'survivorship'

const ANALYSIS_TYPE_OPTIONS: { value: AnalysisType; label: string }[] = [
  { value: 'bars', label: 'Sampling Bars: Time vs Dollar Bars (López de Prado 2018)' },
  { value: 'survivorship', label: 'Survivorship Bias in Backtests (Survivors-only vs Point-in-Time universe)' },
]

export function FinancialDataVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({ analysisType: 'bars' as AnalysisType, sliderParam: 5 })

  const results = useMemo(() => {
    // Generate trade-off curves across horizon or threshold t in [1, 10]
    const xGrid: number[] = []
    const yGrid: number[] = []

    for (let t = 1; t <= 10; t += 1) {
      xGrid.push(t)
      let val = 0
      if (values.analysisType === 'bars') {
        // Return kurtosis (excess kurtosis / fat tails) drops from 12.0 down toward ~3.2 under dollar bars
        val = 12.0 * Math.exp(-0.25 * t) + 3.1
      } else {
        // Compounded equity spread: Biased index out-performs true survivorship-free index by ~3.5% per year
        const annualSurvSpread = 1.035
        val = (Math.pow(annualSurvSpread, t) - 1.0) * 100.0
      }
      yGrid.push(val)
    }

    const currentT = values.sliderParam
    let readoutLabelA = ''
    let readoutValA = ''
    let readoutLabelB = ''
    let readoutValB = ''
    let statusText = ''

    if (values.analysisType === 'bars') {
      const kurtosis = 12.0 * Math.exp(-0.25 * currentT) + 3.1
      readoutLabelA = 'return distribution kurtosis'
      readoutValA = `${kurtosis.toFixed(2)} (Gaussian = 3.0)`
      readoutLabelB = 'sampling regime'
      readoutValB = 'Dollar Bars (Fixed transaction volume per bar)'
      statusText = 'Restores near-normal returns and variance stationarity (Cont 2001)'
    } else {
      const spread = (Math.pow(1.035, currentT) - 1.0) * 100.0
      readoutLabelA = 'cumulative return inflation'
      readoutValA = `+${spread.toFixed(1)}% artificial gain`
      readoutLabelB = 'annualized survivorship alpha'
      readoutValB = '~350 bps per year'
      statusText = 'Fatal flaw: Bankrupt and delisted firms silently dropped from historical universe'
    }

    return {
      xGrid,
      yGrid,
      currentX: currentT,
      currentY: yGrid[currentT - 1],
      readoutLabelA,
      readoutValA,
      readoutLabelB,
      readoutValB,
      statusText,
    }
  }, [values.analysisType, values.sliderParam])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'financial quantitative curve',
              x: results.xGrid,
              y: results.yGrid,
              colour: values.analysisType === 'survivorship' ? tokens.tab1 : tokens.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current quantitative configuration',
              x: [results.currentX],
              y: [results.currentY],
              colour: values.analysisType === 'survivorship' ? tokens.tab1 : tokens.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title:
            values.analysisType === 'bars'
              ? 'Return kurtosis vs information bar sampling threshold'
              : 'Cumulative return overstatement vs backtest horizon',
          x: {
            label:
              values.analysisType === 'bars' ? 'information sampling threshold scale' : 'backtest time horizon (years)',
            limits: [1, 10],
          },
          y: {
            label:
              values.analysisType === 'bars'
                ? 'empirical return distribution kurtosis'
                : 'cumulative backtest return overstatement (%)',
            limits: [0, values.analysisType === 'bars' ? 14 : 50],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Financial data: information-driven bars, return kurtosis, and survivorship bias"
      caption="Evaluating quantitative financial data engineering principles (López de Prado 2018, Cont 2001). Traditional fixed-time bars (e.g. 5-minute bars) oversample quiet market periods and undersample volatile market openings, causing severe excess kurtosis and heteroskedasticity. Dollar bars sample fixed increments of transacted market value, recovering near-Gaussian returns. In backtesting, filtering on modern index constituents without point-in-time delisting history creates survivorship bias, artificially inflating annualized returns by 300-400 basis points."
      controls={
        <>
          <Select
            width="fill"
            label="financial data regime"
            value={values.analysisType}
            onChange={(v) => set({ analysisType: v })}
            options={ANALYSIS_TYPE_OPTIONS}
          />
          <NumberField
            label="information threshold scale / historical backtest horizon (years)"
            value={values.sliderParam}
            onChange={(v) => set({ sliderParam: v })}
            min={1}
            max={10}
            step={1}
          />
        </>
      }
      readouts={[
        { label: results.readoutLabelA, value: results.readoutValA },
        { label: results.readoutLabelB, value: results.readoutValB },
        { label: 'quantitative audit status', value: results.statusText },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
