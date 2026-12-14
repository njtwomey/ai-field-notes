import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type CurveView = 'learning_curves' | 'test_uncertainty'

const CURVE_VIEW_OPTIONS: { value: CurveView; label: string }[] = [
  {
    value: 'learning_curves',
    label: 'Empirical Learning Curves (Train Error vs Validation Error vs Bayes Floor)',
  },
  { value: 'test_uncertainty', label: 'Test Set Sizing & 95% Binomial Margin of Error' },
]

export function LearningCurvesVisualizer() {
  const { values, set } = useParams({ curveView: 'learning_curves' as CurveView, sampleSizeN: 3000, testSetSize: 1000 })

  const results = useMemo(() => {
    const bayesFloor = 4.0 // 4% irreducible Bayes error

    // Generate learning curves across sample sizes [200 .. 20000]
    const nGrid: number[] = []
    const trainCurve: number[] = []
    const valCurve: number[] = []
    const bayesCurve: number[] = []

    for (let n = 200; n <= 20000; n += 400) {
      nGrid.push(n / 1000.0) // k samples
      // Validation error decays: E_val = Bayes + 45.0 * N^(-0.42)
      const eVal = bayesFloor + 45.0 * Math.pow(n / 200.0, -0.42)
      // Training error approaches from below: E_train = Bayes - 3.5 * N^(-0.25)
      const eTrain = Math.max(0.2, bayesFloor - 3.8 * Math.pow(n / 200.0, -0.3))

      valCurve.push(eVal)
      trainCurve.push(eTrain)
      bayesCurve.push(bayesFloor)
    }

    const curN = values.sampleSizeN
    const curValError = bayesFloor + 45.0 * Math.pow(curN / 200.0, -0.42)
    const curTrainError = Math.max(0.2, bayesFloor - 3.8 * Math.pow(curN / 200.0, -0.3))
    const genGap = curValError - curTrainError

    // Test set binomial margin: 1.96 * sqrt(p * (1-p) / N_test)
    const pErr = curValError / 100.0
    const se = Math.sqrt((pErr * (1.0 - pErr)) / values.testSetSize)
    const marginPct = 1.96 * se * 100.0

    // Marginal gain from doubling data: 2 * N
    const nextValError = bayesFloor + 45.0 * Math.pow((2 * curN) / 200.0, -0.42)
    const marginalReduction = curValError - nextValError

    // CI upper/lower bounds
    const valUpper = valCurve.map((v) => v + marginPct)
    const valLower = valCurve.map((v) => Math.max(bayesFloor, v - marginPct))

    return {
      nGrid,
      trainCurve,
      valCurve,
      bayesCurve,
      valUpper,
      valLower,
      curN: curN / 1000.0,
      curValError,
      curTrainError,
      genGap,
      marginPct,
      marginalReduction,
    }
  }, [values.sampleSizeN, values.testSetSize])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Validation Error $E_{\\mathrm{val}}(N)$',
              x: results.nGrid,
              y: results.valCurve,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          lines([
            {
              name: 'Training Error $E_{\\mathrm{train}}(N)$',
              x: results.nGrid,
              y: results.trainCurve,
              colour: t.tab1,
              width: 2,
            },
          ]),
          lines([
            {
              name: 'Irreducible Bayes Error Floor',
              x: results.nGrid,
              y: results.bayesCurve,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          ...(values.curveView === 'test_uncertainty'
            ? [
                lines([
                  {
                    name: '95% CI Upper Bound',
                    x: results.nGrid,
                    y: results.valUpper,
                    colour: t.tab0,
                    width: 1.2,
                    dash: 'dashed',
                  },
                ]),
                lines([
                  {
                    name: '95% CI Lower Bound',
                    x: results.nGrid,
                    y: results.valLower,
                    colour: t.tab0,
                    width: 1.2,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
          points([
            { name: 'Operating Sample Size', x: [results.curN], y: [results.curValError], colour: t.tab0, size: 8 },
          ]),
        ],
        {
          figure: fig,
          title: 'Empirical Error Trajectory vs Bayes Error Limit',
          x: { label: 'Training Sample Size $N$ (Thousands of Examples)', limits: [0.2, 20.2] },
          y: { label: 'Error Rate (%)', limits: [0, 42] },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning Curves, Power-Law Scaling and Test Set Uncertainty Bounds"
      caption="Error against the training set size $N$ (in thousands), from illustrative power-law curves. Validation error (blue) falls towards the Bayes floor of 4% (green, dashed) as a power of $N$ with exponent $-0.42$; training error (orange) rises towards the same floor, so the gap between them shrinks with more data. The blue marker shows the chosen $N$. The test-set view adds the 95% margin of error of a validation error measured on $N_{\mathrm{test}}$ test rows (blue, dashed); an improvement smaller than that margin cannot be told apart from noise."
      controls={
        <>
          <Select
            label="sample size perspective"
            value={values.curveView}
            options={CURVE_VIEW_OPTIONS}
            onChange={(v) => set({ curveView: v })}
          />
          <NumberField
            label="training sample size $N$"
            value={values.sampleSizeN}
            onChange={(v) => set({ sampleSizeN: v })}
            min={200}
            max={20000}
            step={200}
            integer
          />
          <NumberField
            label="evaluation test set size $N_{\mathrm{test}}$ (confidence interval width)"
            value={values.testSetSize}
            onChange={(v) => set({ testSetSize: v })}
            min={100}
            max={5000}
            step={100}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Validation Error', value: `${results.curValError.toFixed(1)}%` },
        { label: 'Training Error', value: `${results.curTrainError.toFixed(1)}%` },
        { label: 'Generalization Gap', value: `${results.genGap.toFixed(1)}%` },
        {
          label: 'Test Set 95% Confidence',
          value: `+/- ${results.marginPct.toFixed(2)}% (N_test = ${values.testSetSize})`,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
