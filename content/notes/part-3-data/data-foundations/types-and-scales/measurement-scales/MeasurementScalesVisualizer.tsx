import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ScaleMode = 'ordinal_monotonic' | 'circular_periodic'

const SCALE_MODE_OPTIONS: { value: ScaleMode; label: string }[] = [
  {
    value: 'ordinal_monotonic',
    label: 'Ordinal Invariance (Monotonic Transform preserves Ranks, distorts Mean)',
  },
  {
    value: 'circular_periodic',
    label: 'Circular Scale (Hour of Day: Linear Discontinuity vs Cyclical Embedding)',
  },
]

export function MeasurementScalesVisualizer() {
  const { values, set } = useParams({ scaleMode: 'ordinal_monotonic' as ScaleMode, parameter: 1.0 })

  const results = useMemo(() => {
    if (values.scaleMode === 'ordinal_monotonic') {
      // 5 ordered ranks [1, 2, 3, 4, 5]
      const ranks = [1, 2, 3, 4, 5]
      const k = values.parameter
      const transformed = ranks.map((r) => Math.pow(r, k))

      // Median rank is always rank 3 (value = 3^k)
      // Arithmetic mean varies dramatically
      const sumTrans = transformed.reduce((a, b) => a + b, 0)
      const meanVal = sumTrans / transformed.length
      const medianVal = transformed[2]

      // Rank order correlation (Spearman) is identically 1.0
      // Linear correlation is < 1.0 when k != 1

      return {
        xValues: ranks,
        yValues: transformed,
        meanVal,
        medianVal,
        kVal: k,
        statusText: `Ranks strictly preserved; arithmetic mean shifted to ${meanVal.toFixed(2)}`,
      }
    } else {
      // Hours of day 0..23
      const hours: number[] = []
      const linearDist: number[] = []
      const circularDist: number[] = []
      const refHour = Math.min(23, Math.round(values.parameter * 5.75)) // scale slider to 0..23

      for (let h = 0; h < 24; h += 1) {
        hours.push(h)
        // Linear distance: |h - refHour|
        linearDist.push(Math.abs(h - refHour))
        // Circular distance on 24h dial: min(|h - refHour|, 24 - |h - refHour|)
        const rawDiff = Math.abs(h - refHour)
        circularDist.push(Math.min(rawDiff, 24 - rawDiff))
      }

      const diffAtMidnight = Math.abs(23 - 0) // linear = 23, circular = 1

      return {
        xValues: hours,
        yValues: values.parameter > 2 ? circularDist : linearDist,
        hours,
        linearDist,
        circularDist,
        refHour,
        diffAtMidnight,
        meanVal: 0,
        medianVal: 0,
        statusText: `Reference hour: ${refHour}:00. Midnight boundary step: linear = 23h, circular = 1h`,
      }
    }
  }, [values.parameter, values.scaleMode])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.scaleMode === 'ordinal_monotonic'
            ? [
                lines([
                  {
                    name: 'Transformed Values $f(x)$',
                    x: results.xValues,
                    y: results.yValues,
                    colour: t.tab0,
                    width: 2.5,
                  },
                ]),
                points([{ name: 'Discrete Ranks', x: results.xValues, y: results.yValues, colour: t.tab1, size: 8 }]),
              ]
            : [
                lines([
                  {
                    name: 'Linear Naive Distance',
                    x: results.hours!,
                    y: results.linearDist!,
                    colour: t.tab2,
                    width: 2,
                    dash: 'dashed',
                  },
                ]),
                lines([
                  {
                    name: 'True Cyclical Distance',
                    x: results.hours!,
                    y: results.circularDist!,
                    colour: t.tab0,
                    width: 2.5,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          title: 'Relational Structure vs Numerical Artifacts',
          x: {
            label: values.scaleMode === 'ordinal_monotonic' ? 'Ordinal Rank Index (1 to 5)' : 'Hour of Day (0 to 23)',
            limits: values.scaleMode === 'ordinal_monotonic' ? [0.8, 5.2] : [0, 23.5],
          },
          y: {
            label:
              values.scaleMode === 'ordinal_monotonic'
                ? 'Transformed Score $f(x) = x^k$'
                : 'Distance to Reference Hour (hours)',
            limits: values.scaleMode === 'ordinal_monotonic' ? [0, 100] : [0, 24],
          },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Stevens' Measurement Scales and Admissible Mathematical Operations"
      caption="Two demonstrations, chosen with the selector, that share one field. Ordinal: five ranks transformed by $f(x) = x^k$ (blue line, orange markers); any $k > 0$ keeps the order of the ranks, so the median stays the middle rank, but the mean of the transformed values changes with $k$. Circular: the distance of each hour of the day from a reference hour, 5.75 times the field's value rounded to a whole hour, measured along a line (green, dashed) and around the clock (blue); along the line 23:00 and 00:00 are 23 hours apart, around the clock 1 hour. Encoding the hour $h$ as $(\sin(2\pi h / 24), \cos(2\pi h / 24))$ keeps such neighbouring hours close."
      controls={
        <>
          <Select
            label="measurement scale demonstration"
            value={values.scaleMode}
            options={SCALE_MODE_OPTIONS}
            onChange={(v) => set({ scaleMode: v })}
          />
          <NumberField
            label="distortion exponent ($k$ in $x^k$) / target hour of day ($h$)"
            value={values.parameter}
            onChange={(v) => set({ parameter: v })}
            min={0.2}
            max={4.0}
            step={0.1}
          />
        </>
      }
      readouts={
        values.scaleMode === 'ordinal_monotonic'
          ? [
              { label: 'Rank Order', value: 'Perfect Invariance (Spearman rho = 1.0)' },
              { label: 'Median Transformed', value: `${results.medianVal.toFixed(2)}` },
              { label: 'Mean Transformed', value: `${results.meanVal.toFixed(2)}` },
              { label: 'Admissible Operation', value: 'Median / Quantiles (Mean is undefined)' },
            ]
          : [
              { label: 'Reference Hour', value: `${results.refHour}:00` },
              { label: '23:00 to 00:00 Linear Delta', value: '23 hours (Discontinuous!)' },
              { label: '23:00 to 00:00 Cyclical Delta', value: '1 hour (Geodesic continuous)' },
              { label: 'Recommended Encoding', value: '[sin(2*pi*h/24), cos(2*pi*h/24)]' },
            ]
      }
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
