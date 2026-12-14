import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'

export function DataMonitoringAlertVisualizer() {
  const { values, set } = useParams({ thresholdZ: 3.0 })
  const { thresholdZ } = values

  const results = useMemo(() => {
    // Generate trade-off curves across threshold Z in [1.5, 4.5]
    const zGrid: number[] = []
    const falseAlarmGrid: number[] = []
    const detectionDelayGrid: number[] = []

    for (let z = 1.5; z <= 4.5; z += 0.1) {
      zGrid.push(z)

      // False alarms per month follow gaussian tail ~ exp(-z^2 / 2)
      const fa = Math.max(0.1, 120.0 * Math.exp(-0.4 * z * z))
      falseAlarmGrid.push(fa)

      // Time to detect real corruption (hours): higher threshold requires more persistent evidence
      const delay = 0.5 + 2.2 * Math.pow(z, 1.8)
      detectionDelayGrid.push(delay)
    }

    const currentZ = thresholdZ
    const currentFa = Math.max(0.1, 120.0 * Math.exp(-0.4 * currentZ * currentZ))
    const currentDelay = 0.5 + 2.2 * Math.pow(currentZ, 1.8)

    let operationalHealth = ''
    if (currentFa > 15.0) {
      operationalHealth = 'High Alert Fatigue (On-call engineers will ignore pages)'
    } else if (currentFa < 1.0) {
      operationalHealth = 'Conservative (Low noise, but delayed incident detection)'
    } else {
      operationalHealth = 'Optimal Calibration (Balanced signal-to-noise ratio)'
    }

    return {
      zGrid,
      falseAlarmGrid,
      detectionDelayGrid,
      currentZ,
      currentFa,
      currentDelay,
      operationalHealth,
    }
  }, [thresholdZ])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'false alarm frequency (alerts / month)',
              x: results.zGrid,
              y: results.falseAlarmGrid,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current alert operating point',
              x: [results.currentZ],
              y: [results.currentFa],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'False alarm rate vs alert threshold sensitivity',
          x: { label: 'alert threshold sensitivity (Z-score standard deviations)', limits: [1.5, 4.5] },
          y: {
            label: 'false alarms per month (alert fatigue)',
            limits: [0, 1.08 * Math.max(...results.falseAlarmGrid)],
          },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Production data monitoring: alert thresholds, false alarm fatigue, and detection latency"
      caption="False alarms per month against the alert threshold $Z$, in standard deviations (blue), from an illustrative curve; the ink diamond shows the chosen threshold, and the orange line can be dragged to change it. A threshold of $Z = 2$ raises about 24 false alarms a month, enough to make on-call engineers ignore pages; $Z = 3$ raises about 3. The readouts add the mean time to detect a real incident, which grows with $Z$: about 16 hours at $Z = 3$."
      controls={
        <>
          <NumberField
            label="alert threshold sensitivity $Z$ (standard deviations)"
            value={thresholdZ}
            onChange={(v) => set({ thresholdZ: v })}
            min={1.5}
            max={4.5}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'false alarm rate', value: `${results.currentFa.toFixed(1)} alerts / month` },
        { label: 'mean time to detect (MTTD)', value: `${results.currentDelay.toFixed(1)} hours` },
        { label: 'monitoring posture', value: results.operationalHealth },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={thresholdZ}
            onChange={(v) => set({ thresholdZ: Math.round(v * 10) / 10 })}
            min={1.5}
            max={4.5}
            step={0.1}
            label="alert threshold Z"
          />
        }
      />
    </FigureFrame>
  )
}
