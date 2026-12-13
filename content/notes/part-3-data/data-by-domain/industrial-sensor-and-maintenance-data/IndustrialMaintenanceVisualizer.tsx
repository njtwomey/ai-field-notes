import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type AnalysisMode = 'run_to_failure' | 'sensor_drift'

const ANALYSIS_MODE_OPTIONS: { value: AnalysisMode; label: string }[] = [
  { value: 'run_to_failure', label: 'Run-to-Failure Degradation (NASA C-MAPSS benchmark: Saxena et al. 2008)' },
  { value: 'sensor_drift', label: 'Sensor Calibration Step Jump (Recalibration baseline shift vs mechanical wear)' },
]

export function IndustrialMaintenanceVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({ analysisMode: 'run_to_failure' as AnalysisMode, cycleCount: 160 })

  const results = useMemo(() => {
    // Failure threshold occurs at cycle 220
    const failureCycle = 220
    const inflectionCycle = 110

    const tGrid: number[] = []
    const sensorGrid: number[] = []

    for (let t = 10; t <= 250; t += 10) {
      tGrid.push(t)
      let sensorVal = 0

      if (values.analysisMode === 'run_to_failure') {
        // Flat baseline early, followed by exponential damage accumulation after inflection
        if (t <= inflectionCycle) {
          sensorVal = 642.0 + 0.5 * Math.sin(t / 5)
        } else {
          const dt = t - inflectionCycle
          sensorVal = 642.0 + 0.0022 * dt * dt
        }
      } else {
        // Sensor replacement / recalibration jump at cycle 100
        sensorVal = t < 100 ? 642.0 : 648.5
      }

      sensorGrid.push(sensorVal)
    }

    const t = values.cycleCount
    let currentSensor = 0
    let trueRul = 0
    let healthStatus = ''

    if (values.analysisMode === 'run_to_failure') {
      if (t <= inflectionCycle) {
        currentSensor = 642.0 + 0.5 * Math.sin(t / 5)
      } else {
        const dt = t - inflectionCycle
        currentSensor = 642.0 + 0.0022 * dt * dt
      }
      trueRul = Math.max(0, failureCycle - t)
      if (trueRul === 0) {
        healthStatus = 'Terminal Failure (Component seized / broken)'
      } else if (trueRul < 30) {
        healthStatus = 'Critical Imminent Failure (Immediate maintenance shutdown required)'
      } else if (trueRul < 110) {
        healthStatus = 'Active Degradation (Accelerating mechanical wear)'
      } else {
        healthStatus = 'Healthy Baseline (Zero observable wear signal)'
      }
    } else {
      currentSensor = t < 100 ? 642.0 : 648.5
      trueRul = Math.max(0, failureCycle - t)
      healthStatus =
        t >= 100 ? 'Sensor Baseline Shift (Transducer replaced & zero-point recalibrated)' : 'Pre-Replacement Baseline'
    }

    return {
      tGrid,
      sensorGrid,
      currentT: t,
      currentSensor,
      trueRul,
      healthStatus,
    }
  }, [values.analysisMode, values.cycleCount])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'sensor telemetry trajectory',
              x: results.tGrid,
              y: results.sensorGrid,
              colour: results.trueRul < 30 ? tokens.tab1 : tokens.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current operating inspection point',
              x: [results.currentT],
              y: [results.currentSensor],
              colour: results.trueRul < 30 ? tokens.tab1 : tokens.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Telemetry degradation trajectory vs operating cycles',
          x: {
            label: 'operating cycles / runtime hours',
            limits: [10, 250],
          },
          y: {
            label: 'sensor telemetry measurement (temperature T24 °R / vibration g)',
            limits: [638, 672],
          },
        },
      ),
    [results, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Industrial sensor and maintenance data: run-to-failure trajectories and sensor drift"
      caption="Evaluating prognostic health management (PHM) and Remaining Useful Life (RUL) estimation (Saxena et al. 2008, Jardine et al. 2006). In run-to-failure records (e.g. NASA C-MAPSS turbofans), machinery operates normally until an inflection threshold, after which wear accelerates exponentially. Training algorithms clip target RUL (piecewise linear target) during healthy operation. Sensor replacements introduce discrete step-function baseline jumps that must be differentiated from mechanical wear."
      controls={
        <>
          <Select
            width="fill"
            label="prognostic data regime"
            value={values.analysisMode}
            onChange={(v) => set({ analysisMode: v })}
            options={ANALYSIS_MODE_OPTIONS}
          />
          <NumberField
            label="operating lifetime cycles elapsed t"
            value={values.cycleCount}
            onChange={(v) => set({ cycleCount: v })}
            min={10}
            max={250}
            step={10}
          />
        </>
      }
      readouts={[
        { label: 'remaining useful life (RUL)', value: `${results.trueRul} cycles` },
        { label: 'telemetry measurement', value: `${results.currentSensor.toFixed(1)}` },
        { label: 'machinery health state', value: results.healthStatus },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
