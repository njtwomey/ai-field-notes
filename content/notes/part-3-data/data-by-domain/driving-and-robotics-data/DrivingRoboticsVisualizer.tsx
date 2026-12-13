import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type OperationalChallenge = 'calibration' | 'rare_scenarios'

const OPERATIONAL_CHALLENGE_OPTIONS: { value: OperationalChallenge; label: string }[] = [
  { value: 'calibration', label: 'Extrinsic Sensor Calibration (LiDAR-Camera spatial alignment: Caesar et al. 2020)' },
  {
    value: 'rare_scenarios',
    label: 'Long-Tail Critical Scenarios (Waymo Open Dataset active mining: Sun et al. 2020)',
  },
]

export function DrivingRoboticsVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({ operationalChallenge: 'calibration' as OperationalChallenge, parameter: 0.8 })

  const results = useMemo(() => {
    // Generate projection error or long-tail coverage curve across parameter in [0.0, 3.0]
    const xGrid: number[] = []
    const yGrid: number[] = []

    for (let x = 0.0; x <= 3.0; x += 0.1) {
      xGrid.push(x)
      let val = 0
      if (values.operationalChallenge === 'calibration') {
        // Pixel displacement at 50m distance: Delta pixels = f * tan(theta)
        // With focal length ~1200 px, 1 deg ≈ 21 pixels
        val = 1200.0 * Math.tan((x * Math.PI) / 180.0)
      } else {
        // Model failure rate on rare scenarios drops as mining threshold increases
        val = 45.0 * Math.exp(-1.1 * x) + 2.0
      }
      yGrid.push(val)
    }

    const currentX = values.parameter
    let metricReadout = ''
    let impactStatus = ''
    let technicalRemedy = ''

    if (values.operationalChallenge === 'calibration') {
      const pxOffset = 1200.0 * Math.tan((currentX * Math.PI) / 180.0)
      metricReadout = `${pxOffset.toFixed(1)} pixels at 50m`
      impactStatus =
        pxOffset > 25.0 ? 'Severe Cross-Modal Misalignment (Sensor Fusion Failure)' : 'Acceptable Projection'
      technicalRemedy = 'Online self-calibration & targetless target re-alignment'
    } else {
      const failureRate = 45.0 * Math.exp(-1.1 * currentX) + 2.0
      metricReadout = `${failureRate.toFixed(1)}% corner-case error rate`
      impactStatus = failureRate < 10.0 ? 'Robust Generalization Across Long-Tail Scenarios' : 'High Collision Risk'
      technicalRemedy = 'Closed-loop simulation generation & hard-negative fleet mining'
    }

    return {
      xGrid,
      yGrid,
      currentX,
      currentY:
        values.operationalChallenge === 'calibration'
          ? 1200.0 * Math.tan((currentX * Math.PI) / 180.0)
          : 45.0 * Math.exp(-1.1 * currentX) + 2.0,
      metricReadout,
      impactStatus,
      technicalRemedy,
    }
  }, [values.operationalChallenge, values.parameter])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'system response curve',
              x: results.xGrid,
              y: results.yGrid,
              colour: values.operationalChallenge === 'calibration' ? tokens.tab1 : tokens.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current operating point',
              x: [results.currentX],
              y: [results.currentY],
              colour: values.operationalChallenge === 'calibration' ? tokens.tab1 : tokens.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title:
            values.operationalChallenge === 'calibration'
              ? 'Projection offset vs calibration angular drift'
              : 'Failure rate vs corner-case mining intensity',
          x: {
            label:
              values.operationalChallenge === 'calibration'
                ? 'extrinsic angular rotation error (degrees)'
                : 'active corner-case mining intensity',
            limits: [0, 3],
          },
          y: {
            label:
              values.operationalChallenge === 'calibration'
                ? '2D-3D projection displacement (pixels)'
                : 'critical scenario failure rate (%)',
            limits: [0, values.operationalChallenge === 'calibration' ? 70 : 50],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Driving and robotics data: sensor calibration drift and long-tail safety scenarios"
      caption="Evaluating multimodal sensor dynamics in autonomous driving and robotics (Caesar et al. 2020 nuScenes, Sun et al. 2020 Waymo). Sub-degree extrinsic calibration drift between LiDAR and RGB camera sensors produces substantial 2D-3D bounding box projection displacements at 50m distance, degrading sensor fusion. Real-world robotics safety is dominated by the long-tail of rare corner cases (e.g. erratic obstacles, dusk glares), requiring active fleet-mining and closed-loop synthetic generation."
      controls={
        <>
          <Select
            width="fill"
            label="robotics data challenge"
            value={values.operationalChallenge}
            onChange={(v) => set({ operationalChallenge: v })}
            options={OPERATIONAL_CHALLENGE_OPTIONS}
          />
          <NumberField
            label="extrinsic rotation error (degrees) / corner-case mining threshold"
            value={values.parameter}
            onChange={(v) => set({ parameter: v })}
            min={0}
            max={3}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'performance metric', value: results.metricReadout },
        { label: 'system safety posture', value: results.impactStatus },
        { label: 'data engineering remedy', value: results.technicalRemedy },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
