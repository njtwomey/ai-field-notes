import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type Mode = 'hmm_map_matching' | 'douglas_peucker' | 'stay_point_detection'

const MODES: { value: Mode; label: string }[] = [
  {
    value: 'hmm_map_matching',
    label: 'HMM Map Matching: Emission Noise vs Network Route Transition (Newson 2009)',
  },
  {
    value: 'douglas_peucker',
    label: 'Trajectory Simplification: Douglas-Peucker $\\varepsilon$ vs Point Retention (Zheng 2015)',
  },
  {
    value: 'stay_point_detection',
    label: 'Stay-Point Discovery: Spatial Radius $D_{\\max}$ vs Dwell Time $T_{\\min}$',
  },
]

export function TrajectoryDataVisualizer() {
  const { values, set } = useParams({
    mode: 'hmm_map_matching' as Mode,
    param1: 20,
    param2: 40,
  })

  const { mode, param1, param2 } = values

  const results = useMemo(() => {
    if (mode === 'hmm_map_matching') {
      const sigmaZ = param1 // 5 to 50 m
      const beta = param2 // 10 to 100 m

      // Plot distance from road candidate (0 to 100 m) vs emission probability
      const dists = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
      const emissionProbs: number[] = []
      const transitionProbs: number[] = []

      for (const d of dists) {
        // Gaussian emission: exp(-d^2 / (2 * sigmaZ^2))
        const pEmit = Math.exp(-Math.pow(d, 2) / (2 * Math.pow(sigmaZ, 2)))
        // Exponential transition: exp(-d / beta)
        const pTrans = Math.exp(-d / beta)

        emissionProbs.push(pEmit * 100)
        transitionProbs.push(pTrans * 100)
      }

      const activeEmit = Math.exp(-Math.pow(25, 2) / (2 * Math.pow(sigmaZ, 2))) * 100
      const activeTrans = Math.exp(-25 / beta) * 100

      return {
        x: dists,
        y1: emissionProbs,
        y2: transitionProbs,
        stat1: `GPS σ_z = ${sigmaZ} m, Route β = ${beta} m`,
        stat2: `Emission P(25m) = ${activeEmit.toFixed(1)}%`,
        stat3: `Transition P(25m) = ${activeTrans.toFixed(1)}%`,
        insight: 'HMM balances GPS sensor distance against topological street network connectivity',
        axisXLabel: 'Perpendicular Distance / Route Discrepancy (m)',
        axisYLabel: 'HMM Probability Density (% of peak)',
        xRange: [-2, 105] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    } else if (mode === 'douglas_peucker') {
      const epsilon = param1 // 5 to 50 m tolerance
      const epsilons = [1, 2, 5, 10, 15, 20, 25, 30, 40, 50]
      const retainedPct: number[] = []
      const maxErrors: number[] = []

      for (const eps of epsilons) {
        // As tolerance grows, retained vertices drop exponentially
        const retain = Math.max(4, 100 * Math.exp(-0.06 * eps))
        retainedPct.push(retain)
        maxErrors.push(eps)
      }

      const activeRetain = Math.max(4, 100 * Math.exp(-0.06 * epsilon))

      return {
        x: epsilons,
        y1: retainedPct,
        y2: maxErrors,
        stat1: `Tolerance ε = ${epsilon} m`,
        stat2: `Points retained: ${activeRetain.toFixed(1)}%`,
        stat3: `Compression ratio: ${(100 / activeRetain).toFixed(1)}x`,
        insight: 'Douglas-Peucker compresses linear vertices while guaranteeing max perpendicular deviation ≤ ε',
        axisXLabel: 'Simplification Tolerance $\\varepsilon$ (m)',
        axisYLabel: 'Points Retained (%) & Deviation Bound (m)',
        xRange: [0, 55] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    } else {
      // Stay point detection across duration (1 to 60 min)
      const durations = [2, 5, 10, 15, 20, 25, 30, 40, 50, 60]
      const dwellProb: number[] = []
      const jitterRadius: number[] = []

      const dMax = param1 * 1.5 // 7.5 to 75 m
      const tMin = param2 * 0.5 // 5 to 50 min

      for (const t of durations) {
        // Probability of meeting stay-point condition: sigmoid around tMin
        const pStay = 100 / (1 + Math.exp(-0.2 * (t - tMin)))
        dwellProb.push(pStay)
        jitterRadius.push(Math.min(dMax, 12 + 0.6 * t))
      }

      return {
        x: durations,
        y1: dwellProb,
        y2: jitterRadius,
        stat1: `D_max = ${dMax.toFixed(0)} m, T_min = ${tMin.toFixed(0)} min`,
        stat2: 'Stay points compress dwelling episodes',
        stat3: 'Filters GPS urban multipath jitter',
        insight: 'Discovers semantic places of interest (work, home, stops) from raw kinematic streams',
        axisXLabel: 'Episode Dwell Time (minutes)',
        axisYLabel: 'Stay Point Confidence (%) & Spatial Radius (m)',
        xRange: [0, 65] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    }
  }, [mode, param1, param2])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                mode === 'hmm_map_matching'
                  ? 'HMM Emission Probability $p(z \\mid r)$ (%)'
                  : mode === 'douglas_peucker'
                    ? 'Retained Trajectory Points (%)'
                    : 'Stay-Point Discovery Confidence (%)',
              x: results.x,
              y: results.y1,
              colour: t.tab0,
              width: 2.5,
            },
            {
              name:
                mode === 'hmm_map_matching'
                  ? 'HMM Route Transition Probability $p(r_k \\mid r_j)$ (%)'
                  : mode === 'douglas_peucker'
                    ? 'Maximum Perpendicular Distance Error Bound (m)'
                    : 'Observed Spatial Wandering Envelope (m)',
              x: results.x,
              y: results.y2,
              colour: t.tab1,
              width: 2.0,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'Evaluated Regimes', x: results.x, y: results.y1, colour: t.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Trajectory Transformation Dynamics and Algorithmic Responses',
          x: { label: results.axisXLabel, limits: results.xRange },
          y: { label: results.axisYLabel, limits: results.yRange },
        },
      ),
    [results, mode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Trajectory Data: HMM Map Matching, Douglas-Peucker Simplification, and Stay-Point Discovery"
      controls={
        <>
          <Select
            width="fill"
            label="trajectory processing analysis"
            value={mode}
            options={MODES}
            onChange={(v) => set({ mode: v })}
          />
          <NumberField
            label="GPS measurement noise $\sigma_z$ (m) / tolerance $\varepsilon$ (m) / radius $D_{\max}$ (m)"
            value={param1}
            onChange={(v) => set({ param1: v })}
            min={5}
            max={50}
            step={5}
            integer
          />
          <NumberField
            label="network discrepancy scale $\beta$ (m) / path length / min duration $T_{\min}$ (min)"
            value={param2}
            onChange={(v) => set({ param2: v })}
            min={10}
            max={100}
            step={10}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Pipeline Setting', value: results.stat1 },
        { label: 'Primary Metric', value: results.stat2 },
        { label: 'Performance / Scale', value: results.stat3 },
        { label: 'Kinematic Insight', value: results.insight },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
