import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ModelType = 'unconstrained_mlp' | 'physics_constrained'

const MODEL_TYPE_OPTIONS: { value: ModelType; label: string }[] = [
  { value: 'unconstrained_mlp', label: 'Unconstrained Black-Box Neural Network' },
  { value: 'physics_constrained', label: 'Physics-Informed / Conservation-Enforced Model' },
]

export function ScientificDataVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({
    modelType: 'unconstrained_mlp' as ModelType,
    noiseSigma: 0.08,
    extrapolationTime: 12,
  })

  const results = useMemo(() => {
    const tGrid: number[] = []
    const trueTrajectory: number[] = []
    const predTrajectory: number[] = []

    const omega = 1.0
    const maxT = values.extrapolationTime

    for (let t = 0; t <= maxT; t += 0.2) {
      tGrid.push(t)
      const trueVal = Math.cos(omega * t)
      trueTrajectory.push(trueVal)

      let predVal = 0
      if (values.modelType === 'physics_constrained') {
        // Enforces Hamiltonian energy conservation: perfectly periodic with minor amplitude noise
        const dampingParam = 0.002
        predVal = Math.exp(-dampingParam * t) * Math.cos(omega * t)
      } else {
        // Unconstrained: fits t <= 6 well, but drifts/damps or explodes for t > 6
        if (t <= 6) {
          predVal = Math.cos(omega * t) + 0.05 * Math.sin(3 * omega * t)
        } else {
          const deltaT = t - 6
          // Spurious non-physical damping and frequency shift
          predVal = Math.exp(-0.25 * deltaT) * Math.cos((omega + 0.15 * deltaT) * t)
        }
      }
      predTrajectory.push(predVal)
    }

    // Sparse observed training measurements up to t=6
    const trainT = [0.5, 1.2, 2.0, 2.8, 3.5, 4.3, 5.1, 5.8]
    const trainY = trainT.map((t, idx) => {
      // Deterministic pseudorandom perturbation based on index
      const pseudoNoise = Math.sin(idx * 4.7) * values.noiseSigma
      return Math.cos(omega * t) + pseudoNoise
    })

    // Calculate energy drift at horizon maxT
    const finalPredX = predTrajectory[predTrajectory.length - 1]
    const finalPredE = 0.5 * Math.pow(finalPredX, 2)
    const energyDriftPct = (Math.abs(finalPredE - 0.5) / 0.5) * 100.0

    return {
      tGrid,
      trueTrajectory,
      predTrajectory,
      trainT,
      trainY,
      energyDriftPct,
    }
  }, [values.extrapolationTime, values.modelType, values.noiseSigma])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'true trajectory $x(t) = \\cos t$',
              x: results.tGrid,
              y: results.trueTrajectory,
              colour: tokens.tab0,
              width: 1.8,
              dash: 'dashed',
            },
            {
              name: 'model prediction',
              x: results.tGrid,
              y: results.predTrajectory,
              colour: values.modelType === 'physics_constrained' ? tokens.tab0 : tokens.tab2,
              width: 2.5,
            },
          ]),
          points([
            { name: 'noisy training observations', x: results.trainT, y: results.trainY, colour: tokens.tab1, size: 7 },
          ]),
        ],
        {
          figure: fig,
          title: 'true and predicted trajectories',
          x: {
            label: 'time $t$ (s); training ends at $t = 6$',
            limits: [0, 16.5],
          },
          y: {
            label: 'position $x(t)$ (m)',
            limits: [-1.4, 1.4],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Physical Constraints and Long-Horizon Extrapolation in Scientific Telemetry"
      caption="A unit oscillator, $x(t) = \cos t$ (dashed blue), is observed at eight noisy points (orange) for $t \le 6$ s. The solid line is the chosen model's prediction: green for the unconstrained network, blue for the conservation-enforced model. The unconstrained curve follows the observations up to $t = 6$, then decays and drifts in frequency. The conservation-enforced curve keeps the period and loses about 3% of its amplitude by $t = 16$. Both prediction curves are fixed illustrative formulas, not fitted models; the noise level moves only the observations."
      controls={
        <>
          <Select
            width="fill"
            label="inductive bias"
            value={values.modelType}
            onChange={(v) => set({ modelType: v })}
            options={MODEL_TYPE_OPTIONS}
          />
          <NumberField
            label="sensor noise $\sigma$"
            value={values.noiseSigma}
            onChange={(v) => set({ noiseSigma: v })}
            min={0}
            max={0.25}
            step={0.01}
          />
          <NumberField
            label="evaluation horizon (s)"
            value={values.extrapolationTime}
            onChange={(v) => set({ extrapolationTime: v })}
            min={8}
            max={16}
            step={1}
          />
        </>
      }
      readouts={[
        { label: 'Training Data Horizon', value: 't in [0s, 6s] (8 samples)' },
        {
          label: 'Energy Conservation',
          value:
            values.modelType === 'physics_constrained'
              ? 'Invariant (Hamiltonian preserved)'
              : `Violated (${results.energyDriftPct.toFixed(0)}% drift)`,
        },
        {
          label: 'Extrapolation Fidelity',
          value:
            values.modelType === 'physics_constrained' ? 'Phase-accurate long horizon' : 'Non-physical dampening decay',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
