import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { lstsq } from 'omai-engine/numerics/linalg'
import { polyfit } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const Y_LIMIT = 1.4

type ModelType = 'unconstrained_mlp' | 'physics_constrained'

const MODEL_TYPE_OPTIONS: { value: ModelType; label: string }[] = [
  { value: 'unconstrained_mlp', label: 'unconstrained polynomial' },
  { value: 'physics_constrained', label: 'conservation-enforced oscillator' },
]

export function ScientificDataVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({
    modelType: 'unconstrained_mlp' as ModelType,
    noiseSigma: 0.08,
    extrapolationTime: 12,
  })

  const results = useMemo(() => {
    const maxT = values.extrapolationTime
    // Eight noisy observations of x(t) = cos t on the training window t <= 6.
    const trainT = [0.5, 1.2, 2.0, 2.8, 3.5, 4.3, 5.1, 5.8]
    const eps = Array.from(toFlat(new Generator(keyFromPath(0, 1)).normal([trainT.length])))
    const trainY = trainT.map((t, i) => Math.cos(t) + values.noiseSigma * eps[i])

    // Unconstrained: a degree-5 polynomial in t, fitted by least squares; it knows nothing of the dynamics.
    const poly = Array.from(toFlat(polyfit(trainT, trainY, 5)))
    const polyX = (t: number) => poly.reduce((s, c, k) => s + c * t ** k, 0)
    const polyV = (t: number) => poly.reduce((s, c, k) => (k === 0 ? s : s + k * c * t ** (k - 1)), 0)
    // Conservation-enforced: x = a cos t + b sin t, the solution family of x'' = -x, fitted by least squares.
    const [a, b] = Array.from(
      toFlat(
        lstsq(
          trainT.map((t) => [Math.cos(t), Math.sin(t)]),
          trainY,
        ),
      ),
    )
    const oscX = (t: number) => a * Math.cos(t) + b * Math.sin(t)
    const oscV = (t: number) => -a * Math.sin(t) + b * Math.cos(t)
    const physics = values.modelType === 'physics_constrained'
    const predX = physics ? oscX : polyX
    const predV = physics ? oscV : polyV

    const tGrid: number[] = []
    const trueTrajectory: number[] = []
    const predT: number[] = []
    const predTrajectory: number[] = []
    let exitT: number | null = null
    for (let i = 0; i * 0.05 <= maxT + 1e-9; i++) {
      const t = i * 0.05
      tGrid.push(t)
      trueTrajectory.push(Math.cos(t))
      const x = predX(t)
      if (exitT === null && Math.abs(x) > Y_LIMIT) exitT = t
      if (exitT === null) {
        predT.push(t)
        predTrajectory.push(x)
      }
    }

    // Energy E = (x^2 + v^2) / 2 of the predicted state, at the horizon against t = 0.
    const energy = (t: number) => 0.5 * (predX(t) ** 2 + predV(t) ** 2)
    const energyDriftPct = (Math.abs(energy(maxT) - energy(0)) / energy(0)) * 100

    return { tGrid, trueTrajectory, predT, predTrajectory, trainT, trainY, energyDriftPct, exitT }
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
              colour: tokens.fg,
              width: 1.5,
              dash: 'dashed',
            },
            {
              name: 'model prediction',
              x: results.predT,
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
            limits: [-Y_LIMIT, Y_LIMIT],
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
      caption="A unit oscillator, $x(t) = \cos t$ (dashed ink), is observed at eight noisy points (orange) for $t \le 6$ s. The solid line is the chosen model, fitted to those points by least squares. The unconstrained model (green) is a degree-5 polynomial in $t$: it follows the observations, then leaves the plotted range soon after $t = 6$. The conservation-enforced model (blue) is $a \cos t + b \sin t$, the solution family of $\ddot x = -x$: it keeps the period, and its energy $E = (x^2 + \dot x^2)/2$ is constant. The readout gives the change in the predicted energy between $t = 0$ and the horizon. The noise level moves the observations and both fits."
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
        { label: 'Training Data Horizon', value: `0 to 6 s (${results.trainT.length} samples)` },
        {
          label: 'Energy Drift at Horizon',
          value: `${results.energyDriftPct < 1e4 ? results.energyDriftPct.toFixed(1) : results.energyDriftPct.toExponential(1)}%`,
        },
        {
          label: 'Prediction Leaves Plot',
          value: results.exitT === null ? 'no' : `at t = ${results.exitT.toFixed(1)} s`,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
