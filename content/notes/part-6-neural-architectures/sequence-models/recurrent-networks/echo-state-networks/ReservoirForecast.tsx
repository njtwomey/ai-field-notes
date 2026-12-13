import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import { ESN_DT, ESN_TEST, type EsnInput, type EsnResult } from '../_shared/reservoir'

type Mode = 'free' | 'forced'
const MODES: { value: Mode; label: string }[] = [
  { value: 'free', label: 'free running' },
  { value: 'forced', label: 'teacher forced' },
]
/** Training steps shown before the test span. */
const SHOWN_TRAIN = 200
/** Largest Lyapunov exponent of the Lorenz system at its standard parameters, per time unit. */
const LYAPUNOV = 0.9
/** A free-running prediction that has diverged is drawn at the edge of the chart. */
const clampDraw = (v: number) => Math.max(-1.5, Math.min(1.5, v))

/**
 * An echo state network forecasting the Lorenz system: a fixed random reservoir, a ridge readout fitted to predict the
 * next sample, and a test span run either on the true inputs or on the network's own predictions.
 */
export function ReservoirForecast() {
  const t = useTokens()
  const { values, set } = useParams({
    units: 100,
    rho: 0.9,
    leak: 0.3,
    lambda: 1e-4,
    train: 1000,
    mode: 'free' as Mode,
  })
  const { units, rho, leak, lambda, train, mode } = values

  const stages = useMemo(() => {
    const input: EsnInput = { units, rho, leak, lambda, train, freeRunning: mode === 'free' }
    return [
      contentStage<undefined, EsnResult>({
        name: 'driving the reservoir',
        module: 'echo-state-networks/esn',
        fn: 'esnStudy',
        input: () => input,
      }),
    ]
  }, [units, rho, leak, lambda, train, mode])
  const job = useJob<EsnResult>({ stages, inputs: [units, rho, leak, lambda, train, mode] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)

  const view = useMemo(() => {
    if (!result) return undefined
    const n = result.train
    const from = Math.max(0, n - SHOWN_TRAIN)
    const steps = Array.from({ length: n - from + ESN_TEST }, (_, k) => from + k + 1 - n)
    const truth = result.truth.slice(from, n + ESN_TEST)
    const prediction = [...result.trainPrediction.slice(from), ...result.testPrediction].map(clampDraw)
    const traces = result.traces.map((trace) => trace.slice(from, n + ESN_TEST))
    return { steps, truth, prediction, traces }
  }, [result])

  const buildForecast = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Lorenz $x$ / 20', x: view?.steps ?? [], y: view?.truth ?? [], colour: t.fg, width: 1.5 },
            { name: 'network prediction', x: view?.steps ?? [], y: view?.prediction ?? [], colour: t.tab0, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step (0 = end of training)', limits: [-SHOWN_TRAIN, ESN_TEST] },
          y: { label: 'value', limits: [-1.2, 1.2] },
        },
      ),
    [view, t],
  )
  const buildStates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            (view?.traces.length ? view.traces : [[]]).map((y, i) => ({
              name: `unit ${i + 1}`,
              x: y.length ? (view?.steps ?? []) : [],
              y,
              colour: t.muted,
              width: 1,
              opacity: 0.9 - 0.12 * i,
            })),
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step (0 = end of training)', limits: [-SHOWN_TRAIN, ESN_TEST] },
          y: { label: 'reservoir state', limits: [-1, 1] },
        },
      ),
    [view, t],
  )

  const valid = result?.validSteps
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A fixed reservoir forecasting a chaotic series"
      caption={`The input is the $x$ coordinate of the Lorenz system, sampled every ${ESN_DT} time units and divided by 20. A reservoir of $N$ tanh units with random recurrent weights at spectral radius $\\rho$ and leak rate $\\alpha$ is driven by it. After a washout of 100 steps, a ridge regression with penalty $\\lambda$ fits the readout that predicts the next sample from $[1, \\mathbf{u}_t, \\mathbf{x}_t]$, over the chosen number of training steps; nothing else is trained. Step 0 marks the end of training. In teacher-forced mode each test step reads the true input, so the prediction is a one-step forecast. In free-running mode the network reads its own previous prediction: it then generates the series by itself and follows the truth until the errors grow, as they must on a chaotic system. The lower chart shows five reservoir units over the same steps. A larger $\\rho$ or a smaller $\\alpha$ gives the reservoir longer memory; $\\rho$ well above 1 makes it chaotic itself and the forecast fails.`}
      controls={
        <>
          <NumberField
            label="reservoir units $N$"
            value={units}
            onChange={(v) => set({ units: v })}
            min={10}
            max={300}
            step={10}
            integer
            ladder={[25, 50, 100, 200, 300]}
          />
          <NumberField
            label="spectral radius $\rho$"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0.05}
            max={2}
            step={0.05}
          />
          <NumberField
            label="leak rate $\alpha$"
            value={leak}
            onChange={(v) => set({ leak: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="ridge penalty $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={1e-10}
            max={10}
            log
            ladder={[1e-8, 1e-6, 1e-4, 1e-2, 1]}
          />
          <NumberField
            label="training steps"
            value={train}
            onChange={(v) => set({ train: v })}
            min={100}
            max={3000}
            step={50}
            integer
            ladder={[250, 500, 1000, 2000, 3000]}
          />
          <Choice label="test" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
        </>
      }
      readouts={[
        { label: 'training NRMSE', value: result ? formatNumber(result.trainNrmse) : '…' },
        { label: 'test NRMSE', value: result ? formatNumber(result.testNrmse) : '…' },
        {
          label: 'steps before the error exceeds 0.4 sd',
          value:
            valid === undefined
              ? '…'
              : `${valid}${valid >= ESN_TEST ? '+' : ''} (${formatNumber(valid * ESN_DT * LYAPUNOV, { digits: 2 })} Lyapunov times)`,
        },
        { label: '‖readout weights‖', value: result ? formatNumber(result.weightNorm) : '…' },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={buildForecast} />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2} build={buildStates} />
      </div>
    </FigureFrame>
  )
}
