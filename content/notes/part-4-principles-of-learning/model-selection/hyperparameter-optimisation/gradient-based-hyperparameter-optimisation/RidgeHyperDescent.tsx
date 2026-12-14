import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { linearRegressionSample, ridgeHyperDescentAlgorithm, ridgeHypergradient } from '../_shared/ridgeHypergradient'

const FEATURES = 20
const WEIGHTS = Array.from({ length: FEATURES }, (_, j) => 2 * 0.75 ** j)
const NOISE = 2
const TEST_ROWS = 4000
const LOG_LAMBDA = toFlat(linspace(-2, 3, 101))
const STEPS = 40
const snap = (v: number) => Math.min(3, Math.max(-2, Number((Math.round(v / 0.05) * 0.05).toFixed(2))))

/**
 * Gradient descent on log λ for ridge regression, using the implicit-function hypergradient of the validation loss,
 * beside the test error of the same fits on a large fresh sample.
 */
export function RidgeHyperDescent() {
  const t = useTokens()
  const { values, set } = useParams({ start: -1, eta: 1, nTrain: 40, nVal: 40, seed: 1 })
  const { start, eta, nTrain, nVal, seed } = values

  const data = useMemo(() => {
    const make = (name: string, n: number) =>
      linearRegressionSample(keyFromPath(0, `ridge-hyper-descent/${seed}`, name), n, WEIGHTS, NOISE)
    const train = make('train', nTrain)
    const val = make('val', nVal)
    const test = make('test', TEST_ROWS)
    const lambdas = LOG_LAMBDA.map((v) => 10 ** v)
    const onVal = ridgeHypergradient(train, val)
    const onTest = ridgeHypergradient(train, test)
    return {
      onVal,
      onTest,
      lambdas,
      valLoss: lambdas.map((l) => onVal(l).loss),
      testLoss: lambdas.map((l) => onTest(l).loss),
    }
  }, [nTrain, nVal, seed])

  const steps = useMemo(
    () =>
      Array.from(
        iterate(ridgeHyperDescentAlgorithm(data.onVal, { lambda0: 10 ** start, eta }), { maxSteps: STEPS, seed: 0 }),
        (s) => s.state,
      ),
    [data, eta, start],
  )

  // The visible step, back to 0 whenever the run changes.
  const pb = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [steps, pause, seek])
  const at = Math.min(pb.frame, steps.length - 1)
  const now = steps[at]
  const testNow = Number.isFinite(now.lambda) && now.lambda > 0 ? data.onTest(now.lambda).loss : NaN

  // The tangent of the validation loss in ln λ at the current iterate, over a factor of 3 either side.
  const tangent = [now.lambda / 3, now.lambda * 3]
  const tangentY = tangent.map((l) => now.loss + now.gradient * Math.log(l / now.lambda))
  const path = steps.slice(0, at + 1)
  const argminOf = (ys: number[]) => data.lambdas[ys.indexOf(Math.min(...ys))]
  const yRange = useHeldRange(
    niceRange(padRange(extentOf([...data.valLoss, ...data.testLoss].filter(Number.isFinite)) ?? [0, 1], 0.04)),
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'validation loss', x: data.lambdas, y: data.valLoss, colour: t.tab1, width: 2 },
            { name: 'test error (truth)', x: data.lambdas, y: data.testLoss, colour: t.fg, width: 2 },
            { name: 'tangent', x: tangent, y: tangentY, colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
          ]),
          points([{ name: 'iterates', x: path.map((s) => s.lambda), y: path.map((s) => s.loss), colour: t.tab1 }]),
        ],
        {
          figure: fig,
          x: { label: 'penalty $\\lambda$', scale: 'log', limits: [0.01, 1000] },
          y: { label: 'mean squared error', limits: yRange },
        },
      ),
    [data, tangent, tangentY, path, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Descending on a ridge penalty by its hypergradient"
      caption="Ridge regression on $n$ training rows of 20 standard-normal inputs with true coefficients $2 \cdot 0.75^{j-1}$ and noise of standard deviation 2. Orange: the validation loss on $m$ rows, the objective being minimised. Ink: the test error of the same fits on 4,000 fresh rows, the truth the validation loss estimates. Each step of the player moves $\ln \lambda$ against the hypergradient $dL/d \ln \lambda$, computed by the implicit function theorem from one extra solve; the iterates are orange points, and the short grey dashed line is the tangent it follows. Drag the start $\lambda_0$. A large step size overshoots; a small validation set puts the validation minimum far from the test minimum."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="start $\log_{10} \lambda_0$"
              value={start}
              onChange={(v) => set({ start: snap(v) })}
              min={-2}
              max={3}
              step={0.05}
            />
            <NumberField
              label="step size $\eta$ on $\ln \lambda$"
              value={eta}
              onChange={(v) => set({ eta: v })}
              min={0.001}
              max={10}
              ladder={[0.1, 0.3, 1, 3]}
            />
            <NumberField
              label="training rows $n$"
              value={nTrain}
              onChange={(v) => set({ nTrain: v })}
              min={25}
              max={400}
              integer
              ladder={[30, 40, 100, 200]}
            />
            <NumberField
              label="validation rows $m$"
              value={nVal}
              onChange={(v) => set({ nVal: v })}
              min={5}
              max={400}
              integer
              ladder={[10, 20, 40, 100]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          </div>
          <Player controller={pb} stamp={(f) => `step ${f} of ${steps.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: String(now.t) },
        { label: '$\\lambda$', value: formatNumber(now.lambda) },
        { label: 'validation loss', value: formatNumber(now.loss) },
        { label: '$dL/d \\ln \\lambda$', value: formatNumber(now.gradient) },
        { label: 'test error at $\\lambda$', value: formatNumber(testNow) },
        { label: '$\\lambda$ minimising validation (grid)', value: formatNumber(argminOf(data.valLoss)) },
        { label: '$\\lambda$ minimising test (grid)', value: formatNumber(argminOf(data.testLoss)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab0}
            axis="x"
            value={10 ** start}
            onChange={(v) => set({ start: snap(Math.log10(v)) })}
            min={0.01}
            max={1000}
            label="$\lambda_0$"
          />
        }
      />
    </FigureFrame>
  )
}
