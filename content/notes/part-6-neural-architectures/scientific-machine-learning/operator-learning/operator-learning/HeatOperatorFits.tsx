import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { norm } from 'omai-engine/numerics/linalg'
import { keyFromPath, normal } from 'omai-engine/random'
import { fromStorage, item, matmul, sub, toFlat, type Value } from 'omai-engine/tensor'
import {
  applyFourierMultiplier,
  fitDenseOperator,
  fitFourierMultiplier,
  heatOperatorPairs,
} from '../_shared/heat-operators'

/** Grid points of the periodic grid on [0, 1). */
const n = 32
/** Diffusivity and output time of u_t = D u_xx. */
const D = 0.1
const T = 0.1
const TRAIN = 128
const TEST = 50
const PANEL = 250
/** The training-set sizes on the error curve. */
const sizes = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
/** The relative L2 error ‖prediction − truth‖ / ‖truth‖ over every value of a batch together, on the plain values. */
const relativeL2Error = (truth: Float64Array, prediction: Float64Array) => {
  const t = fromStorage(truth, [truth.length], 'float64')
  return item(norm(sub(fromStorage(prediction, [prediction.length], 'float64'), t))) / item(norm(t))
}

/** The pairs, drawn once: 128 for training and 50 for testing, with one fixed draw of output noise. */
const pairs = (() => {
  const d = heatOperatorPairs(keyFromPath(0, 'operator-learning/heat'), {
    count: TRAIN + TEST,
    grid: n,
    diffusivity: D,
    time: T,
    prior: { modes: 15 },
  })
  return {
    x: d.x,
    a: Float64Array.from(toFlat(d.inputs)),
    u: Float64Array.from(toFlat(d.outputs)),
    z: Float64Array.from(toFlat(normal(keyFromPath(0, 'operator-learning/noise'), [TRAIN * n]))),
  }
})()
const rows = (v: Float64Array, from: number, to: number) =>
  fromStorage(v.slice(from * n, to * n), [to - from, n], 'float64')
const testInputs = rows(pairs.a, TRAIN, TRAIN + TEST)
const testOutputs = rows(pairs.u, TRAIN, TRAIN + TEST)
const testTruth = Float64Array.from(toFlat(testOutputs))
const data = (t: Value) => Float64Array.from(toFlat(t))

/** Both models fitted to the first m noisy pairs, with their test predictions and errors. */
function fitBoth(noisy: Float64Array, m: number) {
  const G = fitDenseOperator(rows(pairs.a, 0, m), rows(noisy, 0, m), 1e-3)
  const mult = fitFourierMultiplier(rows(pairs.a, 0, m), rows(noisy, 0, m))
  const dense = matmul(testInputs, G)
  const fourier = applyFourierMultiplier(mult, testInputs)
  return {
    dense: data(dense),
    fourier: data(fourier),
    denseError: relativeL2Error(testTruth, data(dense)),
    fourierError: relativeL2Error(testTruth, data(fourier)),
  }
}

/**
 * Test error of two linear operators fitted by least squares to noisy solved pairs of the heat equation: a dense map on
 * grid values, and one multiplier per Fourier mode.
 */
export function HeatOperatorFits() {
  const { values, set } = useParams({ noise: 0.01, N: 8, instance: 1 })
  const { noise, N, instance } = values
  const t = useTokens()

  const noisy = useMemo(
    () => Float64Array.from(pairs.u.subarray(0, TRAIN * n), (v, i) => v + noise * pairs.z[i]),
    [noise],
  )
  const fits = useMemo(() => sizes.map((m) => fitBoth(noisy, m)), [noisy])
  const fit = useMemo(() => fits[sizes.indexOf(N)] ?? fitBoth(noisy, N), [fits, noisy, N])
  const clamp = (e: number) => Math.min(Math.max(e, 1e-3), 2)
  const percent = (e: number) => `${(100 * e).toFixed(1)}%`

  const buildFunction = useCallback(
    (fig: Figure) => {
      const row = (v: Float64Array) => Array.from(v.subarray((instance - 1) * n, instance * n))
      // Close each periodic curve by repeating its first value at x = 1.
      const closed = (v: number[]) => [...v, v[0]]
      const xs = [...pairs.x, 1]
      return cartesian(
        [
          lines([
            { name: 'initial profile $u_0$', x: xs, y: closed(row(data(testInputs))), colour: t.muted },
            {
              name: 'true $u(\\cdot, 0.1)$',
              x: xs,
              y: closed(row(testTruth)),
              colour: t.fg,
              dash: 'dashed',
              width: 2.5,
            },
            { name: 'dense map', x: xs, y: closed(row(fit.dense)), colour: t.tab1 },
            { name: 'Fourier multiplier', x: xs, y: closed(row(fit.fourier)), colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          title: 'one test function',
          x: { label: '$x$', limits: [0, 1] },
          y: { label: '$u$', limits: [-2.5, 2.5] },
        },
      )
    },
    [fit, instance, t],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'dense map', x: sizes, y: fits.map((f) => clamp(f.denseError)), colour: t.tab1 },
            { name: 'Fourier multiplier', x: sizes, y: fits.map((f) => clamp(f.fourierError)), colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          title: 'test error against training-set size',
          x: { label: 'solved training pairs $N$', scale: 'log', limits: [1, TRAIN] },
          y: { label: 'relative test error', scale: 'log', limits: [1e-3, 2] },
        },
      ),
    [fits, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The same data, two operator families"
      caption={`Solved pairs of the heat equation $u_t = ${D} u_{xx}$ on the periodic interval $[0, 1)$: initial profiles $u_0$ drawn from a Gaussian prior and the exact solutions at $t$ = ${T}, observed with Gaussian noise of standard deviation $\\sigma$ on a grid of ${n} points. Two linear models are fitted by least squares to the first $N$ pairs. The dense map is an unrestricted ${n} × ${n} matrix on grid values (${n * n} numbers, ridge-regularised). The Fourier multiplier multiplies each Fourier mode of the input by one learned complex number (${n / 2 + 1} numbers), so it can only represent operators that commute with shifts. Bottom: the relative $L_2$ error on ${TEST} test pairs against $N$, at ${sizes.length} training-set sizes from 1 to ${TRAIN}. Drag the vertical line, or type $N$, to choose the training-set size; the top panel shows both models on one test function at that $N$, with its initial profile (grey) and true solution (dashed).`}
      controls={
        <>
          <NumberField
            label="noise on the solutions $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.05}
            step={0.005}
          />
          <NumberField
            label="training pairs $N$"
            value={N}
            onChange={(v) => set({ N: v })}
            min={1}
            max={TRAIN}
            step={1}
            integer
            ladder={[1, 4, 16, 64, 128]}
          />
          <NumberField
            label="test function"
            value={instance}
            onChange={(v) => set({ instance: v })}
            min={1}
            max={TEST}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'dense map, test error', value: percent(fit.denseError) },
        { label: 'Fourier multiplier, test error', value: percent(fit.fourierError) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildFunction} />
        <ResponsiveChart
          aspect={720 / PANEL}
          narrowAspect={350 / PANEL}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={N}
              onChange={(v) => set({ N: Math.min(TRAIN, Math.max(1, Math.round(v))) })}
              min={1}
              max={TRAIN}
              step={1}
              label="$N$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
