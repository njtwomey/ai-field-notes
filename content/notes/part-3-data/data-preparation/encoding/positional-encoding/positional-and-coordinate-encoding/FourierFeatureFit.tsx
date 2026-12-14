import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { dopplerCurve } from 'omai-engine/datasets'
import { randomFourierFeatures, rbfKernel } from 'omai-engine/kernels'
import { linearModel } from 'omai-engine/linear'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { toFlat, type TensorLike } from 'omai-engine/tensor'

const NOISE = 0.05
const TRAIN_N = 200
// The ridge penalty on the summed squared error; omai's alpha scales the per-sample loss, so it is L2 / n.
const L2 = 1e-3

/** Noisy samples of the Doppler function: sorted uniform inputs, or an even grid including both ends. */
const doppler = (name: string, n: number, design: 'sorted' | 'grid') =>
  generate(dopplerCurve, { knobs: { n, noise: NOISE, design }, key: keyFromPath(0, `fourier-features/${name}`) })
const rmse = (y: TensorLike, fitted: TensorLike) => rootMeanSquaredError(y, fitted).estimate.value

type Encoding = 'raw' | 'fourier'
const ENCODINGS: { value: Encoding; label: string }[] = [
  { value: 'raw', label: 'raw coordinate' },
  { value: 'fourier', label: 'Fourier features' },
]

/** A coordinate encoded by random Fourier features of one lengthscale, and a ridge regression on the features. */
export function FourierFeatureFit() {
  const { values, set } = useParams({ encoding: 'fourier' as Encoding, lengthscale: 0.03, components: 200, seed: 1 })
  const { encoding, lengthscale, components, seed } = values
  const view = useMemo(() => {
    const train = doppler('train', TRAIN_N, 'sorted').data
    const test = doppler('test', 500, 'sorted').data
    const grid = doppler('grid', 801, 'grid')
    const shown = {
      train: { x: toFlat(train.x), y: toFlat(train.y) },
      grid: { x: toFlat(grid.data.x), f: toFlat(grid.truth.regressionFunction!(grid.data.x)) },
    }
    if (encoding === 'raw') {
      const model = linearModel({ alpha: 0 }).fit({ x: train.x, y: train.y })
      return {
        ...shown,
        fit: toFlat(model.predict(grid.data.x)),
        trainRmse: rmse(train.y, model.predict(train.x)),
        testRmse: rmse(test.y, model.predict(test.x)),
      }
    }
    const encoder = randomFourierFeatures({
      inputDim: 1,
      nComponents: components,
      kernel: rbfKernel({ lengthScale: lengthscale }),
      key: keyFromPath(0, `fourier-features/draws/${seed}`),
    })
    const model = linearModel({ alpha: L2 / TRAIN_N }).fit({ x: encoder.transform(train.x), y: train.y })
    const predict = (x: TensorLike) => model.predict(encoder.transform(x))
    return {
      ...shown,
      fit: toFlat(predict(grid.data.x)),
      trainRmse: rmse(train.y, predict(train.x)),
      testRmse: rmse(test.y, predict(test.x)),
    }
  }, [encoding, lengthscale, components, seed])
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training data', x: view.train.x, y: view.train.y, colour: t.muted }]),
          lines([
            { name: 'true function', x: view.grid.x, y: view.grid.f, colour: t.fg, dash: 'dashed' },
            { name: 'fitted', x: view.grid.x, y: view.fit, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-0.7, 0.7] } },
      ),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fourier features resolve fine detail"
      caption={`200 noisy samples (noise standard deviation ${NOISE}) of the Doppler function, which oscillates fast near $x = 0$ and slowly near $x = 1$. A least-squares fit on the raw coordinate can only be a line. A ridge regression on $D$ random Fourier features $\\cos(\\omega x + b)$, with frequencies $\\omega$ drawn from a normal distribution of standard deviation $1/\\ell$, fits detail down to a scale of about the lengthscale $\\ell$: a long $\\ell$ smooths away the fast oscillations, a short $\\ell$ fits the noise and the test error rises again. The test error uses 500 fresh samples; ${NOISE} is the best achievable.`}
      controls={
        <>
          <Choice label="encoding" value={encoding} options={ENCODINGS} onChange={(v) => set({ encoding: v })} />
          <NumberField
            label="lengthscale $\ell$"
            value={lengthscale}
            onChange={(v) => set({ lengthscale: v })}
            min={0.001}
            max={1}
            log
            ladder={[0.1, 0.03, 0.01, 0.003]}
          />
          <NumberField
            label="features $D$"
            value={components}
            onChange={(v) => set({ components: v })}
            min={2}
            max={2000}
            integer
            ladder={[20, 200, 800]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'training RMSE', value: formatNumber(view.trainRmse) },
        { label: 'test RMSE', value: formatNumber(view.testRmse) },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
