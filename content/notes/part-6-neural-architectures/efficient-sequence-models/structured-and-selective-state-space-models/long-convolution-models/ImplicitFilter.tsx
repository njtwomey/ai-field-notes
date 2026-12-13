import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { causalConvolution } from 'omai-engine/nn'
import { fftConvolve } from 'omai-engine/numerics/convolution'
import { Generator, keyFromPath } from 'omai-engine/random'
import { sliceAxis, toFlat } from 'omai-engine/tensor'
import { convolutionMultiplies, implicitFilter } from '../_shared/ssm'

const L = 512
const STEPS = Array.from({ length: L }, (_, t) => t)

/** A seeded test input: a slow sinusoid plus noise, with a burst near the start. */
const U = (() => {
  const noise = toFlat(new Generator(21).normal([L]))
  return STEPS.map((t) => Math.sin((2 * Math.PI * t) / 128) + 0.4 * noise[t] + (t >= 20 && t < 28 ? 3 : 0))
})()

const LENGTHS = Array.from({ length: 13 }, (_, i) => 2 ** (i + 4))
const COSTS = LENGTHS.map((n) => convolutionMultiplies(n))
const CROSSOVER = LENGTHS.find((_, i) => COSTS[i].fft < COSTS[i].direct) ?? NaN
const AT = convolutionMultiplies(L)
const PANEL = 720 / 200

/**
 * An implicit long filter: a small network with sine activations maps the positional encoding of each lag t to a
 * filter value, and an exponential window shapes it. The filter, as long as the input, is applied by FFT convolution
 * and by the direct sum, which agree; the multiply counts of the two methods are compared against length.
 */
export function ImplicitFilter() {
  const tk = useTokens()
  const { values, set } = useParams({ decay: 6, bias: 0.02, features: 8, frequency: 10, seed: 1 })
  const { decay, bias, features, frequency, seed } = values

  const result = useMemo(() => {
    const f = implicitFilter(keyFromPath(0, seed, 'implicit-filter'), L, {
      features,
      width: 32,
      depth: 2,
      frequency,
      decay,
      bias,
    })
    const scale = Math.max(...f.raw.map(Math.abs))
    // The causal convolution is the first L outputs of the full convolution, here by FFT.
    const fft = toFlat(sliceAxis(fftConvolve(f.filter, U), 0, 0, L))
    const direct = toFlat(causalConvolution(U, f.filter))
    const error = Math.max(...fft.map((v, t) => Math.abs(v - direct[t])))
    return { filter: f.filter, envelope: f.window.map((w) => w * scale), fft, direct, error }
  }, [decay, bias, features, frequency, seed])

  const hRange = useHeldRange(fitRange([...result.filter, ...result.envelope]), `${seed}`)
  const yRange = useHeldRange(fitRange([...U, ...result.fft]), `${seed}`)

  const buildFilter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'window × max|FFN|',
              x: STEPS,
              y: result.envelope,
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'filter $h_t$', x: STEPS, y: result.filter, colour: tk.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'lag $t$', limits: [0, L - 1] }, y: { label: '$h_t$', limits: hRange } },
      ),
    [result, hRange, tk],
  )
  const buildOutput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input $v$', x: STEPS, y: U, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'FFT convolution', x: STEPS, y: result.fft, colour: tk.tab1 },
          ]),
          points([{ name: 'direct sum', x: STEPS, y: result.direct, colour: tk.tab2, size: 4 }]),
        ],
        { figure: fig, x: { label: 'position $t$', limits: [0, L - 1] }, y: { label: '$y_t$', limits: yRange } },
      ),
    [result, yRange, tk],
  )
  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'direct, $L(L + 1)/2$',
              x: LENGTHS,
              y: COSTS.map((c) => c.direct),
              colour: tk.tab0,
              markers: true,
            },
            { name: 'FFT, padded', x: LENGTHS, y: COSTS.map((c) => c.fft), colour: tk.tab1, markers: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sequence length $L$', scale: 'log', limits: [16, 65536] },
          y: { label: 'multiplies', scale: 'log' },
        },
      ),
    [tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="An implicit filter as long as the sequence"
      caption="A two-layer network with sine activations maps the positional encoding of each lag $t$ ($K$ complex exponentials) to a filter value $h_t$, and the window $\exp(-\alpha t/L)$ + bias shapes it (dashed envelope). Raise $K$ or the sine frequency for filters with more high-frequency content; raise the decay to concentrate the filter on recent inputs. The 512-tap filter is applied to the input by FFT (line) and by the direct sum (dots): the outputs agree to rounding error. The last panel counts multiplies for one causal convolution: $L(L + 1)/2$ for the direct sum, about $3M \log_2 M$ for FFTs padded to $M \geq 2L$."
      controls={
        <>
          <NumberField
            label="window decay $\alpha$"
            value={decay}
            onChange={(v) => set({ decay: v })}
            min={0}
            max={30}
            step={0.5}
          />
          <NumberField
            label="window bias"
            value={bias}
            onChange={(v) => set({ bias: v })}
            min={0}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="encoding features $K$"
            value={features}
            onChange={(v) => set({ features: v })}
            min={1}
            max={32}
            step={1}
            integer
            ladder={[2, 8, 32]}
          />
          <NumberField
            label="sine frequency $\omega$"
            value={frequency}
            onChange={(v) => set({ frequency: v })}
            min={1}
            max={30}
            step={0.5}
          />
          <NumberField
            label="network seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            step={1}
            integer
            ladder={[1, 2, 3]}
          />
        </>
      }
      readouts={[
        { label: 'max |FFT − direct|', value: result.error.toExponential(1) },
        {
          label: 'multiplies at $L = 512$, direct / FFT',
          value: `${formatNumber(AT.direct)} / ${formatNumber(AT.fft)}`,
        },
        { label: 'FFT cheaper from $L$ =', value: `${CROSSOVER}` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={PANEL} narrowAspect={2} build={buildFilter} />
        <ResponsiveChart aspect={PANEL} narrowAspect={2} build={buildOutput} />
        <ResponsiveChart aspect={PANEL} narrowAspect={2} build={buildCost} />
      </div>
    </FigureFrame>
  )
}
