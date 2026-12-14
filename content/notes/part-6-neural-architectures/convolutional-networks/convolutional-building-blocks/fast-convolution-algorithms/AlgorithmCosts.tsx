import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { convolutionAlgorithmCosts, winogradRelativeError } from '../_shared/fast-convolution'

const KERNELS = Array.from({ length: 15 }, (_, i) => i + 1)

const megabytes = (numbers: number) => `${formatNumber((4 * numbers) / 2 ** 20)} MB`
const count = (v: number) => (v >= 1e9 ? `${formatNumber(v / 1e9)} G` : `${formatNumber(v / 1e6)} M`)

/**
 * Real multiplications per image of one stride-1, same-padded layer against kernel size, by the direct sum (and
 * im2col, which does the same products), FFT convolution over the whole map, and Winograd F(m × m, k × k).
 */
export function AlgorithmCosts() {
  const t = useTokens()
  const { values, set } = useParams({
    size: 56,
    channels: 64,
    batch: 32,
    tile: '2' as '2' | '4' | '6',
    precomputed: false as boolean,
    kernel: 3,
  })
  const m = Number(values.tile)
  const k = Math.round(values.kernel)

  const curves = useMemo(() => {
    const per = (v: number) => v / values.batch
    const costs = KERNELS.map((kk) =>
      convolutionAlgorithmCosts({
        height: values.size,
        width: values.size,
        inChannels: values.channels,
        outChannels: values.channels,
        kernel: kk,
        batch: values.batch,
        tile: m,
        precomputedKernels: values.precomputed,
      }),
    )
    return {
      costs,
      direct: costs.map((c) => per(c.direct.multiplies)),
      fft: costs.map((c) => per(c.fft.multiplies)),
      winograd: costs.map((c) => per(c.winograd.multiplies)),
    }
  }, [values.size, values.channels, values.batch, m, values.precomputed])

  const error = useMemo(() => winogradRelativeError(m, k, 8), [m, k])
  const c = curves.costs[k - 1] ?? curves.costs[0]
  const perImage = (v: number) => v / values.batch

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'direct and im2col', x: KERNELS, y: curves.direct, colour: t.tab0, markers: true },
            { name: 'FFT over the whole map', x: KERNELS, y: curves.fft, colour: t.tab1, markers: true },
            { name: `Winograd, $m = ${m}$`, x: KERNELS, y: curves.winograd, colour: t.tab2, markers: true },
          ]),
          points([
            {
              name: `$k = ${k}$`,
              x: [k, k, k],
              y: [curves.direct[k - 1] ?? 0, curves.fft[k - 1] ?? 0, curves.winograd[k - 1] ?? 0],
              colour: t.fg,
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'kernel size $k$', limits: [0.5, 15.5], ticks: { interval: 1 } },
          y: { label: 'real multiplications per image', scale: 'log' },
        },
      ),
    [curves, m, k, t],
  )
  if (c === undefined) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Multiplications of four ways to compute one layer"
      caption="One stride-1 layer with same padding on an $H \times H$ map from $C$ to $C' = C$ channels, for kernel sizes 1 to 15. The direct sum and im2col do the same $k^2 C C' H^2$ multiplications; im2col only reorganises them into one matrix product. FFT convolution transforms every input map, kernel and output map once over the zero-padded map and multiplies spectra pointwise; its cost barely depends on $k$ and jumps when $H + k - 1$ passes a power of two. Winograd $F(m \times m, k \times k)$ needs $(m + k - 1)^2$ products per tile of $m \times m$ outputs. Drag the guide to a kernel size. At 3 × 3 the products alone are 2.25 times fewer than direct for $m = 2$ and 4 times fewer for $m = 4$, and the transforms take back a little of the saving. The float32 error in the readouts grows by orders of magnitude with the tile, which is why only small tiles and kernels are used. At batch 1 the FFT pays for one kernel transform per channel pair, $C C' = 4096$ of them at the defaults, and loses to the direct sum at 3 × 3; a larger batch shares those transforms."
      controls={
        <>
          <NumberField
            label="feature map side $H = W$"
            value={values.size}
            onChange={(v) => set({ size: v })}
            min={4}
            max={512}
            integer
            ladder={[7, 14, 28, 56, 112, 224]}
          />
          <NumberField
            label="channels $C = C'$"
            value={values.channels}
            onChange={(v) => set({ channels: v })}
            min={1}
            max={2048}
            integer
            ladder={[3, 16, 64, 128, 256, 512]}
          />
          <NumberField
            label="batch $N$"
            value={values.batch}
            onChange={(v) => set({ batch: v })}
            min={1}
            max={1024}
            integer
            ladder={[1, 8, 32, 128]}
          />
          <Choice
            label="Winograd outputs per tile side"
            value={values.tile}
            options={[
              { value: '2' as const, label: '$m = 2$' },
              { value: '4' as const, label: '$m = 4$' },
              { value: '6' as const, label: '$m = 6$' },
            ]}
            onChange={(v) => set({ tile: v })}
          />
          <Toggle
            label="kernel transforms kept (inference)"
            value={values.precomputed}
            onChange={(v) => set({ precomputed: v })}
          />
        </>
      }
      readouts={[
        { label: `direct and im2col, $k = ${k}$`, value: count(perImage(c.direct.multiplies)) },
        {
          label: 'FFT',
          value: `${count(perImage(c.fft.multiplies))} (${formatNumber(c.direct.multiplies / c.fft.multiplies)}× fewer), size ${c.fft.size[0]} × ${c.fft.size[1]}`,
        },
        {
          label: `Winograd $F(${m} \\times ${m}, ${k} \\times ${k})$`,
          value: `${count(perImage(c.winograd.multiplies))} (${formatNumber(c.direct.multiplies / c.winograd.multiplies)}× fewer), tile ${c.winograd.tileSize} × ${c.winograd.tileSize}`,
        },
        { label: 'im2col workspace per batch (float32)', value: megabytes(c.im2col.workspace) },
        { label: 'FFT workspace per batch', value: megabytes(c.fft.workspace) },
        { label: 'Winograd workspace per batch', value: megabytes(c.winograd.workspace) },
        {
          label: 'float32 relative error: Winograd / direct',
          value: `${error.winograd.toExponential(1)} / ${error.direct.toExponential(1)}`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={350 / 280}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={k}
            onChange={(x) => set({ kernel: Math.min(15, Math.max(1, Math.round(x))) })}
            min={1}
            max={15}
            step={1}
            label="kernel size"
          />
        }
      />
    </FigureFrame>
  )
}
