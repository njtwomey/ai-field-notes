import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useColourMode,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { kernelMatrix, medianHeuristic, mmd2, twoDimensionalPair, witness } from '../_shared/twoSample'

const BOX = 4
const G = toFlat(linspace(-BOX, BOX, 41))
const GRID = G.flatMap((y) => G.map((x) => [x, y]))
const STEP = 0.05
const clamp = (v: number) => Math.min(BOX - 0.5, Math.max(-BOX + 0.5, v))
const snap = (v: number) => Number((Math.round(clamp(v) / STEP) * STEP).toFixed(2))

/**
 * The MMD witness function for a sample from P = N(0, I) and a sample from Q, a unit-variance Gaussian with a
 * draggable mean and a correlation ρ. The witness is positive where P's kernel mean embedding exceeds Q's and
 * negative where Q's does; MMD is the size of that difference.
 */
export function WitnessField() {
  const tokens = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({
    mx: 1,
    my: 0,
    rho: 0,
    median: true as boolean,
    logSigma: 0,
    n: 100,
    seed: 1,
  })

  const data = useMemo(
    () => twoDimensionalPair(values.seed, values.n, values.n, [values.mx, values.my], values.rho),
    [values.seed, values.n, values.mx, values.my, values.rho],
  )
  const pooled = useMemo(() => [...data.x, ...data.y], [data])
  const heuristic = useMemo(() => medianHeuristic(pooled), [pooled])
  const sigma = values.median ? heuristic : 10 ** values.logSigma

  const stats = useMemo(() => {
    const K = kernelMatrix(pooled, sigma)
    const N = pooled.length
    const ix = Array.from({ length: data.x.length }, (_, i) => i)
    const iy = Array.from({ length: data.y.length }, (_, i) => data.x.length + i)
    return { unbiased: mmd2(K, N, ix, iy, true), biased: mmd2(K, N, ix, iy, false) }
  }, [pooled, sigma, data])

  const surface = useMemo(() => {
    const w = witness(data.x, data.y, GRID, sigma)
    const field = G.map((_, r) => w.slice(r * G.length, (r + 1) * G.length))
    const top = Math.max(...w.map(Math.abs))
    return heatmap(field, {
      x: G,
      y: G,
      ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
      range: [-top, top],
      centre: 0,
      label: 'witness',
      opacity: 0.8,
    })
  }, [data, sigma, mode])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            {
              name: 'sample from P',
              x: data.x.map((p) => p[0]),
              y: data.x.map((p) => p[1]),
              colour: tokens.tab0,
              size: 4,
            },
            {
              name: 'sample from Q',
              x: data.y.map((p) => p[0]),
              y: data.y.map((p) => p[1]),
              colour: tokens.tab1,
              size: 4,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-BOX, BOX] },
          y: { label: 'x₂', limits: [-BOX, BOX] },
        },
      ),
    [surface, data, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The witness function"
      caption="A sample from $P = \mathcal{N}(0, I)$ and a sample from $Q$, over the witness function: the mean kernel similarity to $P$'s points minus the mean similarity to $Q$'s. Red marks where $P$ is denser at the kernel's scale, blue where $Q$ is. Drag the marker to move $Q$'s mean. With the means equal, set $\rho$ away from 0: both marginals stay $\mathcal{N}(0, 1)$, yet the witness picks out the diagonal along which $Q$ stretches. A very narrow kernel makes the witness a set of spikes on single points; a very wide one smears it into a slope."
      controls={
        <>
          <NumberField
            label="correlation of Q, ρ"
            value={values.rho}
            onChange={(v) => set({ rho: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
          <Toggle
            label="kernel width by the median heuristic"
            value={values.median}
            onChange={(v) => set({ median: v })}
          />
          <NumberField
            label="log₁₀ kernel width σ"
            value={values.logSigma}
            onChange={(v) => set({ logSigma: v })}
            min={-1}
            max={1}
            step={0.02}
          />
          <NumberField
            label="points in each sample"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={300}
            step={1}
            integer
            ladder={[20, 100, 300]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'σ', value: formatNumber(sigma) },
        { label: 'median heuristic', value: formatNumber(heuristic) },
        { label: 'MMD², unbiased', value: formatNumber(stats.unbiased) },
        { label: 'MMD², biased', value: formatNumber(stats.biased) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[values.mx, values.my]]}
              constrain={inBox([-BOX + 0.5, BOX - 0.5], [-BOX + 0.5, BOX - 0.5])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ mx: snap(p[0]), my: snap(p[1]) })
              }}
              colour={tokens.tab1}
              labels={['mean of Q']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
