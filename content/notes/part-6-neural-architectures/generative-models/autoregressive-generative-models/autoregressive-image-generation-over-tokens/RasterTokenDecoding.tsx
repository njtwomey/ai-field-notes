import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { decodeTokens, pairModel, sampleRaster, tokenSet } from '../_shared/image-tokens'
import { codebookTiles, tokenGridValues } from '../_shared/token-panels'
import { cellsOf, columnAxis, rowAxis, rowY, SEQUENTIAL, topRowFirst } from '../_shared/grid-chart'

type Source = 'held-out' | 'sample'
const SOURCES: { value: Source; label: string }[] = [
  { value: 'held-out', label: 'tokens of a held-out image' },
  { value: 'sample', label: 'a sample from the left-and-up model' },
]
/** Images: 64 × 64 pixels in 4 × 4 patches, so 16 × 16 = 256 tokens; the first HELD_OUT are not counted. */
const SIZE = 64
const PATCH = 4
const IMAGES = 120
const HELD_OUT = 10

const grey = (z: number[][], label: string): Layer =>
  heatmap(topRowFirst(z), {
    x: cellsOf(z[0]?.length ?? 0),
    y: cellsOf(z.length),
    smooth: 'cells',
    ramp: SEQUENTIAL,
    range: [0, 1],
    colourBar: false,
    label,
  })

/**
 * Raster-order generation over image tokens. A toy tokeniser (k-means codes of 4 × 4 patches of the engine's shapes
 * images) turns a 64 × 64 image into a 16 × 16 grid of codebook indices; the player reveals the grid one token per
 * step, left to right and top to bottom, as an autoregressive transformer generates it, and decodes each token to its
 * patch.
 */
export function RasterTokenDecoding() {
  const t = useTokens()
  const { values, set } = useParams({ codes: 16, source: 'held-out' as Source, image: 0 })
  const K = values.codes

  const tokens = useMemo(() => tokenSet({ n: IMAGES, size: SIZE, patch: PATCH, codes: K, seed: 1 }), [K])
  const model = useMemo(() => pairModel(tokens.grids.slice(HELD_OUT), K, tokens.g), [tokens, K])
  const g = tokens.g
  const N = g * g

  const run = useMemo(() => {
    if (values.source === 'held-out') {
      const grid = tokens.grids[values.image % HELD_OUT] ?? []
      return { grid, prob: [] as number[] }
    }
    return sampleRaster(model, values.image)
  }, [tokens, model, values.source, values.image])

  const playback = usePlayback(N + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const step = Math.min(playback.frame, N)
  const shown = useMemo(() => run.grid.map((v, i) => (i < step ? v : -1)), [run, step])

  const buildTokens = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [grey(tokenGridValues(shown, g, K), 'token index')]
      if (step < N)
        layers.push(
          points([
            {
              name: 'next token',
              x: [step % g],
              y: [rowY(Math.floor(step / g), g)],
              colour: t.tab1,
              symbol: 'rect',
              size: 9,
            },
          ]),
        )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: columnAxis('token column', g),
        y: rowAxis('token row', g),
      })
    },
    [shown, g, K, step, N, t],
  )

  const buildImage = useCallback(
    (fig: Figure) =>
      cartesian([grey(decodeTokens(tokens, shown), 'pixel')], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: columnAxis('pixel column', SIZE),
        y: rowAxis('pixel row', SIZE),
      }),
    [tokens, shown],
  )

  const tiles = useMemo(() => codebookTiles(tokens, 8), [tokens])
  const buildCodebook = useCallback(
    (fig: Figure) => {
      const h = tiles.length
      const w = tiles[0]?.length ?? 0
      return cartesian([grey(tiles, 'code')], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        adjustable: 'box',
        x: { limits: [-0.5, w - 0.5], show: false, splitLine: false },
        y: { limits: [-0.5, h - 0.5], show: false, splitLine: false },
      })
    },
    [tiles],
  )

  const bits = N * Math.log2(K)
  const current = step > 0 ? run.grid[step - 1] : undefined
  const p = step > 0 ? run.prob[step - 1] : undefined
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Generating an image token by token"
      caption="A toy tokeniser cuts each $64 \times 64$ image of the engine's shapes dataset into $4 \times 4$ patches and replaces every patch by the nearest of $K$ codes found by $k$-means (bottom: the codebook, sorted from dark to bright). An image becomes a $16 \times 16$ grid of 256 indices. Play to reveal the grid in raster order, one token per step, as a decoder-only transformer generates it; the orange square is the position predicted next. Left: the token indices (dark code to bright code). Right: each revealed token decoded to its patch. A held-out image shows the sequence a model is trained to predict with teacher forcing. A sample comes from a toy model that predicts each token from its left and upper neighbours only, by pair counts over 110 training grids: it draws plausible local edges but no whole shapes, the failure a transformer's full-prefix attention removes."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="codebook size $K$"
              value={K}
              onChange={(v) => set({ codes: v })}
              min={4}
              max={64}
              step={1}
              integer
              ladder={[8, 16, 32, 64]}
            />
            <Select label="sequence" value={values.source} options={SOURCES} onChange={(v) => set({ source: v })} />
            <NumberField
              label={values.source === 'held-out' ? 'held-out image' : 'seed'}
              value={values.image}
              onChange={(v) => set({ image: v })}
              min={0}
              max={values.source === 'held-out' ? HELD_OUT - 1 : 99}
              step={1}
              integer
            />
          </div>
          <Player controller={playback} stamp={(f) => `token ${Math.min(f, N)} of ${N}`} />
        </div>
      }
      readouts={[
        { label: 'tokens per image', value: `${g} × ${g} = ${N}` },
        { label: 'bits per image', value: `${N} × log2 ${K} = ${formatNumber(bits)}` },
        { label: 'bits of the 8-bit pixels', value: `${SIZE * SIZE * 8}` },
        {
          label: 'last token',
          value:
            current === undefined
              ? 'none yet'
              : p === undefined
                ? `code ${current}`
                : `code ${current}, drawn with probability ${formatNumber(p)}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildTokens} />
        <ResponsiveChart className="min-w-0" square build={buildImage} />
      </div>
      <div className="mx-auto mt-2 max-w-[360px] space-y-1">
        <div className="text-center text-xs text-muted-foreground">codebook: {K} codes of 4 × 4 pixels</div>
        <ResponsiveChart aspect={360 / 140} build={buildCodebook} />
      </div>
    </FigureFrame>
  )
}
