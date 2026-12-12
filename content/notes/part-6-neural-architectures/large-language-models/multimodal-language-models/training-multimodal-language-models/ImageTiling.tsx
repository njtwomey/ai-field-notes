import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { anyResolutionGrid } from 'omai-engine/vision'

const MAX_SIDE = 2400
const LONG = Array.from({ length: 290 }, (_, i) => 112 + 8 * i)

/**
 * Any-resolution tiling of one image: the grid of tiles chosen for its aspect ratio, the crops it is cut into, and the
 * visual tokens that costs, against resizing the whole image to one tile.
 */
export function ImageTiling() {
  const t = useTokens()
  const { values, set } = useParams({
    width: 1344,
    height: 672,
    tile: 336,
    maxTiles: 12,
    perTile: 576,
    thumbnail: true as boolean,
  })
  const grid = useMemo(
    () =>
      anyResolutionGrid(values.width, values.height, {
        tile: values.tile,
        maxTiles: Math.max(1, Math.round(values.maxTiles)),
        thumbnail: values.thumbnail,
      }),
    [values.width, values.height, values.tile, values.maxTiles, values.thumbnail],
  )
  const tokens = grid.views * values.perTile
  const aspect = values.width / values.height

  const buildImage = useCallback(
    (fig: Figure) => {
      const [rw, rh] = grid.resized
      const verticals = Array.from({ length: grid.cols + 1 }, (_, i) => ({
        x: [i * values.tile, i * values.tile],
        y: [0, rh],
        colour: t.tab1,
        dash: 'dashed' as const,
        ...(i === 0 ? { name: 'tiles after resizing' } : {}),
      }))
      const horizontals = Array.from({ length: grid.rows + 1 }, (_, j) => ({
        x: [0, rw],
        y: [j * values.tile, j * values.tile],
        colour: t.tab1,
        dash: 'dashed' as const,
      }))
      return cartesian(
        [
          lines([
            ...verticals,
            ...horizontals,
            {
              name: 'image',
              x: [0, values.width, values.width, 0, 0],
              y: [0, 0, values.height, values.height, 0],
              colour: t.tab0,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'width (pixels)', limits: [0, MAX_SIDE] },
          y: { label: 'height (pixels)', limits: [0, MAX_SIDE] },
        },
      )
    },
    [grid, values.width, values.height, values.tile, t],
  )

  const curve = useMemo(
    () =>
      LONG.map((s) => {
        const w = aspect >= 1 ? s : s * aspect
        const h = aspect >= 1 ? s / aspect : s
        return (
          anyResolutionGrid(w, h, {
            tile: values.tile,
            maxTiles: Math.max(1, Math.round(values.maxTiles)),
            thumbnail: values.thumbnail,
          }).views * values.perTile
        )
      }),
    [aspect, values.tile, values.maxTiles, values.thumbnail, values.perTile],
  )

  const buildTokens = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'tiled', x: LONG, y: curve, colour: t.tab1, step: 'end' },
            {
              name: 'resized to one tile',
              x: [LONG[0] ?? 112, LONG.at(-1) ?? MAX_SIDE],
              y: [values.perTile, values.perTile],
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'this image',
              x: [Math.max(values.width, values.height)],
              y: [tokens],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'long side at this aspect ratio (pixels)', limits: [0, MAX_SIDE] },
          y: { label: 'visual tokens', limits: [0, Math.max(...curve, tokens) * 1.08] },
        },
      ),
    [curve, tokens, values.width, values.height, values.perTile, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tiling an image into crops"
      caption="Left: the image (solid) and the tile grid it is resized to (dashed). Among the grids of at most the given number of tiles, the one whose aspect ratio is closest to the image's wins, and on a tie the larger grid wins when the image covers more than half of it (InternVL 1.5's rule). Each tile is encoded on its own, and a thumbnail of the whole image adds one more tile when there are several. Right: visual tokens against the image's long side at the same aspect ratio, against resizing the whole image to one tile. The defaults are the worked example in the text: 1344 × 672 pixels, 336-pixel tiles of 576 tokens. Drag the image's corner to change its size."
      controls={
        <>
          <NumberField
            label="width (pixels)"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={112}
            max={MAX_SIDE}
            step={16}
            integer
          />
          <NumberField
            label="height (pixels)"
            value={values.height}
            onChange={(v) => set({ height: v })}
            min={112}
            max={MAX_SIDE}
            step={16}
            integer
          />
          <NumberField
            label="tile side (pixels)"
            value={values.tile}
            onChange={(v) => set({ tile: v })}
            min={224}
            max={896}
            step={16}
            integer
            ladder={[336, 448]}
          />
          <NumberField
            label="most tiles"
            value={values.maxTiles}
            onChange={(v) => set({ maxTiles: v })}
            min={1}
            max={40}
            step={1}
            integer
            ladder={[6, 12, 40]}
          />
          <NumberField
            label="tokens per tile"
            value={values.perTile}
            onChange={(v) => set({ perTile: v })}
            min={16}
            max={1024}
            step={16}
            integer
            ladder={[144, 256, 576]}
          />
          <Toggle label="thumbnail" value={values.thumbnail} onChange={(v) => set({ thumbnail: v })} />
        </>
      }
      readouts={[
        { label: 'grid (columns × rows)', value: `${grid.cols} × ${grid.rows}` },
        { label: 'resized to', value: `${grid.resized[0]} × ${grid.resized[1]}` },
        { label: 'tiles encoded', value: String(grid.views) },
        { label: 'visual tokens', value: formatNumber(tokens) },
        {
          label: 'one tile instead: downscale',
          value: `${formatNumber(Number((Math.max(values.width, values.height) / values.tile).toFixed(2)))} ×`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildImage}
          overlay={
            <DraggablePoints
              points={[[values.width, values.height]]}
              constrain={chain(onGrid(16), inBox([112, MAX_SIDE], [112, MAX_SIDE]))}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ width: Math.round(p[0]), height: Math.round(p[1]) })
              }}
              colour={t.tab0}
              labels={['image corner']}
            />
          }
        />
        <ResponsiveChart aspect={1.25} build={buildTokens} />
      </div>
    </FigureFrame>
  )
}
