import { useCallback, useMemo } from 'react'
import { DraggablePoints, FigureFrame, NumberField, onSegment, useParams, useTokens } from 'omai-render/react'
import { ImagePanel, placement, rectPath, rgbOf, type Outline } from '../_shared/ImagePanel'
import { TISSUE_H, TISSUE_W, tiling, tissue } from '../_shared/preprocess'

const P_MIN = 32
const P_MAX = 160
/** The frame leaves room for tiles that run past the image (at most 126 pixels for tiles up to 160). */
const FRAME: [number, number] = [TISSUE_W + 128, TISSUE_H + 128]
const AT: [number, number] = [0, 0]

const percent = (v: number) => `${(100 * v).toFixed(1)}%`

/** Square tiles with overlap over a large image: where the seams fall, what is covered twice, and what it costs. */
export function TilingOverlap() {
  const t = useTokens()
  const { values, set } = useParams({ p: 96, o: 16 })
  const { p, o } = values
  const { picture, cells } = tissue()
  const g = useMemo(() => tiling(p, o), [p, o])

  const twice = useMemo(() => [...rgbOf(t.tab3), 0.4] as const, [t.tab3])
  const four = useMemo(() => [...rgbOf(t.tab7), 0.5] as const, [t.tab7])
  const coverage = g.coverage
  const tint = useCallback(
    (i: number) => (coverage[i] >= 4 ? four : coverage[i] >= 2 ? twice : undefined),
    [coverage, twice, four],
  )

  const outlines = useMemo<Outline[]>(() => {
    const tiles = g.ys.flatMap((y) =>
      g.xs.map((x) => ({ name: `tile ${x},${y}`, ...rectPath(x, y, x + p, y + p), colour: t.tab0, width: 1.5 })),
    )
    return [{ name: 'image border', ...rectPath(0, 0, TISSUE_W, TISSUE_H), colour: t.muted, width: 1 }, ...tiles]
  }, [g, p, t.tab0, t.muted])
  const marks = useMemo(
    () => [
      {
        name: 'cells no tile holds whole',
        x: g.cut.map((i) => cells[i].x + 0.5),
        y: g.cut.map((i) => cells[i].y + 0.5),
        colour: t.fg,
        symbol: 'diamond' as const,
      },
    ],
    [g, cells, t.fg],
  )

  // Handles: the first tile's bottom-right corner sets the tile size; the second tile's top-left corner sets the overlap.
  const { toChart } = placement(picture, FRAME, AT)
  const handles = [toChart(p, p), toChart(p - o, 0)]
  const sizeTrack = onSegment(toChart(P_MIN, P_MIN), toChart(P_MAX, P_MAX))
  const overlapTrack = onSegment(toChart(p / 2, 0), toChart(p, 0))
  const overlay = (
    <DraggablePoints
      points={handles}
      colour={(i) => (i === 0 ? t.tab0 : t.tab1)}
      labels={['first tile corner (tile size)', 'second tile edge (overlap)']}
      constrainEach={(i) => (i === 0 ? sizeTrack : overlapTrack)}
      onChange={(pts) => {
        const nextP = Math.round(pts[0][0] - AT[0])
        if (nextP !== p) {
          const size = Math.max(P_MIN, Math.min(P_MAX, nextP))
          set({ p: size, o: Math.min(o, Math.floor(size / 2)) })
          return
        }
        const nextO = Math.round(p - (pts[1][0] - AT[0]))
        if (nextO !== o) set({ o: Math.max(0, Math.min(Math.floor(p / 2), nextO)) })
      }}
    />
  )

  const stride = p - o
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tiling a large image with overlap"
      caption={`A ${TISSUE_W} × ${TISSUE_H} stand-in for a whole-slide image with ${cells.length} cells, cut into square tiles of side $p$ (blue outlines) at a stride of $p - o$, so neighbouring tiles share a band $o$ pixels wide. Amber pixels fall in two tiles and red pixels in four; tiles that run past the right or bottom edge are padded. Ink diamonds mark cells that no single tile holds whole, which a detector would see only in pieces. Drag the blue handle (the first tile's corner) to change the tile size and the orange handle (the second tile's left edge) to change the overlap, or type them. At the opening $p = 96$ and $o = 16$, 15 tiles replace the 12 needed without overlap (25% more compute), 27.1% of the image is covered more than once, and every cell lies whole in some tile; with no overlap 11 cells are cut.`}
      controls={
        <>
          <NumberField
            label="tile size $p$"
            unit="px"
            value={p}
            onChange={(v) => set({ p: v, o: Math.min(o, Math.floor(v / 2)) })}
            min={P_MIN}
            max={P_MAX}
            integer
            ladder={[32, 64, 96, 128, 160]}
          />
          <NumberField
            label="overlap $o$"
            unit="px"
            value={o}
            onChange={(v) => set({ o: v })}
            min={0}
            max={Math.floor(p / 2)}
            integer
          />
        </>
      }
      readouts={[
        { label: 'stride', value: `${stride} px` },
        { label: 'tiles', value: `${g.xs.length} × ${g.ys.length} = ${g.tiles}` },
        { label: 'covered more than once', value: percent(g.redundant) },
        {
          label: 'extra compute vs no overlap',
          value: `${g.extra >= 0 ? '+' : ''}${(100 * g.extra).toFixed(0)}% (${g.tilesWithoutOverlap} tiles)`,
        },
        { label: 'padding in processed pixels', value: percent(g.padding) },
        { label: 'cells cut in every tile', value: `${g.cut.length} of ${cells.length}` },
      ]}
    >
      <ImagePanel
        picture={picture}
        frame={FRAME}
        at={AT}
        tint={tint}
        outlines={outlines}
        marks={marks}
        overlay={overlay}
        label="Tissue image with the tile grid, double-covered bands and cut cells"
      />
    </FigureFrame>
  )
}
