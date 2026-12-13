import { useMemo } from 'react'
import { DraggablePoints, FigureFrame, NumberField, inBox, useParams, useTokens } from 'omai-render/react'
import { ImagePanel, Panel, placement, rectPath, type Outline } from '../_shared/ImagePanel'
import { SCENE_H, SCENE_W, fitToShape, scene } from '../_shared/preprocess'

/** Common aspect ratios (width : height), for the field's suggestions and its display. */
const RATIOS: [number, number][] = [
  [9, 16],
  [3, 4],
  [1, 1],
  [4, 3],
  [3, 2],
  [16, 9],
  [2, 1],
]

const formatRatio = (v: number) => {
  const named = RATIOS.find(([w, h]) => Math.abs(w / h - v) < 0.006)
  return named ? `${named[0]}:${named[1]}` : v.toFixed(2)
}

const parseRatio = (text: string): number | null => {
  const m = /^\s*(\d+(?:\.\d+)?)\s*[:/x×]\s*(\d+(?:\.\d+)?)\s*$/.exec(text)
  if (m) return Number(m[2]) > 0 ? Number(m[1]) / Number(m[2]) : null
  const v = Number(text)
  return text.trim() !== '' && Number.isFinite(v) ? v : null
}

const percent = (v: number) => `${(100 * v).toFixed(1)}%`

/** A 16:9 scene brought to a target aspect ratio and size by squishing, centre cropping and letterboxing. */
export function FitToShape() {
  const t = useTokens()
  const { values, set } = useParams({ aspect: 1, size: 64, shift: 0 })
  const { aspect, size, shift } = values
  const source = scene()
  const fit = useMemo(() => fitToShape(aspect, size, shift), [aspect, size, shift])

  // The source sits in a square frame of its longer side; each output in a square frame of the target size.
  const srcFrame: [number, number] = [SCENE_W, SCENE_W]
  const src = placement(source, srcFrame)
  const { window: win } = fit
  const ww = win.x1 - win.x0
  const wh = win.y1 - win.y0
  const windowOutline: Outline[] = [
    { name: 'crop window', ...rectPath(win.x0, win.y0, win.x1, win.y1), colour: t.tab1, width: 2 },
  ]
  const centre = src.toChart((win.x0 + win.x1) / 2, (win.y0 + win.y1) / 2)
  const lo = src.toChart(ww / 2, wh / 2)
  const hi = src.toChart(SCENE_W - ww / 2, SCENE_H - wh / 2)
  const handle =
    fit.slack === 'none' ? undefined : (
      <DraggablePoints
        points={[centre]}
        colour={t.tab1}
        labels={['crop window centre']}
        constrain={inBox(
          [Math.min(lo[0], hi[0]), Math.max(lo[0], hi[0])],
          [Math.min(lo[1], hi[1]), Math.max(lo[1], hi[1])],
        )}
        onChange={(pts) => {
          const [x, y] = pts[0]
          const next =
            fit.slack === 'x' ? (2 * (x - lo[0])) / (hi[0] - lo[0]) - 1 : (2 * (y - lo[1])) / (hi[1] - lo[1]) - 1
          set({ shift: Math.max(-1, Math.min(1, Number.isFinite(next) ? next : 0)) })
        }}
      />
    )

  const outFrame: [number, number] = [size, size]
  const border: Outline[] = [
    { name: 'output border', ...rectPath(0, 0, fit.width, fit.height), colour: t.muted, width: 1 },
  ]
  const contentBox: Outline[] = [
    ...border,
    {
      name: 'scaled image',
      ...rectPath(fit.content.x0, fit.content.y0, fit.content.x1, fit.content.y1),
      colour: t.fg,
      width: 1.5,
      dashed: true,
    },
  ]
  const outLabel = `${fit.width} × ${fit.height}`
  const distortion =
    fit.elongated === 'none'
      ? 'none (same aspect ratio)'
      : `×${fit.distortion.toFixed(2)} (circles become ${fit.elongated} ellipses)`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three ways to fit an image to a target shape"
      caption={`A ${SCENE_W} × ${SCENE_H} (16:9) scene brought to a target shape three ways. Squishing resizes the two axes by different factors, so the round sun, ball, tree crown and wheels become ellipses. Centre cropping keeps a window of the target's aspect ratio (orange on the source) and resizes it, so the scene keeps its proportions but loses its edges; drag the window's handle to slide it off centre. Letterboxing scales the whole scene by one factor until it fits and fills the rest with grey (the dashed box marks the scaled scene). Change the target aspect ratio (type 4:3 or 1.33) and the target's longer side in pixels. At the opening square target of 64 × 64, squishing makes circles 1.78 times as tall as they are wide, cropping discards 43.75% of the scene, the ball and the cart included, while 43.75% of the letterboxed output is padding.`}
      controls={
        <>
          <NumberField
            label="target aspect ratio (width : height)"
            value={aspect}
            onChange={(v) => set({ aspect: v })}
            min={0.5}
            max={2.4}
            step={0.01}
            ladder={RATIOS.map(([w, h]) => w / h)}
            format={formatRatio}
            parse={parseRatio}
          />
          <NumberField
            label="target longer side"
            unit="px"
            value={size}
            onChange={(v) => set({ size: v })}
            min={16}
            max={192}
            integer
            ladder={[32, 64, 96, 128, 192]}
          />
        </>
      }
      readouts={[
        { label: 'output', value: `${outLabel} px` },
        { label: 'squish distortion', value: distortion },
        { label: 'cropped away', value: percent(fit.cropped) },
        { label: 'letterbox padding', value: percent(fit.padded) },
      ]}
    >
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Panel title={`Source, ${SCENE_W} × ${SCENE_H}`}>
          <ImagePanel
            picture={source}
            frame={srcFrame}
            outlines={windowOutline}
            overlay={handle}
            label="Source scene with the crop window and its draggable centre"
          />
        </Panel>
        <Panel title={`Squish, ${outLabel}`}>
          <ImagePanel
            picture={fit.squish}
            frame={outFrame}
            outlines={border}
            label="The scene resized to the target shape with no regard to aspect ratio"
          />
        </Panel>
        <Panel title={`Crop, ${outLabel}`}>
          <ImagePanel
            picture={fit.crop}
            frame={outFrame}
            outlines={border}
            label="The crop window resized to the target shape"
          />
        </Panel>
        <Panel title={`Letterbox, ${outLabel}`}>
          <ImagePanel
            picture={fit.letterbox}
            frame={outFrame}
            outlines={contentBox}
            label="The whole scene scaled to fit the target shape, padded with grey"
          />
        </Panel>
      </div>
    </FigureFrame>
  )
}
