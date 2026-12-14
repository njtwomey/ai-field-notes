import { useCallback, useMemo } from 'react'
import { cartesian, image, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice, Select } from 'omai-render/react'
import { COPIES, gallery, SIZE, type Operation } from '../_shared/augment'

type View = 'image' | 'mask'

const OPERATIONS: { value: Operation; label: string }[] = [
  { value: 'flip', label: 'horizontal flip' },
  { value: 'crop', label: 'padded crop (shift)' },
  { value: 'resized-crop', label: 'random resized crop' },
  { value: 'rotation', label: 'rotation' },
  { value: 'colour', label: 'colour jitter' },
  { value: 'cutout', label: 'cutout' },
  { value: 'randaugment', label: 'RandAugment' },
]

const COLUMNS = 5
const GAP = 1.1
const ROW = 1.32

/** Copies of one image under one augmentation, with the bounding boxes and mask carried along. */
export function AugmentationGallery() {
  const t = useTokens()
  const { values, set } = useParams({
    operation: 'rotation' as Operation,
    view: 'image' as View,
    padding: 6,
    minScale: 0.25,
    degrees: 30,
    strength: 0.5,
    hole: 12,
    count: 2,
    magnitude: 9,
    seed: 1,
  })
  const { operation, view } = values
  const { padding, minScale, degrees, strength, hole, count, magnitude, seed } = values
  const tiles = useMemo(
    () => gallery({ operation, padding, minScale, degrees, strength, hole, count, magnitude, seed }),
    [operation, padding, minScale, degrees, strength, hole, count, magnitude, seed],
  )

  const build = useCallback(
    (fig: Figure) => {
      const rows = Math.ceil(tiles.length / COLUMNS)
      const place = (i: number) => {
        const col = i % COLUMNS
        const row = Math.floor(i / COLUMNS)
        return { left: col * GAP, bottom: (rows - 1 - row) * ROW + 0.22 }
      }
      const pictures = tiles.map((tile, i) => {
        const { left, bottom } = place(i)
        const x: [number, number] = [left, left + 1]
        const y: [number, number] = [bottom, bottom + 1]
        return view === 'mask' ? image(tile.mask, { x, y, range: [0, 3] }) : image(tile.rgb, { x, y })
      })
      // Pixel (x, y), y downwards, sits at (left + x / SIZE, bottom + 1 − y / SIZE).
      const outlines = tiles.flatMap((tile, i) => {
        const { left, bottom } = place(i)
        return tile.boxes.map(([x0, y0, x1, y1], k) => {
          const X0 = left + x0 / SIZE
          const X1 = left + x1 / SIZE
          const Y0 = bottom + 1 - y0 / SIZE
          const Y1 = bottom + 1 - y1 / SIZE
          return {
            name: `box ${i}.${k}`,
            x: [X0, X1, X1, X0, X0],
            y: [Y0, Y0, Y1, Y1, Y0],
            colour: t.tab4,
            width: 1.5,
          }
        })
      })
      return cartesian(
        [
          ...pictures,
          ...(outlines.length > 0 ? [lines(outlines)] : []),
          points([
            {
              name: 'what was drawn',
              x: tiles.map((_, i) => place(i).left + 0.5),
              y: tiles.map((_, i) => place(i).bottom - 0.04),
              labels: tiles.map((tile) => tile.label),
              labelPosition: 'bottom',
              symbol: 'none',
              colour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { limits: [-0.05, COLUMNS * GAP - 0.05], show: false, splitLine: false },
          y: { limits: [-0.05, rows * ROW], show: false, splitLine: false },
        },
      )
    },
    [tiles, view, t],
  )

  const field = (() => {
    switch (operation) {
      case 'crop':
        return (
          <NumberField
            label="padding (pixels)"
            value={padding}
            onChange={(v) => set({ padding: v })}
            min={0}
            max={12}
            integer
          />
        )
      case 'resized-crop':
        return (
          <NumberField
            label="smallest area fraction"
            value={minScale}
            onChange={(v) => set({ minScale: v })}
            min={0.05}
            max={1}
            step={0.01}
            ladder={[0.08, 0.25, 0.5]}
          />
        )
      case 'rotation':
        return (
          <NumberField
            label="largest angle $\theta$ (degrees)"
            value={degrees}
            onChange={(v) => set({ degrees: v })}
            min={0}
            max={180}
            integer
            ladder={[10, 30, 90, 180]}
          />
        )
      case 'colour':
        return (
          <NumberField
            label="jitter strength $s$"
            value={strength}
            onChange={(v) => set({ strength: v })}
            min={0}
            max={1}
            step={0.05}
          />
        )
      case 'cutout':
        return (
          <NumberField
            label="hole side (pixels)"
            value={hole}
            onChange={(v) => set({ hole: v })}
            min={1}
            max={32}
            integer
          />
        )
      case 'randaugment':
        return (
          <>
            <NumberField
              label="operations $N$"
              value={count}
              onChange={(v) => set({ count: v })}
              min={1}
              max={4}
              integer
            />
            <NumberField
              label="magnitude $M$"
              value={magnitude}
              onChange={(v) => set({ magnitude: v })}
              min={0}
              max={30}
              integer
              ladder={[5, 9, 15, 28]}
            />
          </>
        )
      default:
        return null
    }
  })()

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One image, nine augmented copies"
      caption={`A ${SIZE} × ${SIZE} image of two shapes with their bounding boxes (pink), and ${COPIES} copies under one augmentation, each with its own random draw, written under it. Flips and padded crops move the boxes with the pixels; a padded crop fills the uncovered border with zeros. A random resized crop takes a window of random area and aspect ratio (its size and top-left corner are written under it) and stretches it to the full image. A rotation turns the image about its centre; each box becomes the smallest upright box around its turned corners, which is looser than the box of the turned shape. Colour jitter scales brightness, contrast and saturation by factors in $[1 - 0.8s, 1 + 0.8s]$ and turns the hue by up to $0.2s$ of a full turn; the label gives the brightness factor and the hue turn. Cutout writes a grey square at a uniform centre. RandAugment applies $N$ operations drawn uniformly from 14, all at magnitude $M$, where $M = 10$ is the largest setting AutoAugment used. The mask view shows the per-pixel classes, which geometric augmentations move by nearest-neighbour sampling so that every pixel keeps a valid class.`}
      controls={
        <>
          <Select
            width="auto"
            label="augmentation"
            value={operation}
            options={OPERATIONS}
            onChange={(v) => set({ operation: v as Operation })}
          />
          {field}
          <Choice
            label="show"
            value={view}
            options={[
              { value: 'image', label: 'image' },
              { value: 'mask', label: 'mask' },
            ]}
            onChange={(v) => set({ view: v as View })}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
    >
      <ResponsiveChart aspect={(COLUMNS * GAP) / (2 * ROW)} build={build} />
    </FigureFrame>
  )
}
