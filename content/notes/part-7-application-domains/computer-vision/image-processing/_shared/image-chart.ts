/**
 * Drawing helpers shared by the image-processing figures: a 64 × 64 image as a heat-map layer on pixel axes (row 0 at
 * the bottom, as the test image is laid out), with the site's sequential or diverging ramp.
 */
import palette from '@design/palette.json'
import { cartesian, heatmap, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import type { ColourMode } from 'omai-render/theme'
import { AXIS, SIZE } from './image'

/** Width over height of one image panel in a two-column row (about 320 px high at full width). */
export const IMAGE_ASPECT = 1.1

/** The site's diverging ramp in a colour mode. */
export const divergingRamp = (mode: ColourMode) => [
  ...palette.diverging.negative,
  palette.diverging.midpoint[mode],
  ...palette.diverging.positive,
]

/** An image as pixel cells: sequential, or diverging about 0 for signed values. */
export function imageLayer(
  z: readonly (readonly number[])[],
  options: { range: [number, number]; label: string; signed?: boolean; mode: ColourMode },
): Layer {
  return heatmap(z as number[][], {
    x: AXIS,
    y: AXIS,
    smooth: 'cells',
    ramp: options.signed ? divergingRamp(options.mode) : palette.sequential,
    range: options.range,
    ...(options.signed ? { centre: 0 } : {}),
    label: options.label,
  })
}

/** Layers on pixel axes: column across, row up. */
export function imageChart(fig: Figure, layers: readonly Layer[], title?: string) {
  return cartesian(layers, {
    figure: fig,
    ...(title ? { title } : {}),
    x: { label: 'column', limits: [-0.5, SIZE - 0.5] },
    y: { label: 'row', limits: [-0.5, SIZE - 0.5] },
  })
}
