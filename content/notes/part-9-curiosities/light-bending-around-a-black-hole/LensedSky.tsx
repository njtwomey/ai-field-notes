import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Tex,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { B_CRIT, checkerLight, imageRadius, lensedSky, R_OBS, starField, starLight, sweepTable } from './blackHole'

/**
 * No light is the page colour and the brightest light the strongest contrast with it: the sequential blues run from
 * pale to dark, so the dark theme takes them in reverse.
 */
const lightRamp = (tk: { readonly bg: string; readonly mode: 'light' | 'dark' }): string[] => [
  tk.bg,
  ...(tk.mode === 'dark' ? [...palette.sequential].reverse() : palette.sequential),
]

/** The image spans [−HALF, HALF] in both pixel coordinates (r_obs times the tangent of the angle from the view centre). */
const HALF = 25
/** The hole may be dragged within [−LIMIT, LIMIT]. */
const LIMIT = 18
const STARS = 2000

const ring = (cx: number, cy: number, r: number) => {
  const a = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
  return { x: a.map((v) => cx + r * Math.cos(v)), y: a.map((v) => cy + r * Math.sin(v)) }
}
const clamp = (v: number) => Math.min(LIMIT, Math.max(-LIMIT, v))

type Sky = 'stars' | 'checkerboard'
const SKIES: { value: Sky; label: string }[] = [
  { value: 'stars', label: 'stars' },
  { value: 'checkerboard', label: 'checkerboard' },
]

/**
 * A ray-traced view of the sky behind a black hole. One table of the azimuth Φ(b) that a ray sweeps from the observer
 * to infinity is built once; each pixel then needs one spline lookup, so dragging the hole redraws at once.
 */
export function LensedSky() {
  const tk = useTokens()
  const { values, set } = useParams({ hx: 9, hy: 5, sky: 'stars' as Sky, pixels: 200, seed: 1 })
  const { hx, hy, sky, pixels, seed } = values

  const table = useMemo(() => sweepTable(), [])
  const field = useMemo(() => starField(seed, STARS), [seed])
  const image = useMemo(() => {
    const t0 = performance.now()
    const light = sky === 'stars' ? (x: number, y: number, z: number) => starLight(field, x, y, z) : checkerLight
    const value = lensedSky(table, light, hx, hy, pixels, HALF)
    return { value, ms: performance.now() - t0 }
  }, [table, field, sky, hx, hy, pixels])
  const ringRadius = imageRadius(table.einsteinB)
  const shadowRadius = imageRadius(B_CRIT)
  const einstein = useMemo(() => ring(hx, hy, ringRadius), [hx, hy, ringRadius])
  const shadow = useMemo(() => ring(hx, hy, shadowRadius), [hx, hy, shadowRadius])

  const raster = useMemo(
    () =>
      heatmap(image.value.z, {
        x: image.value.x,
        y: image.value.y,
        smooth: 'cells',
        ramp: lightRamp(tk),
        range: [0, 1],
        colourBar: false,
        label: 'light',
      }),
    [image.value, tk],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          raster,
          lines([
            {
              name: 'Einstein ring of a star behind the hole',
              x: einstein.x,
              y: einstein.y,
              colour: tk.muted,
              dash: 'dashed',
            },
            { name: 'shadow edge', x: shadow.x, y: shadow.y, colour: tk.muted },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'image $x$ (units of $M$ at the hole)', limits: [-HALF, HALF] },
          y: { label: 'image $y$', limits: [-HALF, HALF] },
        },
      ),
    [raster, einstein, shadow, tk],
  )

  return (
    <FigureFrame
      readouts={[
        {
          label: (
            <>
              observer distance <Tex>{'r_{\\text{obs}}'}</Tex>
            </>
          ),
          value: formatNumber(R_OBS),
          group: 'geometry',
        },
        { label: 'hole to bright star, in the image', value: formatNumber(Math.hypot(hx, hy)), group: 'geometry' },
        {
          label: (
            <>
              Einstein ring radius (<Tex>{'b_E'}</Tex>)
            </>
          ),
          value: `${formatNumber(ringRadius)} (${formatNumber(table.einsteinB)})`,
          group: 'geometry',
        },
        {
          label: (
            <>
              shadow radius (<Tex>{'b_c'}</Tex>)
            </>
          ),
          value: `${formatNumber(shadowRadius)} (${formatNumber(B_CRIT)})`,
          group: 'geometry',
        },
        { label: 'table of Φ(b), built once', value: `${table.ms.toFixed(0)} ms`, group: 'cost' },
        { label: 'this image', value: `${image.ms.toFixed(0)} ms`, group: 'cost' },
      ]}
      title="The lensed sky"
      width="fill"
      height="auto"
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <Choice label="background" value={sky} options={SKIES} onChange={(v) => set({ sky: v })} />
          <NumberField
            label="pixels across"
            value={pixels}
            onChange={(v) => set({ pixels: v })}
            min={50}
            max={400}
            integer
            ladder={[100, 200, 300]}
          />
          <NumberField
            label="star field seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
          />
        </div>
      }
      caption={
        <>
          The view of an observer at <Tex>{'r_{\\text{obs}}'}</Tex> = {R_OBS} (units <Tex>{'G = c = M = 1'}</Tex>)
          looking at a black hole against a distant sky: a seeded star field with one bright star at the centre of the
          view, or a checkerboard of 4° squares. Image coordinates are <Tex>{'r_{\\text{obs}}'}</Tex> tan(angle from the
          view centre), so near the hole they read as impact parameters. Drag the blue handle to move the hole. Each
          pixel&apos;s ray is traced backwards: it stays in the plane through the hole and the pixel direction and
          sweeps the azimuth <Tex>{'\\Phi(b)'}</Tex> from a table built once with Dormand–Prince, then picks up the sky
          in the direction it leaves. The colour scale runs from the page colour (no light) to the strongest blue. The
          shadow inside the solid circle gets no light: its rays have <Tex>{'b < b_c'}</Tex> and end on the horizon.
          Drag the handle onto the bright star (the image centre) and its light spreads over the dashed circle, the
          Einstein ring. Every star also has a second image inside the ring, on the opposite side of the hole, and a
          thin ring of the whole sky hugs the shadow.
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <div className="mx-auto w-full max-w-xl">
          <ResponsiveChart
            square
            build={build}
            overlay={
              <DraggablePoints
                points={[[hx, hy]]}
                constrain={inBox([-LIMIT, LIMIT], [-LIMIT, LIMIT])}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ hx: clamp(p[0]), hy: clamp(p[1]) })
                }}
                colour={tk.tab0}
                labels={['black hole']}
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
