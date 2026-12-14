import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Tex, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { B_CRIT, DISC_INNER, DISC_OUTER, discImage, rayTable } from './blackHole'

/**
 * No light is the page colour and the brightest light the strongest contrast with it: the sequential blues run from
 * pale to dark, so the dark theme takes them in reverse.
 */
const lightRamp = (tk: { readonly bg: string; readonly mode: 'light' | 'dark' }): string[] => [
  tk.bg,
  ...(tk.mode === 'dark' ? [...palette.sequential].reverse() : palette.sequential),
]

/** The image spans [−HALF, HALF] in impact-parameter units. */
const HALF = 24

const ring = (r: number) => {
  const a = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
  return { x: a.map((v) => r * Math.cos(v)), y: a.map((v) => r * Math.sin(v)) }
}
const SHADOW = ring(B_CRIT)

/**
 * A thin disc from r = 6 to r = 20 around a Schwarzschild black hole, seen by a distant observer. A table of u(φ) for
 * a few hundred impact parameters is integrated once; each pixel finds where its ray crosses the disc's plane by a
 * table lookup, so the inclination slider redraws at once.
 */
export function ThinDisc() {
  const tk = useTokens()
  const { values, set } = useParams({
    inclination: 80,
    secondary: true as boolean,
    doppler: false as boolean,
    root: false as boolean,
    pixels: 200,
  })
  const { inclination, secondary, doppler, root, pixels } = values

  const table = useMemo(() => rayTable(), [])
  const image = useMemo(() => {
    const t0 = performance.now()
    const value = discImage(table, inclination, pixels, HALF, { secondary, doppler })
    return { value, ms: performance.now() - t0 }
  }, [table, inclination, pixels, secondary, doppler])
  const shown = useMemo(
    () => (root ? image.value.z.map((row) => row.map((v) => Math.sqrt(v))) : image.value.z),
    [image.value, root],
  )
  const top = useMemo(() => Math.max(1e-9, ...shown.map((row) => Math.max(...row))), [shown])

  const v = image.value
  const raster = useMemo(
    () =>
      heatmap(shown, {
        x: v.x,
        y: v.y,
        smooth: 'cells',
        ramp: lightRamp(tk),
        range: [0, top],
        colourBar: false,
        label: root ? '√(I / peak I)' : 'I / peak I',
      }),
    [shown, v.x, v.y, top, root, tk],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          raster,
          lines([
            { name: 'shadow edge, $b = 3\\sqrt{3}$', x: SHADOW.x, y: SHADOW.y, colour: tk.muted, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'image $x = b \\cos\\psi$ (units of $M$)', limits: [-HALF, HALF] },
          y: { label: 'image $y = b \\sin\\psi$', limits: [-HALF, HALF] },
        },
      ),
    [raster, tk],
  )

  return (
    <FigureFrame
      readouts={[
        {
          label: 'smallest g (receding side)',
          value: Number.isFinite(v.gMin) ? formatNumber(v.gMin) : '–',
          group: 'frequency shift g = 1/(1 + z) on the disc',
        },
        {
          label: 'largest g (approaching side)',
          value: Number.isFinite(v.gMax) ? formatNumber(v.gMax) : '–',
          group: 'frequency shift g = 1/(1 + z) on the disc',
        },
        { label: 'on the primary image', value: String(v.primary), group: 'pixels' },
        { label: 'on the secondary image', value: String(v.secondary), group: 'pixels' },
        { label: 'table of u(φ), built once', value: `${table.ms.toFixed(0)} ms`, group: 'cost' },
        { label: 'this image', value: `${image.ms.toFixed(0)} ms`, group: 'cost' },
      ]}
      title="A black hole with a thin disc"
      width="fill"
      height="auto"
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="inclination (degrees)"
            value={inclination}
            onChange={(x) => set({ inclination: x })}
            min={0}
            max={89}
            step={1}
          />
          <NumberField
            label="pixels across"
            value={pixels}
            onChange={(x) => set({ pixels: x })}
            min={50}
            max={400}
            integer
            ladder={[100, 200, 300]}
          />
          <Toggle label="show the secondary image" value={secondary} onChange={(x) => set({ secondary: x })} />
          <Toggle
            label="Doppler beaming and gravitational redshift"
            value={doppler}
            onChange={(x) => set({ doppler: x })}
          />
          <Toggle label="square-root brightness scale" value={root} onChange={(x) => set({ root: x })} />
        </div>
      }
      caption={
        <>
          Units <Tex>{'G = c = M = 1'}</Tex>. A geometrically thin, opaque disc in the equatorial plane from{' '}
          <Tex>{`r = ${DISC_INNER}`}</Tex> (the innermost stable circular orbit) to <Tex>{`r = ${DISC_OUTER}`}</Tex>,
          rotating counter-clockwise seen from above, viewed by a distant observer at inclination <Tex>{'i'}</Tex>, the
          angle between the line of sight and the disc&apos;s axis (0° is face-on, 90° edge-on). Each pixel at impact
          parameter <Tex>{'b'}</Tex> and position angle <Tex>{'\\psi'}</Tex> is a ray that crosses the disc&apos;s plane
          at azimuths <Tex>{'\\varphi_0, \\varphi_0 + \\pi, \\ldots'}</Tex>; the first crossing that lands on the disc
          gives the pixel its light, the Page–Thorne flux at that radius: zero at <Tex>{'r = 6'}</Tex>, a peak at{' '}
          <Tex>{'r = 9.55'}</Tex>, and 35% of the peak at <Tex>{'r = 20'}</Tex>. The primary and secondary images of one
          radius have the same brightness until the frequency shift is on. Move the inclination towards 90°: the far
          side of the disc rises over the top of the shadow and its underside appears below it (the secondary image,
          light that passed under the hole). Switch on Doppler beaming and gravitational redshift to multiply each pixel
          by <Tex>{'g^4'}</Tex>, where <Tex>{'g = 1/(1 + z)'}</Tex> is Luminet&apos;s redshift factor for gas on
          circular Keplerian orbits: the side moving towards the observer (left) brightens and the receding side dims.
          The dashed grey circle is the shadow&apos;s edge, <Tex>{'b = 3\\sqrt{3}'}</Tex>. The colour scale runs
          linearly from the page colour (no light) to the strongest blue at the image&apos;s brightest pixel; the
          square-root scale lifts the dim receding side when the frequency shift is on.
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <div className="mx-auto w-full max-w-xl">
          <ResponsiveChart square build={build} />
        </div>
      </div>
    </FigureFrame>
  )
}
