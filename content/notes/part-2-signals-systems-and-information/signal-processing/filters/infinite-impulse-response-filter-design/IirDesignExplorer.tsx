import { useCallback, useMemo } from 'react'
import { cartesian, type Layer, lines, points } from 'omai-render/charts'
import { type Figure, niceRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { db, groupDelay, iirLowpass, response as freqz } from '../_shared/design'
import { linspace, toFlat } from 'omai-engine/tensor'

type Family = 'butter' | 'cheby1' | 'cheby2'
const FAMILIES: { value: Family; label: string }[] = [
  { value: 'butter', label: 'Butterworth' },
  { value: 'cheby1', label: 'Chebyshev I' },
  { value: 'cheby2', label: 'Chebyshev II' },
]
const CIRCLE = toFlat(linspace(0, 2 * Math.PI, 181))
const CIRCLE_X = CIRCLE.map(Math.cos)
const CIRCLE_Y = CIRCLE.map(Math.sin)

/**
 * Low-pass IIR designs from analog prototypes by the bilinear transform: magnitude, group delay and the pole–zero
 * plot, for a draggable cutoff.
 */
export function IirDesignExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ family: 'butter' as Family, order: 4, cutoff: 0.3, ripple: 1, stop: 40 })

  const r = useMemo(() => {
    const f = iirLowpass(values.family, values.order, values.cutoff * Math.PI, values.ripple, values.stop)
    const resp = freqz(f.b, f.a, 1024)
    const gd = groupDelay(f.b, f.a, resp.omega)
    const maxRadius = Math.max(...f.poles.map((p) => Math.hypot(p.re, p.im)))
    return {
      x: resp.omega.map((w) => w / Math.PI),
      mag: resp.magnitude.map((m) => db(m, -120)),
      gd,
      poles: f.poles,
      zeros: f.zeros,
      maxRadius,
      gd0: gd[0],
    }
  }, [values.family, values.order, values.cutoff, values.ripple, values.stop])

  const snap = (v: number) => Number((Math.round(v / 0.005) * 0.005).toFixed(3))

  const magnitude = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$|H|$ (dB)', x: r.x, y: r.mag, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: '$\\omega / \\pi$', limits: [0, 1] },
        y: { label: 'magnitude (dB)', limits: [-100, 5] },
      }),
    [r, tk],
  )
  // The delay axis fits the design (peaks run from 2 to over 600 samples across the controls); it only grows while
  // the cutoff is dragged and refits for another family or order.
  const peakDelay = Math.max(1, ...r.gd.filter(Number.isFinite))
  const delayRange = useHeldRange(niceRange([0, 1.1 * peakDelay]), `${values.family}/${values.order}`)
  const delay = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'group delay', x: r.x, y: r.gd, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: '$\\omega / \\pi$', limits: [0, 1] },
        y: { label: 'group delay (samples)', limits: delayRange },
      }),
    [r, delayRange, tk],
  )
  const poleZero = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        lines([{ name: 'unit circle', x: CIRCLE_X, y: CIRCLE_Y, colour: tk.muted, width: 1, opacity: 0.7 }]),
      ]
      if (r.poles.length > 0)
        layers.push(
          points([{ name: 'poles', x: r.poles.map((p) => p.re), y: r.poles.map((p) => p.im), colour: tk.tab0 }]),
        )
      if (r.zeros.length > 0)
        layers.push(
          points([{ name: 'zeros', x: r.zeros.map((z) => z.re), y: r.zeros.map((z) => z.im), colour: tk.tab1 }]),
        )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: '$\\mathrm{Re}\\, z$', limits: [-1.2, 1.2] },
        y: { label: '$\\mathrm{Im}\\, z$', limits: [-1.2, 1.2] },
      })
    },
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="IIR low-pass designs"
      caption="Butterworth, Chebyshev type I and type II low-pass filters, designed as analog prototypes and mapped to discrete time by the bilinear transform with pre-warping. Drag the cutoff. Butterworth is maximally flat; Chebyshev I trades passband ripple for a steeper edge; Chebyshev II keeps the passband flat and puts zeros on the unit circle in the stopband. Raising the order steepens the edge and pushes poles towards the unit circle, and the group delay peaks sharply near the band edge: IIR filters do not have linear phase."
      controls={
        <>
          <Select
            width="auto"
            label="family"
            value={values.family}
            options={FAMILIES}
            onChange={(v) => set({ family: v })}
          />
          <NumberField
            label="order $N$"
            value={values.order}
            onChange={(v) => set({ order: v })}
            min={1}
            max={10}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="cutoff $\omega_c$ ($\times\pi$)"
            value={values.cutoff}
            onChange={(v) => set({ cutoff: v })}
            min={0.05}
            max={0.9}
            step={0.005}
          />
          {values.family === 'cheby1' && (
            <NumberField
              label="passband ripple (dB)"
              value={values.ripple}
              onChange={(v) => set({ ripple: v })}
              min={0.1}
              max={3}
              step={0.1}
            />
          )}
          {values.family === 'cheby2' && (
            <NumberField
              label="stopband attenuation (dB)"
              value={values.stop}
              onChange={(v) => set({ stop: v })}
              min={20}
              max={80}
              step={5}
              integer
              format={(v) => `${v} dB`}
            />
          )}
        </>
      }
      readouts={[
        { label: 'largest pole radius', value: formatNumber(r.maxRadius) },
        { label: 'group delay at DC (samples)', value: formatNumber(r.gd0) },
        { label: 'multiplies per sample (direct form)', value: 2 * values.order + 1 },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[2fr_1fr]">
        <div className="flex min-w-0 flex-col gap-4">
          <ResponsiveChart
            aspect={720 / 240}
            narrowAspect={470 / 240}
            narrowBelow={560}
            build={magnitude}
            overlay={
              <DraggableLine
                colour={tk.tab2}
                axis="x"
                value={values.cutoff}
                onChange={(v) => set({ cutoff: snap(v) })}
                min={0.05}
                max={0.9}
                step={0.005}
                label="$\omega_c$"
              />
            }
          />
          <ResponsiveChart aspect={720 / 200} narrowAspect={470 / 200} narrowBelow={560} build={delay} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart square build={poleZero} />
        </div>
      </div>
    </FigureFrame>
  )
}
