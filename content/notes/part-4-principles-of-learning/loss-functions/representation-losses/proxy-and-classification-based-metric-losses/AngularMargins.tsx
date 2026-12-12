import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { brentq } from 'omai-engine/numerics/roots'
import { linspace, toFlat } from 'omai-engine/tensor'

const toRad = (deg: number) => (deg * Math.PI) / 180
const toDeg = (rad: number) => (rad * 180) / Math.PI

/** The angle θ in [0, φ] where the target logit g(θ) equals the rival logit cos(φ − θ); null when it never wins. */
function boundary(g: (t: number) => number, phi: number): number | null {
  const h = (t: number) => g(t) - Math.cos(phi - t)
  if (h(0) < 0) return null
  if (h(phi) > 0) return phi
  return brentq(h, 0, phi).root
}

/** A range that only grows. */
function useHeldRange(fit: readonly [number, number]): [number, number] {
  const [held, setHeld] = useState<[number, number]>([fit[0], fit[1]])
  const next: [number, number] = [Math.min(held[0], fit[0]), Math.max(held[1], fit[1])]
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * Two classes whose weight vectors are φ apart. A feature in their plane at angle θ from class 1's weight is at angle
 * φ − θ from class 2's. Each curve is the class-1 logit (divided by the scale s) under one loss; where it crosses the
 * rival's logit is that loss's training decision boundary.
 */
export function AngularMargins() {
  const tk = useTokens()
  const [phiDeg, setPhiDeg] = useState(90)
  const [mCos, setMCos] = useState(0.35)
  const [mArc, setMArc] = useState(0.5)
  const r = useMemo(() => {
    const phi = toRad(phiDeg)
    const theta = toFlat(linspace(0, phi, 181))
    const deg = theta.map(toDeg)
    // cos(θ + m) stops decreasing once θ + m > π; the widget's ranges keep θ + m below π.
    const soft = (t: number) => Math.cos(t)
    const cosface = (t: number) => Math.cos(t) - mCos
    const arcface = (t: number) => Math.cos(t + mArc)
    const series = [
      { name: 'normalised softmax: cos θ', x: deg, y: theta.map(soft), colour: tk.tab0 },
      { name: 'CosFace: cos θ − m', x: deg, y: theta.map(cosface), colour: tk.tab1 },
      { name: 'ArcFace: cos(θ + m)', x: deg, y: theta.map(arcface), colour: tk.tab2 },
      {
        name: 'rival class: cos(φ − θ)',
        x: deg,
        y: theta.map((t) => Math.cos(phi - t)),
        colour: tk.fg,
        dash: 'dashed' as const,
      },
    ]
    const b = [boundary(soft, phi), boundary(cosface, phi), boundary(arcface, phi)].map((v) =>
      v === null ? 'none' : `${formatNumber(toDeg(v))}°`,
    )
    return { series, b }
  }, [phiDeg, mCos, mArc, tk])
  const xRange = useHeldRange([0, phiDeg])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(r.series)], {
        figure: fig,
        x: { label: "angle θ to class 1's weight (degrees)", limits: xRange },
        y: { label: 'logit / s', limits: [-1.2, 1] },
      }),
    [r, xRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where each margin puts the training decision boundary"
      caption="Two class weight vectors lie φ apart, and a feature lies between them at angle θ from class 1. Each coloured curve is class 1's logit divided by the scale s; the dashed curve is class 2's. During training, class 1 wins where its curve is above the dashed one. Normalised softmax splits the angle in half. ArcFace moves the boundary toward class 1 by exactly m/2 radians, whatever φ is; CosFace moves it by an amount that depends on φ. At test time both classes use plain cosine, so the training margin leaves a gap between the classes."
      controls={
        <>
          <NumberField
            label="angle between class weights φ (degrees)"
            value={phiDeg}
            onChange={setPhiDeg}
            min={30}
            max={120}
            step={5}
            format={(v) => v.toFixed(0)}
          />
          <NumberField
            label="CosFace margin m"
            value={mCos}
            onChange={setMCos}
            min={0}
            max={0.8}
            step={0.05}
            slider={false}
          />
          <NumberField label="ArcFace margin m (radians)" value={mArc} onChange={setMArc} min={0} max={1} step={0.05} />
        </>
      }
      readouts={[
        { label: 'softmax boundary θ', value: r.b[0] },
        { label: 'CosFace boundary θ', value: r.b[1] },
        { label: 'ArcFace boundary θ', value: r.b[2] },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
