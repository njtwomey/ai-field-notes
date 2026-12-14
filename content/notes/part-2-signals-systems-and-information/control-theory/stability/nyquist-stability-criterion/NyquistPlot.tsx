import { useCallback, useMemo } from 'react'
import { cartesian, type FieldArrow, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { carg, freqResponse, logspace, polyAdd, roots, type TF } from '../../_shared/control'

type Loop = { label: string; tf: TF; openLoopRhpPoles: number; initial: number }

const LOOPS = {
  lag: { label: 'K / (s+1)³', tf: { num: [1], den: [1, 3, 3, 1] }, openLoopRhpPoles: 0, initial: Math.log10(4) },
  unstable: {
    label: 'K / ((s−1)(s+2))',
    tf: { num: [1], den: [1, 1, -2] },
    openLoopRhpPoles: 1,
    initial: Math.log10(1),
  },
} satisfies Record<string, Loop>
type LoopKey = keyof typeof LOOPS

// Frequencies for ω > 0; the curve for ω < 0 is its mirror image in the real axis.
const W = logspace(-3, 3, 1200)

const LOOP_OPTIONS = (Object.keys(LOOPS) as LoopKey[]).map((value) => ({ value, label: LOOPS[value].label }))
/** Half-decade suggestions for the gain. */
const GAIN_LADDER = [0.1, 0.3, 1, 3, 10, 30]

export function NyquistPlot() {
  // One log10 gain per loop, so switching loop restores that loop's own gain.
  const { values, set } = useParams({
    loop: 'lag' as LoopKey,
    lag: LOOPS.lag.initial,
    unstable: LOOPS.unstable.initial,
  })
  const tokens = useTokens()
  const key = values.loop
  const loop: Loop = LOOPS[key]
  const k = 10 ** values[key]
  const setLogK = (v: number) => set(key === 'lag' ? { lag: v } : { unstable: v })

  const view = useMemo(() => {
    const pos = freqResponse(loop.tf, W)
    const re = pos.map((z) => k * z.re)
    const im = pos.map((z) => k * z.im)
    // Winding of 1 + L around the origin as ω runs from −∞ to +∞ (the large semicircle maps to L = 0).
    const path = [...re.map((r, i) => [r, -im[i]]).reverse(), ...re.map((r, i) => [r, im[i]])]
    let turn = 0
    for (let i = 1; i < path.length; i++) {
      const a = carg({ re: 1 + path[i - 1][0], im: path[i - 1][1] })
      const b = carg({ re: 1 + path[i][0], im: path[i][1] })
      let d = b - a
      d -= 2 * Math.PI * Math.round(d / (2 * Math.PI))
      turn += d
    }
    const clockwise = Math.round(-turn / (2 * Math.PI))
    const closed = roots(
      polyAdd(
        loop.tf.den,
        loop.tf.num.map((c) => k * c),
      ),
    )
    const rhp = closed.filter((z) => z.re > 0).length
    // A square window holding the curve and the critical point.
    const xs = [...re, -1, 0]
    const ys = [...im, ...im.map((v) => -v), 0]
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2
    const cy = 0
    const half = 1.15 * Math.max((Math.max(...xs) - Math.min(...xs)) / 2, Math.max(...ys.map(Math.abs)), 0.6)
    // Arrows showing the direction of travel for increasing ω, on both halves.
    const arrows: FieldArrow[] = []
    for (const i of [Math.floor(W.length * 0.5), Math.floor(W.length * 0.58)]) {
      arrows.push({ from: [re[i], im[i]], to: [re[i + 8], im[i + 8]], magnitude: 1 })
      arrows.push({ from: [re[i + 8], -im[i + 8]], to: [re[i], -im[i]], magnitude: 1 })
    }
    return {
      re,
      im,
      arrows,
      clockwise,
      rhp,
      x: [cx - half, cx + half] as [number, number],
      y: [cy - half, cy + half] as [number, number],
    }
  }, [loop, k])

  const P = loop.openLoopRhpPoles

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'L(iω), ω > 0', x: view.re, y: view.im, colour: tokens.tab0 },
            { name: 'L(iω), ω < 0', x: view.re, y: view.im.map((v) => -v), colour: tokens.tab0, dash: 'dashed' },
          ]),
          points([{ name: 'critical point −1', x: [-1], y: [0], colour: tokens.fg }]),
          vectorField(view.arrows, { colour: tokens.fg, head: 10, width: 2 }),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'Re L', limits: view.x }, y: { label: 'Im L', limits: view.y } },
      ),
    [view, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Counting encirclements of $-1$"
      caption="The Nyquist plot of the loop transfer function $L(s) = K G(s)$: the image of the imaginary axis, solid for positive frequencies and dashed for negative ones (a mirror image). Arrows show increasing $\omega$. The closed loop has $Z = N + P$ poles in the right half-plane, where $N$ counts clockwise encirclements of $-1$ (ink point) and $P$ counts open-loop poles in the right half-plane. For $K/(s+1)^3$ the curve crosses the negative real axis at $-K/8$, so $K > 8$ gives two clockwise encirclements. For $K/((s-1)(s+2))$, which is unstable on its own, the loop needs one anticlockwise encirclement, which happens once $K > 2$."
      controls={
        <>
          <Select label="loop" value={key} options={LOOP_OPTIONS} onChange={(v) => set({ loop: v })} />
          <NumberField
            label="gain K"
            value={k}
            onChange={(v) => setLogK(Math.log10(v))}
            min={0.1}
            max={10 ** 1.5}
            log
            ladder={GAIN_LADDER}
          />
        </>
      }
      readouts={[
        { label: 'open-loop RHP poles P', value: P },
        { label: 'clockwise encirclements N', value: view.clockwise },
        { label: 'closed-loop RHP poles Z = N + P', value: view.clockwise + P },
        { label: 'check: roots of 1 + L in RHP', value: view.rhp },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
