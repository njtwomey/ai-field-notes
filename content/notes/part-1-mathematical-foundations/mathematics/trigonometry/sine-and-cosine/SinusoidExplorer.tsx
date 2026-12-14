import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grid, tags, TAU, wrapPositive, wrapSigned } from '../_shared/geometry'

const SPAN = 2 * TAU
const T = grid(0, SPAN, 481)
const REF = T.map(Math.sin)
const A_MAX = 2
const Y_VIEW: [number, number] = [-A_MAX - 0.2, A_MAX + 0.2]
const snap = (v: number, step: number) => Math.round(v / step) * step

/**
 * The sinusoid A sin(ωt + φ) against the reference sin t. Its first crest after t = 0 is draggable: height sets the
 * amplitude A and position sets the phase φ for the current angular frequency ω.
 */
export function SinusoidExplorer() {
  const { values, set } = useParams({ amp: 1.5, omega: 2, phi: 0.6 })
  const { amp, omega, phi } = values
  const tokens = useTokens()

  const wave = useMemo(() => T.map((t) => amp * Math.sin(omega * t + phi)), [amp, omega, phi])
  // The first crest at t ≥ 0 solves ωt + φ = π/2 + 2πk.
  const crest = wrapPositive(Math.PI / 2 - phi) / omega
  const period = TAU / omega
  const start = wrapPositive(-phi) / omega

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'sin t', x: T, y: REF, colour: tokens.muted, dash: 'dashed' },
            { name: 'A sin(ωt + φ)', x: T, y: wave, colour: tokens.tab0 },
            { x: [start, start], y: Y_VIEW, colour: tokens.muted, dash: 'dashed', width: 1 },
          ]),
          tags([[start, Y_VIEW[1] - 0.1]], ['cycle start'], tokens.muted),
          tags([[crest, amp]], ['crest'], tokens.fg),
        ],
        { figure: fig, x: { label: 't', limits: [0, SPAN] }, y: { label: 'y', limits: Y_VIEW } },
      ),
    [wave, start, crest, amp, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Amplitude, frequency and phase"
      caption="The blue curve is $y = A \sin(\omega t + \varphi)$; the dashed grey curve is the reference $\sin t$, with $A = 1$, $\omega = 1$ and $\varphi = 0$. Drag the first crest: its height is the amplitude $A$ and its position sets the phase $\varphi$. The angular frequency $\omega$ squeezes the curve horizontally, so one cycle lasts $T = 2\pi/\omega$. The phase moves the curve left by $\varphi/\omega$; the vertical line marks the start of the first full cycle after $t = 0$, where the argument $\omega t + \varphi$ is a multiple of $2\pi$."
      controls={
        <>
          <NumberField
            label="amplitude A"
            value={amp}
            onChange={(v) => set({ amp: v })}
            min={0.1}
            max={A_MAX}
            step={0.05}
          />
          <NumberField
            label="angular frequency ω (rad per unit t)"
            value={omega}
            onChange={(v) => set({ omega: v })}
            min={0.25}
            max={4}
            step={0.05}
          />
          <NumberField
            label="phase φ (rad)"
            value={phi}
            onChange={(v) => set({ phi: v })}
            min={-Math.PI}
            max={Math.PI}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'period T = 2π/ω', value: formatNumber(period) },
        { label: 'frequency f = ω/2π', value: formatNumber(omega / TAU) },
        { label: 'shift left φ/ω', value: formatNumber(phi / omega) },
        { label: 'first crest at t', value: formatNumber(crest) },
      ]}
    >
      <ResponsiveChart
        aspect={1.8}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={[[crest, amp]]}
            labels={['crest']}
            colour={tokens.tab1}
            onChange={(pts) => {
              const q = pts[0]
              if (q === undefined) return
              set({
                amp: Math.min(A_MAX, Math.max(0.1, snap(q[1], 0.05))),
                phi: snap(wrapSigned(Math.PI / 2 - omega * q[0]), 0.01),
              })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
