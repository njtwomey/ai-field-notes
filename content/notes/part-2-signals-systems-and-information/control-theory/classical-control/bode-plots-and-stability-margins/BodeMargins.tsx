import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bode, feedbackStep, logspace } from '../../_shared/control'

const LOG_W: [number, number] = [-2, 2]
const W = logspace(LOG_W[0], LOG_W[1], 600)
const LW = W.map(Math.log10)
/** Open loop G(s) = 1 / (s(s+1)(0.2s+1)); the slider sets the gain K and the delay τ. */
const DEN = [0.2, 1.2, 1, 0]

/** First frequency (log10) at which `f` crosses `level` going downwards, by linear interpolation. */
function crossing(f: number[], level: number): number | null {
  for (let i = 1; i < f.length; i++) {
    if (f[i - 1] >= level && f[i] < level) {
      const a = (f[i - 1] - level) / (f[i - 1] - f[i])
      return LW[i - 1] + a * (LW[i] - LW[i - 1])
    }
  }
  return null
}
const at = (f: number[], lw: number) => {
  const i = Math.min(
    Math.max(
      1,
      LW.findIndex((v) => v >= lw),
    ),
    LW.length - 1,
  )
  const a = (lw - LW[i - 1]) / (LW[i] - LW[i - 1])
  return f[i - 1] + a * (f[i] - f[i - 1])
}

export function BodeMargins() {
  const tokens = useTokens()
  const { values, set } = useParams({ logK: 0, delay: 0 })
  const k = 10 ** values.logK

  const view = useMemo(() => {
    const tf = { num: [k], den: DEN, delay: values.delay }
    const { mag, phase } = bode(tf, W)
    const lc = crossing(mag, 0)
    const l180 = crossing(phase, -180)
    const pm = lc === null ? null : 180 + at(phase, lc)
    const gm = l180 === null ? null : -at(mag, l180)
    const step = feedbackStep(tf, 1, 30, 0.01)
    return { mag, phase, lc, l180, pm, gm, step }
  }, [k, values.delay])

  const stable = view.pm !== null && view.pm > 0 && (view.gm === null || view.gm > 0)
  const fmtW = (lw: number | null) => (lw === null ? '—' : `${formatNumber(10 ** lw)} rad/s`)

  const buildMag = useCallback(
    (fig: Figure) => {
      const guide = (name: string, lw: number | null, colour: string) =>
        lw === null ? [] : [{ name, x: [lw, lw], y: [-80, 60], colour, dash: 'dashed' as const }]
      return cartesian(
        [
          lines([
            { name: '$|L(i\\omega)|$ (dB)', x: LW, y: view.mag, colour: tokens.tab0 },
            { name: '0 dB', x: LOG_W, y: [0, 0], colour: tokens.muted },
            ...guide('gain crossover $\\omega_c$', view.lc, tokens.tab1),
            ...guide('phase crossover $\\omega_{180}$', view.l180, tokens.tab2),
            ...(view.l180 !== null && view.gm !== null
              ? [{ name: 'gain margin', x: [view.l180, view.l180], y: [-view.gm, 0], colour: tokens.fg, width: 3 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10} \\omega$', limits: LOG_W },
          y: { label: 'magnitude (dB)', limits: [-80, 60] },
        },
      )
    },
    [view, tokens],
  )
  const buildPhase = useCallback(
    (fig: Figure) => {
      const guide = (name: string, lw: number | null, colour: string) =>
        lw === null ? [] : [{ name, x: [lw, lw], y: [-360, -45], colour, dash: 'dashed' as const }]
      return cartesian(
        [
          lines([
            { name: '$\\angle L(i\\omega)$ (degrees)', x: LW, y: view.phase, colour: tokens.tab0 },
            { name: '−180°', x: LOG_W, y: [-180, -180], colour: tokens.muted },
            ...guide('gain crossover $\\omega_c$', view.lc, tokens.tab1),
            ...guide('phase crossover $\\omega_{180}$', view.l180, tokens.tab2),
            ...(view.lc !== null && view.pm !== null
              ? [
                  {
                    name: 'phase margin',
                    x: [view.lc, view.lc],
                    y: [-180, view.pm - 180],
                    colour: tokens.fg,
                    width: 3,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10} \\omega$', limits: LOG_W },
          y: { label: 'phase (degrees)', limits: [-360, -45] },
        },
      )
    },
    [view, tokens],
  )
  const buildStep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'reference', x: [0, 30], y: [1, 1], colour: tokens.muted },
            { name: 'closed-loop output', x: view.step.t, y: view.step.y, colour: tokens.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time $t$ (s)', limits: [0, 30] },
          y: { label: 'output $y$', limits: [-0.5, 2.5] },
        },
      ),
    [view, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gain and phase margins"
      caption="Bode plot of $L(s) = K e^{-s\tau} / (s(s+1)(0.2s+1))$ and the closed-loop step response. The gain margin (bar on the magnitude plot) is how far $|L|$ is below 0 dB where the phase reaches −180°. The phase margin (bar on the phase plot) is how far the phase is above −180° where $|L|$ crosses 0 dB. Raising $K$ lifts the magnitude curve without changing the phase, so the gain crossover moves right, towards the phase crossover, and both margins shrink; at $K = 6$ they vanish. A delay leaves the magnitude alone and subtracts $\omega\tau$ from the phase, eating phase margin. Smaller margins show up as more overshoot and ringing."
      controls={
        <>
          <NumberField
            label="gain $K$"
            value={k}
            onChange={(v) => set({ logK: Math.min(1.2, Math.max(-1, Math.log10(v))) })}
            min={0.1}
            max={10 ** 1.2}
            log
          />
          <NumberField
            label="delay $\tau$ (s)"
            value={values.delay}
            onChange={(v) => set({ delay: v })}
            min={0}
            max={1.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'gain crossover $\\omega_c$', value: fmtW(view.lc) },
        { label: 'phase margin', value: view.pm === null ? '—' : `${formatNumber(view.pm)}°` },
        { label: 'phase crossover $\\omega_{180}$', value: fmtW(view.l180) },
        { label: 'gain margin', value: view.gm === null ? '∞' : `${formatNumber(view.gm)} dB` },
        { label: 'closed loop', value: stable ? 'stable' : 'unstable' },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildMag} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildPhase} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildStep} />
      </div>
    </FigureFrame>
  )
}
