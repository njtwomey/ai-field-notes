import { useCallback, useMemo } from 'react'
import { cartesian, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitStudent, teacher, type Divergence } from '../_shared/distillation'

const VOCABULARY = 16
const TOKENS = Array.from({ length: VOCABULARY }, (_, k) => k)
const LEFT = TOKENS.map((k) => k - 0.2)
const RIGHT = TOKENS.map((k) => k + 0.2)

const DIVERGENCES: { value: Divergence; label: string }[] = [
  { value: 'forward', label: 'forward $\\mathrm{KL}(p \\,\\|\\, q)$' },
  { value: 'reverse', label: 'reverse $\\mathrm{KL}(q \\,\\|\\, p)$' },
  { value: 'js', label: 'Jensen–Shannon' },
]

export function ForwardReverseStudent() {
  const t = useTokens()
  const { values: state, set } = useParams({
    divergence: 'forward' as Divergence,
    first: 4,
    second: 11,
    weight: 0.6,
    width: 1.2,
  })
  const { divergence, first, second, weight, width } = state

  const p = useMemo(
    () => teacher({ vocabulary: VOCABULARY, modes: [first, second], width, weight }),
    [first, second, width, weight],
  )
  // Each fit is two parameters by L-BFGS from three starting means: fast enough to redo on every change.
  const fits = useMemo(() => {
    const starts = [first, (first + second) / 2, second]
    return {
      forward: fitStudent(p, 'forward', starts),
      reverse: fitStudent(p, 'reverse', starts),
      js: fitStudent(p, 'js', starts),
    }
  }, [p, first, second])
  const fit = fits[divergence]
  const colour = { forward: t.tab0, reverse: t.tab1, js: t.tab2 }[divergence]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([{ x: LEFT, height: p, width: 0.38, name: 'teacher $p$', colour: t.muted, opacity: 1 }]),
          columns([{ x: RIGHT, height: fit.q, width: 0.38, name: 'student $q$', colour, opacity: 1 }]),
        ],
        {
          figure: fig,
          x: { label: 'token', limits: [-0.5, VOCABULARY - 0.5], ticks: { interval: 1 } },
          y: { label: 'probability' },
        },
      ),
    [p, fit, colour, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which student each divergence prefers"
      caption="A teacher's next-token distribution $p$ over 16 tokens (grey) with two modes: two Gaussian bumps of a common width, a share $w$ of the mass in the first, plus a small floor. The student $q$ (coloured) can only be unimodal, $q_k \propto \exp(-(k - \mu)^2 / (2 s^2))$, and is the best such distribution under the chosen divergence, fitted over $\mu$ and $s$. Under the forward $\mathrm{KL}(p \,\|\, q)$, the divergence that supervised fine-tuning on teacher samples and token-level distillation minimise, the student spreads over both modes and puts mass on the tokens between them, which the teacher almost never emits. Under the reverse $\mathrm{KL}(q \,\|\, p)$, which on-policy distillation minimises, the student settles on the heavier mode and assigns almost nothing to the other: at the defaults its width is 1.24, close to the teacher's bump, against 4.34 under the forward KL. Jensen–Shannon lands near forward KL for these teachers. Set $w = 0.5$ and the reverse-KL student turns wide as well, because a student on one of two equal modes pays about $\log 2 \approx 0.69$ nats for the mode it ignores; at $w = 0.3$ it moves to the second mode. Move the modes together until they overlap and all three students agree."
      controls={
        <>
          <Choice
            label="divergence"
            value={divergence}
            options={DIVERGENCES}
            onChange={(v) => set({ divergence: v })}
          />
          <NumberField
            label="first mode"
            value={first}
            onChange={(v) => set({ first: v })}
            min={0}
            max={VOCABULARY - 1}
            integer
            ladder={[2, 4, 6]}
          />
          <NumberField
            label="second mode"
            value={second}
            onChange={(v) => set({ second: v })}
            min={0}
            max={VOCABULARY - 1}
            integer
            ladder={[9, 11, 13]}
          />
          <NumberField
            label="share $w$ of the first mode"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0.05}
            max={0.95}
            ladder={[0.3, 0.5, 0.6, 0.8]}
          />
          <NumberField
            label="mode width"
            value={width}
            onChange={(v) => set({ width: v })}
            min={0.3}
            max={4}
            ladder={[0.6, 1.2, 2]}
          />
        </>
      }
      readouts={[
        { label: 'student mean $\\mu$, width $s$', value: `${formatNumber(fit.mu)}, ${formatNumber(fit.width)}` },
        { label: 'forward $\\mathrm{KL}(p \\,\\|\\, q)$ (nats)', value: formatNumber(fit.forward) },
        { label: 'reverse $\\mathrm{KL}(q \\,\\|\\, p)$ (nats)', value: formatNumber(fit.reverse) },
        { label: 'Jensen–Shannon (nats)', value: formatNumber(fit.js) },
        {
          label: 'student mass on the first mode $\\pm 2$',
          value: formatNumber(fit.q.reduce((a, v, k) => a + (Math.abs(k - first) <= 2 ? v : 0), 0)),
        },
        {
          label: 'student mass on the second mode $\\pm 2$',
          value: formatNumber(fit.q.reduce((a, v, k) => a + (Math.abs(k - second) <= 2 ? v : 0), 0)),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
