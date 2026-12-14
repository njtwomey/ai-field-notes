import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, contours, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { expectedReward, klEllipse, policyKl, policyOf, trpoTrace, type Vec2 } from '../_shared/softmax-bandit'

/** Rewards of the three arms; the third arm's logit is fixed at 0. */
const REWARDS = [1, 0, 0.5]
const LIM = 3
const AXIS = toFlat(linspace(-LIM, LIM, 41))
const KEEP = inBox([-2.5, 2.5], [-2.5, 2.5])
const fmt = (v: Vec2) => `(${formatNumber(v[0])}, ${formatNumber(v[1])})`

/**
 * One TRPO update on a three-armed bandit with a softmax policy over two logits: the surrogate's contours, the exact KL
 * trust region and its quadratic approximation, the conjugate-gradient iterates, the full step and the line search.
 */
export function TrpoUpdate() {
  const t = useTokens()
  const { values, set } = useParams({ t1: -1.5, t2: 1, delta: 0.3 })
  const { t1, t2, delta } = values
  const old: Vec2 = useMemo(() => [t1, t2], [t1, t2])

  // The expected reward over the parameter plane (rows are θ₂, columns θ₁); the surrogate is this minus J(θ_old).
  const reward = useMemo(() => AXIS.map((y) => AXIS.map((x) => expectedReward([x, y], REWARDS))), [])
  const kl = useMemo(() => AXIS.map((y) => AXIS.map((x) => policyKl(old, [x, y]))), [old])
  const trace = useMemo(() => trpoTrace(old, REWARDS, delta), [old, delta])
  const ellipse = useMemo(() => klEllipse(old, trace.fisher, delta), [old, trace, delta])

  const playback = usePlayback(trace.frames.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const at = Math.min(playback.frame, trace.frames.length - 1)
  const frame = trace.frames[at]
  const shown = trace.frames.slice(0, at + 1)
  const cg = shown.filter((f, i) => i > 0 && i <= 2 && f.point)
  const trials = shown.filter((f) => f.accepted !== undefined && f.point)
  const rejected = trials.filter((f) => !f.accepted)
  const accepted = trials.filter((f) => f.accepted)
  const xy = (fs: typeof shown) => ({ x: fs.map((f) => f.point?.[0] ?? 0), y: fs.map((f) => f.point?.[1] ?? 0) })

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          contours(reward, { x: AXIS, y: AXIS, levels: [0.2, 0.4, 0.6, 0.8, 0.9], colour: t.muted, width: 1 }),
          contours(kl, { x: AXIS, y: AXIS, levels: [delta], colour: t.tab2, width: 2, labels: false }),
          lines([
            { name: 'quadratic $\\mathrm{KL} = \\delta$', x: ellipse.x, y: ellipse.y, colour: t.tab2, dash: 'dashed' },
          ]),
          ...cg.map((f, i) =>
            lines([
              {
                name: i === 0 ? 'CG iteration 1 (gradient)' : 'CG iteration 2 (natural gradient)',
                x: [old[0], f.point?.[0] ?? old[0]],
                y: [old[1], f.point?.[1] ?? old[1]],
                colour: i === 0 ? t.tab1 : t.tab0,
                width: 2,
              },
            ]),
          ),
          ...(rejected.length
            ? [points([{ name: 'rejected trial', ...xy(rejected), colour: t.tab7, symbol: 'triangle', size: 11 }])]
            : []),
          ...(accepted.length
            ? [points([{ name: 'accepted step', ...xy(accepted), colour: t.fg, symbol: 'diamond', size: 13 }])]
            : []),
          points([{ name: '$\\theta_{\\mathrm{old}}$', x: [old[0]], y: [old[1]], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$\\theta_1$ (logit of arm 1)', limits: [-LIM, LIM] },
          y: { label: '$\\theta_2$ (logit of arm 2)', limits: [-LIM, LIM] },
        },
      ),
    [reward, kl, delta, ellipse, cg, rejected, accepted, old, t],
  )

  const p = policyOf(old)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One TRPO update on a three-armed bandit"
      caption="A softmax policy over three arms paying 1, 0 and 0.5, with logits $(\theta_1, \theta_2, 0)$. Grey lines are contours of the expected reward, so the surrogate rises towards the bottom right. The solid green curve is the exact trust region $\mathrm{KL}(\pi_{\mathrm{old}} \| \pi_\theta) = \delta$ and the dashed green ellipse its quadratic approximation $\frac{1}{2} \Delta^\top F \Delta = \delta$. Drag the old policy $\theta_{\mathrm{old}}$ and step through the update: conjugate gradients first return the gradient direction (orange), then the natural gradient $F^{-1} g$ (blue), scaled to the ellipse; the line search shrinks that step by 0.8 until the exact KL is within $\delta$ and the surrogate improves. Far from the uniform policy, or with a large $\delta$, the ellipse misjudges the exact region and the full step is rejected."
      playback={playback}
      controls={
        <>
          <NumberField
            label="trust-region radius $\delta$"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0.01}
            max={1}
            log
            ladder={[0.01, 0.05, 0.1, 0.3, 0.5, 1]}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => trace.frames[Math.min(f, trace.frames.length - 1)].label} />
          </div>
        </>
      }
      readouts={[
        { label: '$\\pi_{\\mathrm{old}}$', value: p.map((v) => formatNumber(v)).join(', ') },
        { label: 'gradient $g$', value: fmt(trace.gradient) },
        {
          label: 'natural direction $F^{-1} g$, scale $\\beta$',
          value: `${fmt(trace.direction)}, ${formatNumber(trace.stepSize)}`,
        },
        { label: 'exact KL at this point', value: frame.kl === undefined ? '–' : formatNumber(frame.kl) },
        {
          label: 'surrogate gain at this point',
          value: frame.improvement === undefined ? '–' : formatNumber(frame.improvement),
        },
        { label: 'accepted share of the step', value: formatNumber(trace.fraction) },
      ]}
    >
      <ResponsiveChart
        square
        build={build}
        overlay={
          <DraggablePoints
            points={[old]}
            labels={['θ_old']}
            colour={t.tab3}
            constrain={KEEP}
            onChange={(pts) => {
              const q = pts[0]
              if (q) set({ t1: Number(q[0].toFixed(2)), t2: Number(q[1].toFixed(2)) })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
