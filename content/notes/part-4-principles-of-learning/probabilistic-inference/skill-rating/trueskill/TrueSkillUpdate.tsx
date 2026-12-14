import { useCallback, useMemo } from 'react'
import { Diagram } from '@/components/diagram/Diagram'
import { factor, link, variable } from '@/components/diagram/components'
import type { DiagramSpec } from '@/components/diagram/types'
import { MathText } from '@/components/content/MathText'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure'
import { normal } from 'omai-engine/dists'
import { TS_DEFAULTS, drawMargin, trueSkill1v1, type Outcome } from '../_shared/skill'
import { linspace, toFlat } from 'omai-engine/tensor'

const OUTCOMES: { value: Outcome; label: string }[] = [
  { value: 'win', label: 'A wins' },
  { value: 'draw', label: 'draw' },
  { value: 'loss', label: 'B wins' },
]

const density = (xs: number[], m: number, s: number) => toFlat(normal(m, s).prob(xs))

const SKILL_RANGE: [number, number] = [0, 50]
const SKILL_X = toFlat(linspace(SKILL_RANGE[0], SKILL_RANGE[1], 301))

const STEPS = [
  'Priors. Each skill is a Gaussian belief $\\Gauss(\\mu_i, \\sigma_i^2 + \\tau^2)$.',
  'Down to performances. Each performance message is the skill belief widened by $\\beta^2$.',
  'Down to the difference and back. $d = p_A - p_B$ is $\\Gauss(t, c^2)$; the outcome truncates it, and EP replaces the truncated density by the Gaussian with the same mean and variance.',
  'Up to the skills. The moment-matched message returns through the linear factors and updates both skills.',
]

/** Player frames each message step is held for; the last frame shows the updated skills. */
const HOLD = 60
const stepOf = (f: number) => Math.min(STEPS.length - 1, Math.floor(f / HOLD))

/** Which nodes of the 1v1 factor graph each step is about. */
const ACTIVE: string[][] = [
  ['sA', 'sB'],
  ['pA', 'pB'],
  ['d', 'out'],
  ['sA', 'sB'],
]

function graph(step: number): DiagramSpec {
  const on = new Set(ACTIVE[step])
  const v = (id: string, x: number, y: number, label: string) => variable(id, x, y, label, { highlight: on.has(id) })
  const e = (a: string, b: string) => link(a, b, false)
  return {
    unit: 38,
    nodes: [
      factor('fA', 0, 0, ''),
      factor('fB', 2, 0, ''),
      v('sA', 0, 1.1, '$s_A$'),
      v('sB', 2, 1.1, '$s_B$'),
      factor('gA', 0, 2.2, ''),
      factor('gB', 2, 2.2, ''),
      v('pA', 0, 3.3, '$p_A$'),
      v('pB', 2, 3.3, '$p_B$'),
      factor('h', 1, 4.4, ''),
      v('d', 1, 5.5, '$d$'),
      factor('out', 1, 6.6, '', 's'),
    ],
    edges: [
      e('fA', 'sA'),
      e('fB', 'sB'),
      e('sA', 'gA'),
      e('sB', 'gB'),
      e('gA', 'pA'),
      e('gB', 'pB'),
      e('pA', 'h'),
      e('pB', 'h'),
      e('h', 'd'),
      e('d', 'out'),
    ],
  }
}

export function TrueSkillUpdate() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    outcome: 'loss' as Outcome,
    pDraw: 0.1,
    muA: 30,
    sA: 4,
    muB: 22,
    sB: 6,
    beta: TS_DEFAULTS.beta,
  })

  const r = useMemo(() => {
    const eps = drawMargin(state.pDraw, state.beta)
    const u = trueSkill1v1({ mu: state.muA, sigma: state.sA }, { mu: state.muB, sigma: state.sB }, state.outcome, {
      beta: state.beta,
      tau: TS_DEFAULTS.tau,
      eps,
    })
    return { u, eps }
  }, [state.muA, state.sA, state.muB, state.sB, state.beta, state.pDraw, state.outcome])

  const { u, eps } = r
  // The stages are the same for every setting, so changing a belief keeps the current step.
  const playback = usePlayback((STEPS.length - 1) * HOLD + 1, { fps: 60 })
  const k = stepOf(playback.frame)
  const sdA = Math.sqrt(u.var1)
  const sdB = Math.sqrt(u.var2)

  const skillCurves = useMemo<Curve[]>(() => {
    const curve = (name: string, m: number, s: number, colour: string, dashed = false): Curve => ({
      name,
      x: SKILL_X,
      y: density(SKILL_X, m, s),
      colour,
      dash: dashed ? 'dashed' : 'solid',
    })
    const out: Curve[] = []
    const prior = k === 3
    out.push(curve(prior ? 'A prior' : 'A skill', state.muA, sdA, tk.tab0, prior))
    out.push(curve(prior ? 'B prior' : 'B skill', state.muB, sdB, tk.tab1, prior))
    if (k === 1 || k === 2) {
      out.push(curve('A performance', state.muA, Math.sqrt(u.var1 + state.beta ** 2), tk.tab0, true))
      out.push(curve('B performance', state.muB, Math.sqrt(u.var2 + state.beta ** 2), tk.tab1, true))
    }
    if (k === 3) {
      out.push(curve('A posterior', u.p1.mu, u.p1.sigma, tk.tab0))
      out.push(curve('B posterior', u.p2.mu, u.p2.sigma, tk.tab1))
    }
    return out
  }, [k, state.muA, state.muB, sdA, sdB, u, state.beta, tk])

  const diff = useMemo(() => {
    const lo = u.t - 4 * u.c
    const hi = u.t + 4 * u.c
    const xs = toFlat(linspace(lo, hi, 401))
    const inside = (d: number) =>
      state.outcome === 'win' ? d > eps : state.outcome === 'loss' ? d < -eps : Math.abs(d) <= eps
    const prior = density(xs, u.t, u.c)
    const truncated = xs.map((d, i) => (inside(d) ? prior[i] / u.pOutcome : 0))
    const matched = density(xs, u.dMean, Math.sqrt(u.dVar))
    const top = Math.max(...truncated, ...matched)
    // Grey markers at 0 and, for a positive draw margin, at ±ε.
    const marks = eps > 0 ? [-eps, eps, 0] : [0]
    return {
      xs,
      prior,
      truncated,
      matched,
      marks: { x: marks.flatMap((m) => [m, m, NaN]), y: marks.flatMap(() => [0, top, NaN]) },
      range: [lo, hi] as [number, number],
    }
  }, [u, eps, state.outcome])

  const spec = useMemo(() => graph(k), [k])

  const yTop = useHeldRange(zeroRange(skillCurves.flatMap((c) => c.y as number[])))
  const yDiff = useHeldRange(zeroRange([...diff.prior, ...diff.truncated, ...diff.matched]))

  const buildSkills = useCallback(
    (fig: Figure) =>
      cartesian([lines(skillCurves)], {
        figure: fig,
        x: { label: 'skill', limits: SKILL_RANGE },
        y: { label: 'density', limits: yTop },
      }),
    [skillCurves, yTop],
  )

  const buildDiff = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'prior of $d$', x: diff.xs, y: diff.prior, colour: tk.muted, width: 1, dash: 'dashed' },
            { name: 'truncated by the outcome', x: diff.xs, y: diff.truncated, colour: tk.tab2, area: true },
            { name: 'moment-matched Gaussian', x: diff.xs, y: diff.matched, colour: tk.fg, width: 2 },
            { ...diff.marks, colour: tk.muted, width: 1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'performance difference d', limits: diff.range },
          y: { label: 'density', limits: yDiff },
        },
      ),
    [diff, yDiff, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One TrueSkill update, message by message"
      playback={playback}
      caption="Set the two skill beliefs and the outcome, then play or step through the messages. From message step 2, the lower chart shows the performance difference $d = p_A - p_B$: its Gaussian prior (grey dashed), the part the outcome allows (shaded green, between the grey lines at $\pm\varepsilon$ for a draw), and the Gaussian with the same mean and variance (ink). An unexpected result gives a large $v$, so large shifts in both means; the player with the larger $\sigma$ moves further."
      controls={
        <>
          <Choice label="outcome" value={state.outcome} options={OUTCOMES} onChange={(v) => set({ outcome: v })} />
          <NumberField
            label="draw probability (sets $\varepsilon$)"
            value={state.pDraw}
            onChange={(v) => set({ pDraw: v })}
            min={0}
            max={0.6}
            step={0.01}
          />
          <NumberField
            label="$\mu$ of A"
            value={state.muA}
            onChange={(v) => set({ muA: v })}
            min={5}
            max={45}
            step={0.5}
          />
          <NumberField
            label="$\sigma$ of A"
            value={state.sA}
            onChange={(v) => set({ sA: v })}
            min={0.5}
            max={12}
            step={0.1}
          />
          <NumberField
            label="$\mu$ of B"
            value={state.muB}
            onChange={(v) => set({ muB: v })}
            min={5}
            max={45}
            step={0.5}
          />
          <NumberField
            label="$\sigma$ of B"
            value={state.sB}
            onChange={(v) => set({ sB: v })}
            min={0.5}
            max={12}
            step={0.1}
          />
          <NumberField
            label="performance noise $\beta$"
            value={state.beta}
            onChange={(v) => set({ beta: v })}
            min={0.5}
            max={12}
            step={0.05}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `message step ${stepOf(f)} of ${STEPS.length - 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: '$P$(outcome)', value: formatNumber(u.pOutcome) },
        { label: '$t$', value: formatNumber(u.t) },
        { label: '$c$', value: formatNumber(u.c) },
        { label: '$\\varepsilon$', value: formatNumber(eps) },
        { label: '$v$', value: formatNumber(u.v) },
        { label: '$w$', value: formatNumber(u.w) },
        { label: 'A: $\\mu, \\sigma$', value: `${formatNumber(u.p1.mu)}, ${formatNumber(u.p1.sigma)}` },
        { label: 'B: $\\mu, \\sigma$', value: `${formatNumber(u.p2.mu)}, ${formatNumber(u.p2.sigma)}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[120px_1fr]">
        <div className="mx-auto w-28 md:w-full">
          <Diagram spec={spec} ariaLabel="Two-player TrueSkill factor graph with the current step highlighted" />
        </div>
        <div className="min-w-0 space-y-2">
          <p className="min-h-10 text-xs text-muted-foreground">
            <MathText text={STEPS[k]} />
          </p>
          <ResponsiveChart aspect={600 / 240} build={buildSkills} />
          {k >= 2 && <ResponsiveChart aspect={600 / 200} build={buildDiff} />}
        </div>
      </div>
    </FigureFrame>
  )
}
