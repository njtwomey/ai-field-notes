import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { learnerColour, regretChart, regretRange, roundsOf, useLastResult } from '../_shared/figure'
import type { OgdInput, OgdResult } from './ogd.stage'

/** Diameter of the unit disc and the gradient bound of distance losses. */
const D = 2
const G = 1

type Scenario = 'one' | 'switching'

const SCENARIOS: { value: Scenario; label: string }[] = [
  { value: 'one', label: 'one cloud' },
  { value: 'switching', label: 'cloud moves halfway' },
]

const CIRCLE = Array.from({ length: 121 }, (_, k) => (2 * Math.PI * k) / 120)
const BOX: [number, number] = [-0.6, 0.6]
/** Player frames for any number of rounds; a short run is interpolated between rounds. */
const FRAMES = 240
const snap = (v: number) => Math.round(Math.min(BOX[1], Math.max(BOX[0], v)) * 20) / 20

/**
 * Online gradient descent on the distance losses f_t(w) = |w - z_t| over the unit disc: the plays of a constant step
 * and of the anytime steps 2 / sqrt(t), and their regret against the geometric median of the targets, beside the
 * bounds D^2 / (2 eta) + eta G^2 t / 2 and (3/2) D G sqrt(t).
 */
export function OgdRegret() {
  const t = useTokens()
  const { values, set } = useParams({
    eta: 0.06,
    rounds: 500,
    scenario: 'one' as Scenario,
    ax: 0.4,
    ay: 0.2,
    bx: -0.4,
    by: -0.3,
    seed: 1,
  })
  const { eta, rounds, scenario, ax, ay, bx, by, seed } = values
  const centres = useMemo(
    (): [number, number][] =>
      scenario === 'one'
        ? [[ax, ay]]
        : [
            [ax, ay],
            [bx, by],
          ],
    [scenario, ax, ay, bx, by],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, OgdResult>({
        name: 'running',
        module: 'online-gradient-descent/ogd',
        fn: 'ogdStudy',
        input: (): OgdInput => ({ eta, anytimeScale: D / G, rounds, centres, spread: 0.3, seed }),
      }),
    ],
    [eta, rounds, centres, seed],
  )
  const job = useJob<OgdResult>({ stages, inputs: [stages] })
  const run = useLastResult<OgdResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'

  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new run opens at round 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const total = run?.constantRegret.length ?? rounds
  const roundAt = (f: number) => (f / (FRAMES - 1)) * total
  const u = roundAt(playback.frame)
  const k = Math.min(Math.floor(u), total)

  /** Plays up to round k, then a head interpolated to the fractional round u. */
  const shown = useMemo(() => {
    const upTo = (plays: readonly number[][]) => {
      if (plays.length === 0) return { x: [] as number[], y: [] as number[] }
      const a = Math.min(k, plays.length - 1)
      const b = Math.min(a + 1, plays.length - 1)
      const s = u - a
      const pa = plays[a] ?? [0, 0]
      const pb = plays[b] ?? [0, 0]
      const head = [(pa[0] ?? 0) + s * ((pb[0] ?? 0) - (pa[0] ?? 0)), (pa[1] ?? 0) + s * ((pb[1] ?? 0) - (pa[1] ?? 0))]
      const path = [...plays.slice(0, a + 1), head]
      return { x: path.map((p) => p[0] ?? 0), y: path.map((p) => p[1] ?? 0) }
    }
    return run
      ? {
          constant: upTo(run.constantPlays),
          anytime: upTo(run.anytimePlays),
          targets: run.targets.slice(0, k),
        }
      : null
  }, [run, k, u])

  const bounds = useMemo(() => {
    const ts = roundsOf(run?.constantRegret.length ?? 0)
    return {
      constant: ts.map((k) => (D * D) / (2 * eta) + (eta * G * G * k) / 2),
      anytime: ts.map((k) => 1.5 * D * G * Math.sqrt(k)),
    }
  }, [run, eta])

  const yLimits = useHeldRange(
    // The dashed bounds are drawn too, so the range holds them (the constant-step bound starts at D²/(2η)).
    regretRange(run ? [run.constantRegret, run.anytimeRegret, bounds.constant, bounds.anytime] : []),
    `${rounds}-${scenario}-${seed}`,
  )

  const buildDisc = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unit disc', x: CIRCLE.map(Math.cos), y: CIRCLE.map(Math.sin), colour: t.muted, width: 1 },
            ...(run
              ? [
                  {
                    name: 'anytime steps, whole run',
                    x: run.anytimePlays.map((p) => p[0] ?? 0),
                    y: run.anytimePlays.map((p) => p[1] ?? 0),
                    colour: t.tab1,
                    width: 1,
                    opacity: 0.15,
                  },
                  {
                    name: 'constant step, whole run',
                    x: run.constantPlays.map((p) => p[0] ?? 0),
                    y: run.constantPlays.map((p) => p[1] ?? 0),
                    colour: learnerColour(t, 'ogd'),
                    width: 1,
                    opacity: 0.15,
                  },
                  {
                    name: 'anytime steps',
                    x: shown?.anytime.x ?? [],
                    y: shown?.anytime.y ?? [],
                    colour: t.tab1,
                    width: 1.2,
                    opacity: stale ? 0.4 : 0.9,
                  },
                  {
                    name: 'constant step',
                    x: shown?.constant.x ?? [],
                    y: shown?.constant.y ?? [],
                    colour: learnerColour(t, 'ogd'),
                    width: 1.5,
                    opacity: stale ? 0.4 : 1,
                  },
                ]
              : []),
          ]),
          ...(run
            ? [
                points([
                  ...(shown && shown.targets.length > 0
                    ? [
                        {
                          name: 'targets $z_t$',
                          x: shown.targets.map((z) => z[0] ?? 0),
                          y: shown.targets.map((z) => z[1] ?? 0),
                          colour: t.muted,
                          size: 3,
                          opacity: 0.35,
                        },
                      ]
                    : []),
                  // The cloud centres under transparent drag handles, below the diamond.
                  {
                    name: scenario === 'one' ? 'cloud centre' : 'cloud centres',
                    x: scenario === 'one' ? [ax] : [ax, bx],
                    y: scenario === 'one' ? [ay] : [ay, by],
                    colour: t.fg,
                    size: 16,
                    opacity: 0.35,
                  },
                  {
                    name: 'best fixed point',
                    x: [run.comparator[0] ?? 0],
                    y: [run.comparator[1] ?? 0],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 12,
                  },
                  ...(shown && shown.constant.x.length > 0
                    ? [
                        {
                          name: 'current plays',
                          x: [
                            shown.constant.x[shown.constant.x.length - 1] ?? 0,
                            shown.anytime.x[shown.anytime.x.length - 1] ?? 0,
                          ],
                          y: [
                            shown.constant.y[shown.constant.y.length - 1] ?? 0,
                            shown.anytime.y[shown.anytime.y.length - 1] ?? 0,
                          ],
                          colour: t.fg,
                          size: 6,
                        },
                      ]
                    : []),
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'w₁', limits: [-1.6, 1.6] },
          y: { label: 'w₂', limits: [-1.6, 1.6] },
        },
      ),
    [run, shown, stale, t, scenario, ax, ay, bx, by],
  )

  const buildRegret = useCallback(
    (fig: Figure) =>
      regretChart(
        fig,
        run
          ? [
              { name: 'constant step', regret: run.constantRegret.slice(0, k), colour: learnerColour(t, 'ogd') },
              { name: 'anytime steps $2/\\sqrt{t}$', regret: run.anytimeRegret.slice(0, k), colour: t.tab1 },
              {
                name: 'bound $D^2/(2\\eta) + \\eta G^2 t/2$',
                regret: bounds.constant,
                colour: learnerColour(t, 'ogd'),
                dash: 'dashed',
              },
              { name: 'bound $(3/2) D G \\sqrt{t}$', regret: bounds.anytime, colour: t.tab1, dash: 'dashed' },
            ]
          : [],
        { yLimits, rounds: total },
      ),
    [run, bounds, yLimits, t, k, total],
  )

  const handles: [number, number][] =
    scenario === 'one'
      ? [[ax, ay]]
      : [
          [ax, ay],
          [bx, by],
        ]
  const last = (xs: readonly number[] | undefined) => (xs && xs.length > 0 ? formatNumber(xs[xs.length - 1] ?? 0) : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Online gradient descent on the unit disc"
      caption="Each round a target $z_t$ arrives from a cloud of standard deviation 0.3 and the loss is the distance $f_t(w) = \|w - z_t\|$, convex with gradients of norm $G = 1$ on the unit disc (diameter $D = 2$). Left: the plays of a constant step $\eta$ (blue) and of the anytime steps $\eta_t = D/(G\sqrt{t})$ (orange); the ink diamond is the geometric median of all targets, the best fixed point in hindsight. Drag the cloud centres (the faint ink discs). Play to watch the targets arrive and the two plays (ink dots) move round by round; the faint lines are the whole run. Right: regret against that point, with each rule's bound dashed. A tiny $\eta$ crawls towards the median and pays $D^2/(2\eta)$ on the way; a large $\eta$ keeps jumping after each target and pays $\eta G^2/2$ per round. When the cloud moves halfway, the learner follows it while the fixed comparator sits between the clouds, and the regret turns negative."
      controls={
        <>
          <NumberField
            label="step size $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.001}
            max={5}
            log
            ladder={[0.005, 0.02, 0.06, 0.2, 1]}
          />
          <NumberField
            label="rounds $T$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={50}
            max={2000}
            step={10}
            integer
            ladder={[100, 500, 2000]}
          />
          <Choice label="targets" value={scenario} options={SCENARIOS} onChange={(v) => set({ scenario: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `round $t$ = ${Math.min(Math.floor(roundAt(f)), total)}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'regret, constant $\\eta$', value: last(run?.constantRegret.slice(0, Math.max(k, 1))) },
        {
          label: 'bound $D^2/(2\\eta) + \\eta G^2 T/2$',
          value: formatNumber((D * D) / (2 * eta) + (eta * G * G * rounds) / 2),
        },
        { label: 'regret, anytime steps', value: last(run?.anytimeRegret.slice(0, Math.max(k, 1))) },
        { label: 'tuned constant $\\eta = D/(G\\sqrt{T})$', value: formatNumber(D / (G * Math.sqrt(rounds))) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[2fr_3fr]">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildDisc}
          overlay={
            <DraggablePoints
              points={handles}
              constrain={inBox(BOX, BOX)}
              onChange={(pts) => {
                const a = pts[0]
                const b = pts[1]
                set({
                  ...(a ? { ax: snap(a[0]), ay: snap(a[1]) } : {}),
                  ...(b ? { bx: snap(b[0]), by: snap(b[1]) } : {}),
                })
              }}
              colour="transparent"
              radius={9}
              labels={scenario === 'one' ? ['cloud centre'] : ['first cloud centre', 'second cloud centre']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={480 / 340} build={buildRegret} />
      </div>
    </FigureFrame>
  )
}
