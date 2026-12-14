import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
  useSettled,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useKeptPlayback } from '../_shared/figure'
import { ORBITS, runOrbit, type OrbitName } from './orbits'

const NAMES = Object.keys(ORBITS) as OrbitName[]
const ORBIT_OPTIONS = NAMES.map((value) => ({ value, label: ORBITS[value].label }))
const fmtE = (v: number) => (v > 0 ? v.toExponential(1) : '0')

export function KickedOrbits() {
  const tk = useTokens()
  const { values, set } = useParams({ orbit: 'eight' as OrbitName, kick: 1e-3, periods: 10, perPeriod: 1000 })
  const { orbit, kick, periods, perPeriod } = values
  const bodyColour = [tk.tab0, tk.tab1, tk.tab2]

  // The run follows the settings once they have rested for 200 ms (up to a few seconds at 200 periods × 10 000 steps).
  const inputs = useMemo(() => ({ orbit, kick, periods, perPeriod }), [orbit, kick, periods, perPeriod])
  const settled = useSettled(inputs)
  const run = useMemo(() => runOrbit(settled.orbit, settled.kick, settled.periods, settled.perPeriod), [settled])

  const playback = useKeptPlayback(run.q.length)
  const k = Math.min(playback.frame, run.q.length - 1)
  const { seek } = playback

  const trails = useMemo(() => {
    // Each body's path up to every frame is a prefix of its whole path, so build the whole paths once.
    return [0, 1, 2].map((b) => ({ x: run.q.map((s) => s[2 * b]), y: run.q.map((s) => s[2 * b + 1]) }))
  }, [run])
  // Draw at most the last 300 frames (three periods) of each trail.
  const from = Math.max(0, k - 300)

  let worst = 0
  for (let j = 0; j <= k; j++) worst = Math.max(worst, run.shapeDistance[j])
  const logs = useMemo(() => {
    const logT: number[] = []
    const logShape: number[] = []
    const logErr: number[] = []
    const logErrT: number[] = []
    run.periods.forEach((t, j) => {
      if (run.shapeDistance[j] > 0) {
        logT.push(t)
        logShape.push(run.shapeDistance[j])
      }
      if (run.energyError[j] > 0) {
        logErrT.push(t)
        logErr.push(run.energyError[j])
      }
    })
    return { logT, logShape, logErr, logErrT }
  }, [run])

  const buildOrbits = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = run.reference.map((r) => ({
        name: 'unperturbed, one period',
        x: r.x,
        y: r.y,
        colour: tk.muted,
        dash: 'dashed',
        width: 1,
      }))
      trails.forEach((t, b) =>
        curves.push({
          name: `body ${b + 1}`,
          x: t.x.slice(from, k + 1),
          y: t.y.slice(from, k + 1),
          colour: bodyColour[b],
          width: 1,
        }),
      )
      return cartesian(
        [
          lines(curves),
          points(
            trails.map((t, b) => ({
              name: `body ${b + 1}`,
              x: [t.x[k]],
              y: [t.y[k]],
              colour: bodyColour[b],
              size: 11,
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x$', limits: [-1.6, 1.6] },
          y: { label: '$y$', limits: [-1.2, 1.2] },
        },
      )
    },
    [run, trails, from, k, tk],
  )
  const buildLog = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'shape distance', x: logs.logT, y: logs.logShape, colour: tk.fg },
            { name: 'energy error', x: logs.logErrT, y: logs.logErr, colour: tk.muted, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time in periods', limits: [0, settled.periods] },
          y: { label: 'size (log scale)', scale: 'log', limits: [1e-12, 1e2] },
        },
      ),
    [logs, settled.periods, tk],
  )

  return (
    <FigureFrame
      title="Three periodic orbits, kicked"
      width="fill"
      height="auto"
      playback={playback}
      caption="Three equal masses ($G = 1$) on one of three periodic solutions, integrated by leapfrog after body 1's $x$-velocity is changed by $\delta$. Left: the unperturbed orbit over one period (grey, dashed) and the last three periods of the kicked bodies. Right, on a log scale: how far the kicked triangle's shape (its three side lengths) is from every shape the unperturbed orbit passes through (ink), and the relative energy error (grey, dashed). The figure-eight's shape distance stays bounded, about $10^{-2}$ at the opening $\delta = 10^{-3}$. Lagrange's triangle and Euler's line amplify any kick, even the rounding error at $\delta = 0$ for the triangle, until the bodies fly apart; the leapfrog's fixed step then fails in the close encounters, which shows as a jump in the energy error. Drag the time line on the right to scrub."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select
              label="periodic solution"
              value={orbit}
              options={ORBIT_OPTIONS}
              onChange={(v) => set({ orbit: v })}
            />
            <NumberField
              label="kick $\delta$ to the $x$-velocity of body 1"
              value={kick}
              onChange={(v) => set({ kick: v })}
              min={0}
              max={0.1}
              ladder={[0, 1e-6, 1e-3, 1e-2]}
            />
            <NumberField
              label="periods to run"
              value={periods}
              onChange={(v) => set({ periods: v })}
              min={1}
              max={200}
              integer
              ladder={[3, 10, 50]}
            />
            <NumberField
              label="leapfrog steps per period"
              value={perPeriod}
              onChange={(v) => set({ perPeriod: v })}
              min={50}
              max={10000}
              integer
              ladder={[200, 1000, 5000]}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player
              controller={playback}
              stamp={(j) => `${formatNumber(run.periods[Math.min(j, run.periods.length - 1)])} periods`}
            />
          </div>
        </div>
      }
      readouts={[
        { label: 'time (periods)', value: formatNumber(run.periods[k]) },
        { label: 'shape distance now', value: fmtE(run.shapeDistance[k]) },
        { label: 'largest shape distance so far', value: fmtE(worst) },
        { label: 'energy error $|E/E_0 - 1|$', value: fmtE(run.energyError[k]) },
        { label: 'angular momentum $L$', value: formatNumber(run.angularMomentum) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart className="min-w-0" aspect={1.33} narrowAspect={1} build={buildOrbits} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1.4}
          narrowAspect={0.66}
          narrowBelow={400}
          build={buildLog}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={run.periods[k]}
              onChange={(t) =>
                seek(Math.min(run.q.length - 1, Math.max(0, Math.round((t / settled.periods) * (run.q.length - 1)))))
              }
              min={0}
              max={settled.periods}
              label="t"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
