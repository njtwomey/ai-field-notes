import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SeedInput,
  useParams,
  usePlayback,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { LORENZ_START, lorenzData, rolloutSindy, sindyFit, TERM_NAMES } from '../_shared/sindy-lorenz'

const EQUATIONS = ['$dx/dt$', '$dy/dt$', '$dz/dt$']
/** The lowest magnitude drawn, as log10: smaller coefficients sit on this floor. */
const FLOOR = -4
/** The rollout: 10 time units with RK4 at step 0.01. */
const ROLL_DT = 0.01
const ROLL_TIMES = Array.from({ length: 1001 }, (_, i) => i * ROLL_DT)
/** Player frames over the 10 time units of the rollout. */
const FRAMES = 241
const timeAt = (frame: number) => (10 * frame) / (FRAMES - 1)

const log10 = (v: number) => (v === 0 ? FLOOR : Math.max(FLOOR, Math.log10(Math.abs(v))))
const equation = (row: readonly number[]) => {
  const terms = row.flatMap((c, k) =>
    c === 0 ? [] : [`${formatNumber(c)}${TERM_NAMES[k] === '1' ? '' : ` ${TERM_NAMES[k]}`}`],
  )
  return terms.length === 0 ? '0' : terms.join(' + ').replace(/\+ -/g, '− ')
}

/**
 * SINDy on noisy samples of the Lorenz system: the least-squares coefficients of the quadratic library against the
 * sequentially thresholded ones at a draggable threshold, and a rollout of the recovered model against the data.
 */
export function SindyLorenz() {
  const t = useTokens()
  const { values, set } = useParams({ noise: 0.1, dt: 0.002, count: 5000, seed: 1, threshold: 0.1 })
  const { noise, dt, count, seed, threshold } = values

  const data = useMemo(() => lorenzData({ noise, dt, count, seed }), [noise, dt, count, seed])
  const leastSquares = useMemo(() => sindyFit(data, 0), [data])
  const fitted = useMemo(() => sindyFit(data, threshold), [data, threshold])
  const settled = useSettled(fitted, 150)
  const rollout = useMemo(() => rolloutSindy(settled, LORENZ_START, ROLL_TIMES, ROLL_DT), [settled])
  const kept = fitted.flat().filter((c) => c !== 0).length

  const buildCoefficients = useCallback(
    (fig: Figure) => {
      const colours = [t.tab0, t.tab1, t.tab2]
      return cartesian(
        [
          ...[0, 1, 2].flatMap((e) => {
            const offset = (e - 1) * 0.22
            const ls = leastSquares[e] ?? []
            const fit = fitted[e] ?? []
            const keptAt = fit.flatMap((c, k) => (c === 0 ? [] : [k]))
            return [
              points([
                {
                  x: ls.map((_, k) => k + offset),
                  y: ls.map(log10),
                  colour: colours[e],
                  symbol: 'emptyCircle',
                  size: 8,
                },
              ]),
              ...(keptAt.length > 0
                ? [
                    points([
                      {
                        name: EQUATIONS[e] ?? '',
                        x: keptAt.map((k) => k + offset),
                        y: keptAt.map((k) => log10(fit[k] ?? 0)),
                        colour: colours[e],
                        size: 8,
                      },
                    ]),
                  ]
                : []),
            ]
          }),
        ],
        {
          figure: fig,
          title: 'coefficient magnitudes $|\\xi|$ per library term',
          x: {
            label: 'library term',
            limits: [-0.6, 9.6],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) && TERM_NAMES[v] !== undefined ? `$${TERM_NAMES[v]}$` : ''),
          },
          y: {
            label: '$|\\xi|$ (log scale)',
            limits: [FLOOR, 2],
            format: (v: number) => (Number.isInteger(v) ? `$10^{${v}}$` : ''),
          },
        },
      )
    },
    [leastSquares, fitted, t],
  )

  const { dataT, dataX, dataZ } = useMemo(() => {
    const head = data.states.slice(0, Math.min(data.states.length, Math.round(10 / dt) + 1))
    return { dataT: head.map((_, i) => i * dt), dataX: head.map((s) => s[0] ?? 0), dataZ: head.map((s) => s[2] ?? 0) }
  }, [data, dt])
  const { rollX, rollZ } = useMemo(
    () => ({ rollX: rollout.map((s) => s[0] ?? Number.NaN), rollZ: rollout.map((s) => s[2] ?? Number.NaN) }),
    [rollout],
  )

  // Play the data and the rollout along time from the shared start; a new rollout returns to t = 0.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [data, rollout, pause, seek])
  const tau = timeAt(Math.min(playback.frame, FRAMES - 1))
  const iData = Math.min(dataT.length - 1, Math.round(tau / dt))
  const iRoll = Math.min(ROLL_TIMES.length - 1, Math.round(tau / ROLL_DT))
  const shown = useMemo(
    () => ({
      dataT: dataT.slice(0, iData + 1),
      dataX: dataX.slice(0, iData + 1),
      dataZ: dataZ.slice(0, iData + 1),
      rollT: ROLL_TIMES.slice(0, iRoll + 1),
      rollX: rollX.slice(0, iRoll + 1),
      rollZ: rollZ.slice(0, iRoll + 1),
    }),
    [dataT, dataX, dataZ, rollX, rollZ, iData, iRoll],
  )

  const buildAttractor = useCallback(
    (fig: Figure) => {
      const heads = [
        { x: [dataX[iData]], y: [dataZ[iData]], colour: t.fg, size: 9 },
        { x: [rollX[iRoll]], y: [rollZ[iRoll]], colour: t.tab0, size: 9 },
      ].filter((h) => Number.isFinite(h.x[0]) && Number.isFinite(h.y[0]))
      return cartesian(
        [
          lines([
            { x: dataX, y: dataZ, colour: t.muted, width: 0.6, opacity: 0.3 },
            { name: 'data', x: shown.dataX, y: shown.dataZ, colour: t.muted, width: 0.8 },
            { name: 'recovered model', x: shown.rollX, y: shown.rollZ, colour: t.tab0, width: 1.1 },
          ]),
          ...(heads.length > 0 ? [points(heads)] : []),
        ],
        {
          figure: fig,
          title: 'attractor $(x, z)$, first 10 time units',
          x: { label: '$x$', limits: [-25, 25] },
          y: { label: '$z$', limits: [0, 55] },
        },
      )
    },
    [dataX, dataZ, rollX, rollZ, shown, iData, iRoll, t],
  )

  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'data', x: shown.dataT, y: shown.dataX, colour: t.muted, width: 0.8 },
            { name: 'recovered model', x: shown.rollT, y: shown.rollX, colour: t.tab0, width: 1.1 },
          ]),
        ],
        {
          figure: fig,
          title: '$x(t)$ from the same start',
          x: { label: 'time $t$', limits: [0, 10] },
          y: { label: '$x$', limits: [-25, 25] },
        },
      ),
    [shown, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SINDy recovers the Lorenz equations from noisy samples"
      caption={`The Lorenz system $dx/dt = 10(y - x)$, $dy/dt = x(28 - z) - y$, $dz/dt = xy - (8/3)z$, sampled every $\\Delta t$ from $(-8, 8, 27)$, with Gaussian noise of standard deviation $\\sigma$ on each coordinate. Derivatives are central differences of the noisy samples, and the library holds the 10 monomials of degree at most 2. Top: open circles are the magnitudes of the ridge least-squares coefficients of each equation on a log scale, coloured by equation as in the legend, and filled dots the coefficients that sequentially thresholded least squares keeps; magnitudes below $10^{-4}$ sit on the floor. Drag the horizontal line to set the threshold. Bottom: the recovered model integrated with RK4 from the same start, against the data; play to watch both unfold from the start (dots mark the current states). The system is chaotic, so even a correct model separates from the data after a few time units while staying on the same attractor.`}
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={3}
            step={0.05}
            ladder={[0, 0.1, 0.5, 1]}
          />
          <NumberField
            label="sampling interval $\Delta t$"
            value={dt}
            onChange={(v) => set({ dt: v })}
            min={0.0005}
            max={0.05}
            ladder={[0.001, 0.002, 0.01, 0.02]}
          />
          <NumberField
            label="samples"
            value={count}
            onChange={(v) => set({ count: v })}
            min={200}
            max={10000}
            step={100}
            integer
            ladder={[1000, 2500, 5000]}
          />
          <NumberField
            label="threshold $\lambda$"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.0001}
            max={100}
            ladder={[0.01, 0.1, 1]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          <Player controller={playback} stamp={(k) => `$t$ = ${formatNumber(timeAt(k))}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: '$dx/dt$', value: equation(fitted[0] ?? []) },
        { label: '$dy/dt$', value: equation(fitted[1] ?? []) },
        { label: '$dz/dt$', value: equation(fitted[2] ?? []) },
        { label: 'terms kept (true model: 7)', value: String(kept) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 280}
          build={buildCoefficients}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="y"
              value={Math.log10(threshold)}
              min={FLOOR}
              max={2}
              step={0.01}
              label="threshold $\lambda$"
              onChange={(v) => set({ threshold: Number((10 ** v).toPrecision(2)) })}
            />
          }
        />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={1.2} build={buildAttractor} />
          <ResponsiveChart aspect={1.2} build={buildSeries} />
        </div>
      </div>
    </FigureFrame>
  )
}
