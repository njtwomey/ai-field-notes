import { useCallback, useEffect } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { omega, pitchAngle, windTracers } from './shear'

const R_IN = 1
const R_OUT = 3
const TRACERS = 31
const FRAMES = 400
const BOX = 3.3

const tracerRadii = Array.from({ length: TRACERS }, (_, i) => R_IN + ((R_OUT - R_IN) * i) / (TRACERS - 1))
const lineRadii = Array.from({ length: 301 }, (_, i) => R_IN + ((R_OUT - R_IN) * i) / 300)
const circle = (r: number) => {
  const a = Array.from({ length: 181 }, (_, i) => (2 * Math.PI * i) / 180)
  return { x: a.map((v) => r * Math.cos(v)), y: a.map((v) => r * Math.sin(v)) }
}
const INNER = circle(R_IN)
const OUTER = circle(R_OUT)

/**
 * Tracers that start on one radial line, each on its own circular orbit with Ω(r) = r^(−q): the line winds into a
 * trailing spiral. Closed form, scrubbed in time with the player.
 */
export function ShearSpiral() {
  const tk = useTokens()
  const { values, set } = useParams({ q: 1.5, orbits: 4 })
  const { q, orbits } = values
  const tEnd = 2 * Math.PI * orbits
  // The player restarts at t = 0 whenever the shear or the run length changes.
  const playback = usePlayback(FRAMES + 1, { fps: 60 })
  const { seek } = playback
  useEffect(() => seek(0), [q, tEnd, seek])
  const k = playback.frame
  const t = (tEnd * k) / FRAMES

  const tracers = windTracers(tracerRadii, q, t)
  const line = windTracers(lineRadii, q, t)
  const windings = ((omega(R_IN, q) - omega(R_OUT, q)) * t) / (2 * Math.PI)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$r = 1$', x: INNER.x, y: INNER.y, colour: tk.muted },
            { name: '$r = 3$', x: OUTER.x, y: OUTER.y, colour: tk.muted },
            { name: 'the starting line, wound', x: line.x, y: line.y, colour: tk.tab0 },
          ]),
          points([
            { name: 'tracers', x: tracers.x, y: tracers.y, colour: tk.tab0, size: 5 },
            { name: 'inner end', x: [tracers.x[0]], y: [tracers.y[0]], colour: tk.fg },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x$', limits: [-BOX, BOX] },
          y: { label: '$y$', limits: [-BOX, BOX] },
        },
      ),
    [line, tracers, tk],
  )

  return (
    <FigureFrame
      readouts={[
        {
          label: 'orbits at $r = 1$',
          value: formatNumber((omega(R_IN, q) * t) / (2 * Math.PI)),
          group: `at $t$ = ${t.toFixed(2)}`,
        },
        {
          label: 'orbits at $r = 3$',
          value: formatNumber((omega(R_OUT, q) * t) / (2 * Math.PI)),
          group: `at $t$ = ${t.toFixed(2)}`,
        },
        {
          label: 'turns of the spiral, $(\\Omega(1) - \\Omega(3)) t / 2\\pi$',
          value: formatNumber(windings),
          group: `at $t$ = ${t.toFixed(2)}`,
        },
        {
          label: 'pitch angle at $r = 2$',
          value: `${pitchAngle(2, q, t).toFixed(1)}°`,
          group: `at $t$ = ${t.toFixed(2)}`,
        },
        { label: '$\\Omega(2)$', value: formatNumber(omega(2, q)), group: 'shear at $r = 2$' },
        { label: '$r \\, d\\Omega/dr = -q\\Omega$', value: formatNumber(-q * omega(2, q)), group: 'shear at $r = 2$' },
      ]}
      title="Shear winds a line into a spiral"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="shear exponent $q$ in $\Omega \propto r^{-q}$"
              value={q}
              onChange={(v) => set({ q: v })}
              min={0}
              max={2}
              step={0.05}
            />
            <NumberField
              label="orbits of the inner edge"
              value={orbits}
              onChange={(v) => set({ orbits: v })}
              min={1}
              max={20}
              integer
              ladder={[1, 4, 10]}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player controller={playback} stamp={(i) => `$t$ = ${((tEnd * i) / FRAMES).toFixed(2)}`} />
          </div>
        </div>
      }
      caption={`Units $G = M = 1$, so $\\Omega(1) = 1$ and the inner edge orbits once every $2\\pi$. At $t = 0$, ${TRACERS} tracers sit on the line from $r = 1$ to $r = 3$ at angle 0, and each then moves on its own circular orbit, counter-clockwise, at $\\Omega(r) = r^{-q}$. Play to wind the line. At $q = 1.5$ (Kepler) the inner tracers lap the outer ones and the line becomes a trailing spiral, its outer end lagging behind the rotation; its pitch angle $p$ obeys $\\tan p = 1/(q\\Omega t)$. At $q = 1$ (a flat rotation curve) it winds more slowly, and at $q = 0$ (rigid rotation) the line turns without bending.`}
    >
      <div className="flex flex-col gap-3">
        <div className="mx-auto w-full max-w-xl">
          <ResponsiveChart square build={build} />
        </div>
      </div>
    </FigureFrame>
  )
}
