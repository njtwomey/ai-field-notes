/**
 * Expectation propagation on Minka's clutter problem, site by site (omai-engine/message-passing `epAlgorithm` on
 * `clutterGraph`, composed in ./clutter-walk): the cavity, the exact factor, the tilted distribution and the new q.
 */
import { useCallback, useEffect, useMemo, type ReactNode } from 'react'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import { clutterFactor, clutterWalk, frameDetails, gaussianOn } from './clutter-walk'

const LO = -4
const HI = 8
const THETA = toFlat(linspace(LO, HI, 481))
const maxOf = (xs: readonly number[]) => xs.reduce((m, v) => (Number.isFinite(v) && v > m ? v : m), 0)

/** A labelled row of controls (aifn's control rows). */
function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end gap-3">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      {children}
    </div>
  )
}

/** EP on Minka's clutter problem, one site update per step: the cavity, the tilted distribution and the new q. */
export function ClutterSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ n: 15, w: 0.3, seed: 3, damping: 0, showExact: true as boolean })
  const walk = useMemo(() => clutterWalk(v.n, v.w, v.damping, v.seed), [v.n, v.w, v.damping, v.seed])
  const x = walk.problem.ys
  const frames = walk.frames
  const pb = usePlayback(frames.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [walk, pause, seek])
  const step = Math.min(pb.frame, frames.length - 1)
  const s = frames[step] ?? frames[0]
  const details = useMemo(() => (s ? frameDetails(walk, s) : null), [walk, s])
  const i = s?.site ?? -1
  const exact = useMemo(() => {
    const keep = walk.exact.x.flatMap((u, k) => (u >= LO && u <= HI ? [k] : []))
    return { x: keep.map((k) => walk.exact.x[k] ?? 0), y: keep.map((k) => walk.exact.density[k] ?? 0) }
  }, [walk])
  const curves = useMemo(() => {
    const qd = s ? gaussianOn(THETA, s.posterior) : THETA.map(() => Number.NaN)
    const top = maxOf(qd)
    const y = x[i]
    const factor = i >= 0 && y !== undefined ? clutterFactor(y, v.w, THETA) : []
    const fmax = Math.max(maxOf(factor), 1e-300)
    return {
      qd,
      factor: factor.map((f) => (f / fmax) * top),
      cavity: s?.cavity ? gaussianOn(THETA, s.cavity) : null,
      tilted: details?.tilted ? gaussianOn(THETA, details.tilted) : null,
    }
  }, [s, i, x, v.w, details])
  const fit = Math.max(
    maxOf(curves.qd),
    curves.cavity ? maxOf(curves.cavity) : 0,
    curves.tilted ? maxOf(curves.tilted) : 0,
    v.showExact ? maxOf(exact.y) : 0,
    1e-3,
  )
  const dens = useHeldRange([0, fit * 1.05], `${v.n}-${v.seed}-${v.w}`)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(v.showExact
              ? [{ name: 'exact posterior', x: exact.x, y: exact.y, colour: t.muted, width: 0, area: 0.25 }]
              : []),
            ...(i >= 0
              ? [
                  {
                    name: `factor t_${i}(θ), scaled`,
                    x: THETA,
                    y: curves.factor,
                    colour: slot(t, 3),
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            ...(curves.cavity ? [{ name: 'cavity q∖i', x: THETA, y: curves.cavity, colour: slot(t, 2) }] : []),
            ...(curves.tilted
              ? [
                  {
                    name: 'tilted, moment-matched',
                    x: THETA,
                    y: curves.tilted,
                    colour: slot(t, 1),
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: 'EP posterior q', x: THETA, y: curves.qd, colour: slot(t, 0) },
          ]),
          rug(x, { name: 'data', colour: t.fg, length: 12 }),
        ],
        { figure: fig, x: { label: 'θ', limits: [LO, HI] }, y: { label: 'density', limits: dens } },
      ),
    [v.showExact, exact, i, curves, x, dens, t],
  )
  const label = (k: number) => {
    const f = frames[Math.min(k, frames.length - 1)]
    return !f || f.site < 0 ? 'start' : `s${f.sweep + 1} i${f.site}`
  }
  const q = s?.posterior ?? { mean: Number.NaN, variance: Number.NaN }
  const change = s?.state.change ?? Number.POSITIVE_INFINITY
  const readouts: ReadoutItem[] = [
    { label: 'x_i', value: i >= 0 ? formatNumber(x[i] ?? Number.NaN) : '—' },
    { label: 'EP mean / sd', value: `${formatNumber(q.mean)} / ${formatNumber(Math.sqrt(q.variance))}` },
    { label: 'exact mean / sd', value: `${formatNumber(walk.exact.mean)} / ${formatNumber(walk.exact.sd)}` },
    { label: "last sweep's largest change", value: Number.isFinite(change) ? formatNumber(change) : '—' },
    {
      label: 'log evidence EP / exact',
      value: `${formatNumber(details?.logEvidence ?? Number.NaN)} / ${formatNumber(walk.exact.logEvidence)}`,
    },
    { label: 'skipped updates', value: s?.state.improper.skipped ?? 0 },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="EP on the clutter problem, site by site"
      purpose="Each update divides a site out of q, multiplies the exact factor back in, and projects the tilted result onto a Gaussian."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Row label="1 · data">
            <NumberField label="points n" value={v.n} onChange={(n) => set({ n })} min={3} max={40} step={1} integer />
            <NumberField
              label="clutter probability w"
              value={v.w}
              onChange={(w) => set({ w })}
              min={0.05}
              max={0.8}
              step={0.05}
            />
            <NumberField
              label="seed"
              value={v.seed}
              onChange={(seed) => set({ seed })}
              min={1}
              max={30}
              step={1}
              integer
            />
          </Row>
          <Row label="2 · EP">
            <NumberField
              label="damping"
              value={v.damping}
              onChange={(damping) => set({ damping })}
              min={0}
              max={0.9}
              step={0.05}
            />
          </Row>
          <Row label="3 · reveal">
            <Toggle label="exact posterior" value={v.showExact} onChange={(showExact) => set({ showExact })} />
          </Row>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `4 · update ${label(f)}`} />
          </div>
        </div>
      }
      readouts={readouts}
      caption="θ ~ N(0, 100); each point is N(θ, 1) with probability 1 − w and clutter N(0, 10) with probability w (Minka 2001). The data are the ink ticks along the axis. Play from the prior. At each update (sweep s, site i) the cavity is q with site i removed, the dashed factor is the exact clutter likelihood of x_i, and the tilted distribution (cavity × factor) is replaced by the Gaussian with its mean and variance. The first sweep is assumed density filtering; later sweeps revisit each site until nothing moves. The evidence estimate uses every site's normaliser, so it is meaningful only after the first sweep."
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
