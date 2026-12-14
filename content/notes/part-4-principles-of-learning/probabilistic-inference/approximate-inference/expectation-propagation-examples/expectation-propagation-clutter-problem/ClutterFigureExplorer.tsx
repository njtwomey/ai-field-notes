import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, type Curve, lines, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { clutterFactor, clutterWalk, frameDetails, gaussianOn } from '../_shared/clutterTrace'
import { useHeldTop } from '../_shared/held'

const THETA = toFlat(linspace(-4, 8, 481))
const SEED = 3

export function ClutterFigureExplorer() {
  const [n, setN] = useState(15)
  const [w, setW] = useState(0.3)
  const [damping, setDamping] = useState(0)
  const t = useTokens()

  const walk = useMemo(() => clutterWalk(n, w, damping, SEED), [n, w, damping])
  const x = walk.problem.ys
  const player = usePlayback(walk.frames.length, { fps: 60 })
  // A new data set (n or w) starts the walk-through again from the prior.
  const { pause, seek } = player
  useEffect(() => {
    pause()
    seek(0)
  }, [n, w, pause, seek])

  const s = walk.frames[Math.min(player.frame, walk.frames.length - 1)]
  const q = s.posterior
  const i = s.site
  const details = useMemo(() => frameDetails(walk, s), [walk, s])

  const curves = useMemo(() => {
    const factor = i >= 0 ? clutterFactor(x[i], w, THETA) : []
    const qd = gaussianOn(THETA, q)
    const top = Math.max(...qd.filter(Number.isFinite))
    const fmax = Math.max(...factor, 1e-300)
    return {
      qd,
      factor: factor.map((f) => (f / fmax) * top),
      cavity: s.cavity ? gaussianOn(THETA, s.cavity) : null,
      tilted: details.tilted ? gaussianOn(THETA, details.tilted) : null,
    }
  }, [s, q, i, x, w, details])

  const densityRange = useHeldTop(
    [...walk.exact.density, ...curves.qd, ...(curves.cavity ?? []), ...(curves.tilted ?? [])],
    `${n}-${SEED}-${w}`,
  )

  const build = useCallback(
    (fig: Figure) => {
      const shown: Curve[] = [
        ...(i >= 0
          ? [{ name: `factor of site ${i + 1}`, x: THETA, y: curves.factor, colour: t.tab3, dash: 'dashed' as const }]
          : []),
        ...(curves.cavity ? [{ name: 'cavity $q^{\\setminus i}$', x: THETA, y: curves.cavity, colour: t.tab2 }] : []),
        ...(curves.tilted
          ? [{ name: 'tilted moment-matched', x: THETA, y: curves.tilted, colour: t.tab1, dash: 'dashed' as const }]
          : []),
        { name: 'EP posterior $q$', x: THETA, y: curves.qd, colour: t.tab0 },
      ]
      return cartesian(
        [
          band([
            {
              name: 'exact posterior',
              x: walk.exact.x,
              lower: walk.exact.x.map(() => 0),
              upper: walk.exact.density,
              colour: t.fg,
              opacity: 0.15,
            },
          ]),
          lines(shown),
          rug(x, { name: 'data', colour: t.fg, length: 12 }),
        ],
        {
          figure: fig,
          x: { label: 'parameter $\\theta$', limits: [-4, 8] },
          y: { label: 'posterior density', limits: densityRange },
        },
      )
    },
    [walk.exact, curves, i, x, densityRange, t],
  )

  const stamp = (p: number) => {
    const f = walk.frames[p]
    return !f || f.site < 0 ? 'prior' : `sweep ${f.sweep + 1}, site ${f.site + 1}`
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Expectation propagation on Minka's clutter problem"
      purpose="Each site update divides one factor's Gaussian site out of q to form the cavity q∖i, multiplies the exact non-Gaussian observation factor back in, and moment-matches the tilted distribution back to a Gaussian."
      controls={
        <>
          <NumberField
            label="Sample size $n$"
            value={n}
            onChange={setN}
            min={5}
            max={35}
            step={5}
            integer
            ladder={[10, 15, 25]}
          />
          <NumberField
            label="Clutter prob $w$"
            value={w}
            onChange={setW}
            min={0.05}
            max={0.7}
            step={0.05}
            ladder={[0.1, 0.3, 0.5]}
          />
          <NumberField
            label="Damping"
            value={damping}
            onChange={setDamping}
            min={0}
            max={0.8}
            step={0.1}
            ladder={[0, 0.2, 0.5]}
          />
          <div className="w-full">
            <Player controller={player} stamp={stamp} />
          </div>
        </>
      }
      readouts={[
        { label: 'current site $x_i$', value: i >= 0 ? formatNumber(x[i]) : '—' },
        {
          label: 'EP posterior $\\mu \\pm \\sigma$',
          value: `${formatNumber(q.mean)} ± ${formatNumber(Math.sqrt(q.variance))}`,
        },
        {
          label: 'Exact posterior $\\mu \\pm \\sigma$',
          value: `${formatNumber(walk.exact.mean)} ± ${formatNumber(walk.exact.sd)}`,
        },
        {
          label: 'Log evidence (EP / exact)',
          value: `${formatNumber(details.logEvidence)} / ${formatNumber(walk.exact.logEvidence)}`,
        },
      ]}
      caption="Shaded area: the exact multimodal posterior over $\theta$. Curves: the EP Gaussian posterior (blue), the cavity distribution with site $i$ removed (green), the scaled likelihood factor of the observation $x_i$ (amber, dashed) and the moment-matched tilted distribution (orange, dashed). Ticks along the axis mark the data. Press play to step through the site updates; at the opening step $q$ is still the prior."
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
