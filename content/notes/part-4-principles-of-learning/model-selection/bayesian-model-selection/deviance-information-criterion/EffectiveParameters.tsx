import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { dic, waic } from 'omai-engine/probprog'
import { drawData, fmt, logLikAtMean, logLikDraws, polynomialEvidence } from '../_shared/blr'

const LOG_ALPHAS = Array.from({ length: 25 }, (_, i) => -3 + i * 0.25)

/**
 * The effective number of parameters of a Bayesian polynomial regression as the prior tightens: DIC's p_D and p_V and
 * WAIC's p_WAIC from posterior draws, beside the exact γ of the linear-Gaussian model and the coefficient count.
 */
export function EffectiveParameters() {
  const tk = useTokens()
  const [degree, setDegree] = useState(7)
  const [n, setN] = useState(30)
  const [noise, setNoise] = useState(0.3)
  const [draws, setDraws] = useState(1000)
  const [seed, setSeed] = useState(1)
  const [logAlpha, setLogAlpha] = useState(0)
  const latest = useMemo(() => ({ degree, n, noise, draws, seed }), [degree, n, noise, draws, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const rows = useMemo(() => {
    const { degree, n, noise, draws, seed } = settled
    const data = drawData(`dic/${seed}`, n, noise)
    const beta = 1 / (noise * noise)
    return LOG_ALPHAS.map((la) => {
      const { X, ev } = polynomialEvidence(data.x, data.y, degree, 10 ** la, beta)
      const L = logLikDraws(ev, X, data.y, draws, `dic/draws/${seed}/${la}`)
      const d = dic(L, logLikAtMean(ev, X, data.y))
      return { pD: d.pD, pV: d.pV, dic: d.dic, pWaic: waic(L).p, gamma: ev.gamma }
    })
  }, [settled])
  const snap = (v: number) => Math.max(-3, Math.min(3, Math.round(v * 4) / 4))
  const j = Math.max(0, Math.min(LOG_ALPHAS.length - 1, Math.round((logAlpha + 3) * 4)))
  const r = rows[j]
  const top = Math.max(...rows.flatMap((row) => [row.pD, row.pV, row.pWaic, row.gamma]), settled.degree + 1)
  const yRange = useHeldRange([0, top * 1.05], `${settled.degree}`)
  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: '$p_D$', x: LOG_ALPHAS, y: rows.map((row) => row.pD), colour: tk.tab0, opacity },
            { name: '$p_V$', x: LOG_ALPHAS, y: rows.map((row) => row.pV), colour: tk.tab1, opacity },
            { name: '$p_{\\mathrm{WAIC}}$', x: LOG_ALPHAS, y: rows.map((row) => row.pWaic), colour: tk.tab2, opacity },
            {
              name: '$\\gamma$ (exact)',
              x: LOG_ALPHAS,
              y: rows.map((row) => row.gamma),
              colour: tk.fg,
              dash: 'dashed',
              opacity,
            },
            {
              name: 'coefficients $d + 1$',
              x: [-3, 3],
              y: [settled.degree + 1, settled.degree + 1],
              colour: tk.muted,
              dash: 'dotted',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10}$ prior precision $\\alpha$', limits: [-3, 3] },
          y: { label: 'effective number of parameters', limits: yRange },
        },
      )
    },
    [rows, settled, yRange, stale, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Effective parameters as the prior tightens"
      caption="A Bayesian polynomial regression of fixed degree on $n$ points of $y = \sin(\pi x) + \sigma\varepsilon$, with a $\mathcal{N}(0, 1/\alpha)$ prior on each of its $d + 1$ coefficients. Against the prior precision $\alpha$: DIC's $p_D$ (blue; posterior mean deviance minus the deviance at the posterior mean) and $p_V$ (orange; half the posterior variance of the deviance), WAIC's $p_{\mathrm{WAIC}}$ (green), all from $S$ posterior draws, and the exact effective number $\gamma$ of the linear-Gaussian model (ink dashed curve), below the horizontal grey dotted line at $d + 1$. A vague prior (left) leaves every coefficient to the data and the counts approach $d + 1$; a tight prior (right) fixes the coefficients and the counts fall towards zero. $p_D$ tracks $\gamma$ closely here, because the posterior is Gaussian and the posterior mean is a good summary; $p_V$ does not, because the prior pulls the posterior mean away from the best fit. Drag the vertical line to read one value of $\alpha$."
      controls={
        <>
          <NumberField
            label="polynomial degree"
            value={degree}
            onChange={setDegree}
            min={1}
            max={12}
            integer
            ladder={[3, 7, 10]}
          />
          <NumberField
            label="data points $n$"
            value={n}
            onChange={setN}
            min={10}
            max={200}
            integer
            ladder={[15, 30, 100]}
          />
          <NumberField
            label="noise $\sigma$ (known to the model)"
            value={noise}
            onChange={setNoise}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="posterior draws $S$"
            value={draws}
            onChange={setDraws}
            min={100}
            max={4000}
            integer
            ladder={[500, 1000, 4000]}
          />
          <NumberField label="dataset" value={seed} onChange={setSeed} min={1} max={999} integer />
          <NumberField
            label="$\log_{10} \alpha$ shown"
            value={logAlpha}
            onChange={setLogAlpha}
            min={-3}
            max={3}
            step={0.25}
          />
        </>
      }
      readouts={[
        { label: '$\\log_{10} \\alpha$', value: `${LOG_ALPHAS[j]}` },
        {
          label: '$p_D$ / $p_V$ / $p_{\\mathrm{WAIC}}$ / $\\gamma$',
          value: `${fmt(r.pD)} / ${fmt(r.pV)} / ${fmt(r.pWaic)} / ${fmt(r.gamma)}`,
        },
        { label: 'DIC', value: fmt(r.dic, 4) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab3}
            axis="x"
            value={LOG_ALPHAS[j]}
            onChange={(v) => setLogAlpha(snap(v))}
            min={-3}
            max={3}
            step={0.25}
            label="$\alpha$"
          />
        }
      />
    </FigureFrame>
  )
}
