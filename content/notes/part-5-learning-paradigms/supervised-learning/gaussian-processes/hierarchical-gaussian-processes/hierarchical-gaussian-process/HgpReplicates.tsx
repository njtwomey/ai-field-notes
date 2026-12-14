import { useCallback, useMemo } from 'react'
import { Button } from '@/components/ui/button'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { makeKernel, samples, gram } from '../../_shared/gp'
import { hgpLogMarginal, hgpPosterior, type Replicate } from '../_shared/hgp'
import { Generator } from 'omai-engine/random'
import { compassSearch } from 'omai-engine/optim'
import { item, linspace, tensor, toFlat, type Value } from 'omai-engine/tensor'

const GRID = toFlat(linspace(0, 10, 101))
const X_RANGE: [number, number] = [0, 10]
const Y_RANGE: [number, number] = [-3, 3]
const N_REP = 4
/** Replicate 4 is observed only on [0, 5], so its right half must be borrowed from the shared function. */
const COVERAGE: [number, number][] = [
  [0, 10],
  [0, 10],
  [0, 10],
  [0, 5],
]
const trueG = (x: number) => Math.sin(1.1 * x) + 0.5 * Math.cos(0.45 * x + 1)

/** Four replicates of one latent curve: the shared g, a smooth Matérn 3/2 deviation per replicate, and noise. */
const DATA: Replicate[] = (() => {
  const r = new Generator(7)
  const dev = makeKernel('matern32', { ell: 1.5, sf: 0.4 })
  return COVERAGE.map(([a, b]) => {
    const x = Array.from({ length: 12 }, () => a + (b - a) * item(r.uniform([]))).sort((p, q) => p - q)
    const z = x.map(() => item(r.normal([])))
    const [h] = samples(
      x.map(() => 0),
      gram(dev, x, x),
      [z],
    )
    return { x, y: x.map((xi, i) => trueG(xi) + h[i] + 0.1 * item(r.normal([]))) }
  })
})()

const REPLICATE_OPTIONS = Array.from({ length: N_REP }, (_, i) => ({ value: i, label: `${i + 1}` }))
const ELL_G_RANGE: [number, number] = [-0.5, 1]
const ELL_F_RANGE: [number, number] = [-0.7, 1]
/** A log₁₀ length-scale rounded to the slider step of 0.01, inside its range. */
const snapLog = (v: number, [lo, hi]: [number, number]) =>
  Math.min(hi, Math.max(lo, Math.round(Math.log10(v) * 100) / 100))

type Theta = { sg: number; logEllG: number; sf: number; logEllF: number; sn: number }

const kernels = ({ sg, logEllG, sf, logEllF }: Theta) => ({
  kg: makeKernel('se', { ell: 10 ** logEllG, sf: sg }),
  kf: makeKernel('matern32', { ell: 10 ** logEllF, sf }),
})

const lml = (t: Theta) => {
  const { kg, kf } = kernels(t)
  return hgpLogMarginal(kg, kf, t.sn * t.sn, DATA)
}

/**
 * Compass search on the log marginal likelihood over the five hyperparameters, from the current values: the signal and
 * noise sds move on a log scale, the log length-scales directly, with a mesh of 0.4 halved down to 0.01.
 */
function maximise(start: Theta): Theta {
  // A replicate sd of exactly zero would stay at zero under multiplicative steps.
  const from = { ...start, sf: Math.max(start.sf, 0.05) }
  const pack = (t: Theta) => [Math.log(t.sg), t.logEllG, Math.log(t.sf), t.logEllF, Math.log(t.sn)]
  const unpack = (u: number[]): Theta => ({
    sg: Math.exp(u[0]),
    logEllG: u[1],
    sf: Math.exp(u[2]),
    logEllF: u[3],
    sn: Math.exp(u[4]),
  })
  const result = compassSearch((u) => tensor(-lml(unpack(toFlat(u as Value)))), pack(from), {
    step: 0.4,
    stepTol: 0.01,
    expansion: 1,
    contraction: 0.5,
    poll: 'coordinate',
    opportunistic: true,
  })
  return unpack(toFlat(result.x as Value))
}

/**
 * Posterior of the shared function g and of one replicate f_j under a two-level hierarchical GP, with the five
 * hyperparameters on sliders and a button that maximises the marginal likelihood.
 */
export function HgpReplicates() {
  const t = useTokens()
  const { values: state, set } = useParams({ focus: 3, sg: 1, logEllG: 0, sf: 0.4, logEllF: 0.2, sn: 0.1 })
  const j = state.focus
  const theta: Theta = {
    sg: state.sg,
    logEllG: state.logEllG,
    sf: state.sf,
    logEllF: state.logEllF,
    sn: state.sn,
  }

  const post = useMemo(() => {
    const { kg, kf } = kernels({
      sg: state.sg,
      logEllG: state.logEllG,
      sf: state.sf,
      logEllF: state.logEllF,
      sn: state.sn,
    })
    return hgpPosterior(kg, kf, state.sn ** 2, DATA, GRID)
  }, [state.sg, state.logEllG, state.sf, state.logEllF, state.sn])

  const fit = () => {
    const best = maximise(theta)
    set({ sg: best.sg, logEllG: best.logEllG, sf: best.sf, logEllF: best.logEllF, sn: best.sn })
  }

  const build = useCallback(
    (fig: Figure) => {
      const slot = [t.tab0, t.tab1, t.tab2, t.tab3][j] ?? t.fg
      const gSd = post.g.variance.map(Math.sqrt)
      const fj = post.f[j]
      const fSd = fj.variance.map(Math.sqrt)
      const others = DATA.filter((_, i) => i !== j)
      return cartesian(
        [
          points([
            { name: 'other replicates', x: others.flatMap((r) => r.x), y: others.flatMap((r) => r.y), colour: t.muted },
          ]),
          lines([
            {
              name: '$g \\pm 2$ sd',
              x: GRID,
              y: post.g.mean.map((m, i) => m + 2 * gSd[i]),
              colour: t.muted,
              dash: 'dashed',
            },
            {
              name: '$g - 2$ sd',
              x: GRID,
              y: post.g.mean.map((m, i) => m - 2 * gSd[i]),
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'shared $g$ (mean)', x: GRID, y: post.g.mean, colour: t.fg },
            {
              name: `$f_{${j + 1}} \\pm 2$ sd`,
              x: GRID,
              y: fj.mean.map((m, i) => m + 2 * fSd[i]),
              colour: slot,
              dash: 'dashed',
            },
            {
              name: `$f_{${j + 1}} - 2$ sd`,
              x: GRID,
              y: fj.mean.map((m, i) => m - 2 * fSd[i]),
              colour: slot,
              dash: 'dashed',
            },
            { name: `replicate $f_{${j + 1}}$ (mean)`, x: GRID, y: fj.mean, colour: slot },
          ]),
          points([{ name: `replicate ${j + 1} data`, x: DATA[j].x, y: DATA[j].y, colour: slot }]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$y$', limits: Y_RANGE } },
      )
    },
    [post, j, t],
  )

  const s2g = state.sg ** 2
  const s2f = state.sf ** 2
  const s2n = state.sn ** 2
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Replicates sharing one latent function"
      caption="Four replicates of one curve, twelve noisy points each; replicate 4 is observed only on [0, 5]. The ink line is the posterior mean of the shared function $g$ (squared exponential kernel $k_g$), with dashed grey lines two posterior standard deviations either side. The coloured solid and dashed lines are the posterior mean and two standard deviations of the chosen replicate $f_j$ (Matérn 3/2 deviation kernel $k_f$). With $\sigma_f = 0$ every replicate equals $g$ (complete pooling). A large $\sigma_f$ relative to the noise sd $\tau^{-1/2}$ lets $f_j$ follow its own points and shrinks it toward $g$ only where it has no data, as on the right half of replicate 4. The button maximises $\ln p(\hat{y})$ over all five sliders."
      controls={
        <>
          <Choice
            label="replicate shown"
            value={state.focus}
            options={REPLICATE_OPTIONS}
            onChange={(focus) => set({ focus })}
          />
          <NumberField
            label="shared sd $\sigma_g$"
            value={state.sg}
            onChange={(sg) => set({ sg })}
            min={0.1}
            max={2}
            step={0.01}
          />
          <NumberField
            label="shared length-scale $\ell_g$"
            value={10 ** state.logEllG}
            onChange={(v) => set({ logEllG: snapLog(v, ELL_G_RANGE) })}
            min={10 ** ELL_G_RANGE[0]}
            max={10 ** ELL_G_RANGE[1]}
            log
          />
          <NumberField
            label="replicate sd $\sigma_f$"
            value={state.sf}
            onChange={(sf) => set({ sf })}
            min={0}
            max={1.5}
            step={0.01}
          />
          <NumberField
            label="replicate length-scale $\ell_f$"
            value={10 ** state.logEllF}
            onChange={(v) => set({ logEllF: snapLog(v, ELL_F_RANGE) })}
            min={10 ** ELL_F_RANGE[0]}
            max={10 ** ELL_F_RANGE[1]}
            log
          />
          <NumberField
            label="noise sd $\tau^{-1/2}$"
            value={state.sn}
            onChange={(sn) => set({ sn })}
            min={0.02}
            max={0.8}
            step={0.01}
          />
          <Button variant="outline" size="sm" onClick={fit}>
            Maximise marginal likelihood
          </Button>
        </>
      }
      readouts={[
        { label: '$\\ln p(\\hat{y})$', value: formatNumber(post.logMarginal) },
        {
          label: 'shared share $\\sigma_g^2/(\\sigma_g^2+\\sigma_f^2+\\tau^{-1})$',
          value: formatNumber(s2g / (s2g + s2f + s2n)),
        },
        {
          label: 'weight on own residual $\\sigma_f^2/(\\sigma_f^2+\\tau^{-1})$',
          value: formatNumber(s2f / (s2f + s2n)),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 380} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
