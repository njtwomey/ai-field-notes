import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { GRID_LINES, GRID_POINTS, ROWS, type BetaStudyInput, type BetaStudyResult } from '../_shared/beta-vae-study'
import { useLastResult } from '../_shared/figure'

const BETAS = [0.25, 1, 4, 16]
type BetaChoice = '0.25' | '1' | '4' | '16'
const CHOICES: { value: BetaChoice; label: string }[] = BETAS.map((b) => ({
  value: String(b) as BetaChoice,
  label: `$\\beta = ${b}$`,
}))
const LIMIT = 3.2
/** A latent coordinate whose mean KL is below this many nats is treated as unused. */
const UNUSED = 0.05

const fmt = (v: number | undefined) => (v === undefined || !Number.isFinite(v) ? '—' : formatNumber(v))

/** Split a flat k × 2 array into polylines of `per` points each. */
const polylines = (flat: readonly number[], per: number) =>
  Array.from({ length: Math.floor(flat.length / (2 * per)) }, (_, l) => ({
    x: Array.from({ length: per }, (_, i) => flat[2 * (l * per + i)] ?? 0),
    y: Array.from({ length: per }, (_, i) => flat[2 * (l * per + i) + 1] ?? 0),
  }))

/**
 * A β sweep of small VAEs with a two-dimensional latent on data made from two known factors. Left: the codes of the
 * selected run, with the images of the factor grid. Middle: rate against distortion for every β. Right: the mutual
 * information gap of each factor against β.
 */
export function BetaVaeExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ shown: '1' as BetaChoice, angle: 90, steps: 600, seed: 2 })
  const { angle, steps, seed } = values

  const input = useMemo((): BetaStudyInput => ({ betas: BETAS, angle, steps, seed }), [angle, steps, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, BetaStudyResult>({
        name: 'training',
        module: 'autoencoders/_shared/beta-vae-study',
        fn: 'sweep',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<BetaStudyResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = result?.input !== input
  const opacity = stale ? 0.4 : 1
  const pts = result?.points ?? []
  const shownIndex = BETAS.indexOf(Number(values.shown))
  const sel = pts[shownIndex]

  const buildLatent = useCallback(
    (fig: Figure) => {
      const per = GRID_POINTS.length
      const half = GRID_LINES.length
      const all = sel ? polylines(sel.grid, per) : []
      const along = all.slice(0, half)
      const across = all.slice(half)
      const codes = sel?.codes ?? []
      const n = Math.min(ROWS, Math.floor(codes.length / 2))
      return cartesian(
        [
          ...(n > 0
            ? [
                points([
                  {
                    name: 'codes of the training rows',
                    x: Array.from({ length: n }, (_, i) => codes[2 * i] ?? 0),
                    y: Array.from({ length: n }, (_, i) => codes[2 * i + 1] ?? 0),
                    colour: t.muted,
                    size: 3,
                    opacity: 0.35 * opacity,
                  },
                ]),
              ]
            : []),
          lines([
            ...along.map((l, i) => ({
              ...(i === 0 ? { name: '$v_1$ varies ($v_2$ fixed)' } : {}),
              ...l,
              colour: t.tab1,
              opacity,
            })),
            ...across.map((l, i) => ({
              ...(i === 0 ? { name: '$v_2$ varies ($v_1$ fixed)' } : {}),
              ...l,
              colour: t.tab2,
              opacity,
            })),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'code coordinate $z_1$', limits: [-LIMIT, LIMIT] },
          y: { label: 'code coordinate $z_2$', limits: [-LIMIT, LIMIT] },
        },
      )
    },
    [sel, opacity, t],
  )

  const buildFrontier = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'one VAE per $\\beta$',
              x: pts.map((p) => p.rate),
              y: pts.map((p) => p.distortion),
              colour: t.tab0,
              opacity,
            },
          ]),
          ...(pts.length > 0
            ? [
                points([
                  { x: pts.map((p) => p.rate), y: pts.map((p) => p.distortion), colour: t.tab0, size: 6, opacity },
                ]),
              ]
            : []),
          ...(sel
            ? [
                points([
                  {
                    name: `$\\beta = ${sel.beta}$`,
                    x: [sel.rate],
                    y: [sel.distortion],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'rate $R$ (nats)', limits: [0, 5] },
          y: { label: 'distortion $D$ (nats)', scale: 'log', limits: [0.1, 30] },
        },
      ),
    [pts, sel, opacity, t],
  )

  const buildMig = useCallback(
    (fig: Figure) => {
      const bs = pts.map((p) => p.beta)
      const factor = (k: number) => pts.map((p) => p.perFactor[k] ?? 0)
      return cartesian(
        [
          lines([
            ...(sel
              ? [
                  {
                    name: 'selected $\\beta$',
                    x: [sel.beta, sel.beta],
                    y: [0, 1],
                    colour: t.muted,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: 'factor $v_1$', x: bs, y: factor(0), colour: t.tab1, opacity },
            { name: 'factor $v_2$', x: bs, y: factor(1), colour: t.tab2, opacity },
          ]),
          ...(pts.length > 0
            ? [
                points([
                  { x: bs, y: factor(0), colour: t.tab1, size: 6, opacity },
                  { x: bs, y: factor(1), colour: t.tab2, size: 6, opacity },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'KL weight $\\beta$', scale: 'log', limits: [0.18, 22] },
          y: { label: 'mutual information gap', limits: [0, 1] },
        },
      )
    },
    [pts, sel, opacity, t],
  )

  const kl = sel?.klPerDim ?? []
  const active = kl.filter((v) => v >= UNUSED).length
  const c = sel?.correlation ?? []

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A $\beta$ sweep of trained VAEs on two known factors"
      caption={`Four VAEs with a two-dimensional latent, one per $\\beta$, trained for the same number of Adam steps on 400 points $x = v_1 u_1 + 0.6\\, v_2 u_2$ + noise, where the factors $v_1, v_2$ are uniform on $[-1, 1]$ and the unit vectors $u_1, u_2$ meet at the chosen angle. Left: the encoder means of the training rows (grey) and the images of the factor grid: orange lines vary $v_1$ with $v_2$ fixed, green lines vary $v_2$ with $v_1$ fixed. A disentangled code draws them parallel to the axes. Middle: rate against distortion (log scale) for the four runs, where the distortion is the squared error over $2\\sigma^2$ with $\\sigma = 0.1$, the negative log-likelihood up to a constant; the diamond is the selected $\\beta$. Right: the mutual information gap of each factor (orange $v_1$, green $v_2$), the normalised gap between the information the best and the second-best code coordinate carry about it, with the selected $\\beta$ dashed. With the defaults, $\\beta = 0.25$ gives a rotated, entangled grid; $\\beta = 1$ and 4 align it with the axes; $\\beta = 16$ sets the second coordinate to the prior and loses $v_2$. At 45° no $\\beta$ aligns the code with the factors, because the encoder finds the data's principal axes. Change the seed to see how much the result of one run depends on its initialisation.${
        job.phase === 'running' ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="show $\beta$"
            value={values.shown}
            options={CHOICES}
            onChange={(v) => set({ shown: v })}
            width="auto"
          />
          <NumberField
            label="angle between factor directions (°)"
            value={angle}
            onChange={(v) => set({ angle: v })}
            min={20}
            max={90}
            step={5}
            integer
            ladder={[45, 60, 90]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={2000}
            step={50}
            integer
            ladder={[250, 600, 1200]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'rate $R$ (nats)', value: fmt(sel?.rate) },
        { label: 'distortion $D$ (nats)', value: fmt(sel?.distortion) },
        { label: 'KL of $z_1, z_2$ (nats)', value: kl.length ? kl.map((v) => fmt(v)).join(', ') : '—' },
        { label: 'coordinates in use', value: sel ? active : '—' },
        {
          label: '$|\\mathrm{corr}(z_1, v_1)|, |\\mathrm{corr}(z_1, v_2)|$',
          value: c.length ? `${fmt(c[0])}, ${fmt(c[1])}` : '—',
        },
        {
          label: '$|\\mathrm{corr}(z_2, v_1)|, |\\mathrm{corr}(z_2, v_2)|$',
          value: c.length ? `${fmt(c[2])}, ${fmt(c[3])}` : '—',
        },
        { label: 'mutual information gap', value: fmt(sel?.mig) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart square build={buildLatent} />
        <ResponsiveChart square build={buildFrontier} />
        <ResponsiveChart square build={buildMig} />
      </div>
    </FigureFrame>
  )
}
