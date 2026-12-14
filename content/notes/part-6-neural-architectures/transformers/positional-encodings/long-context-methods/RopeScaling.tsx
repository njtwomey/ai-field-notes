import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  angleRangeRatio,
  ntkBase,
  pairAtRotations,
  ropeThetas,
  rotationsAtPair,
  rotationsWithin,
  scaledThetas,
  yarnLogitScale,
} from '../_shared/rope-scaling'

/** How position interpolation, NTK-aware scaling and YaRN change each rotary frequency, and which angles stay in range. */
export function RopeScaling() {
  const t = useTokens()
  const { values, set } = useParams({ dim: 128, base: 10000, trainLength: 4096, factor: 4, alpha: 1, beta: 32 })
  const options = useMemo(
    () => ({
      dim: values.dim,
      base: values.base,
      trainLength: values.trainLength,
      factor: Math.max(1, values.factor),
      alpha: values.alpha,
      beta: values.beta,
    }),
    [values.dim, values.base, values.trainLength, values.factor, values.alpha, values.beta],
  )
  const r = useMemo(() => {
    const theta = ropeThetas(options.dim, options.base)
    const pairs = theta.map((_, i) => i)
    const of = (k: 'none' | 'pi' | 'ntk' | 'yarn') => {
      const scaled = scaledThetas(k, options)
      return {
        multiplier: scaled.map((s, i) => s / (theta[i] ?? 1)),
        range: angleRangeRatio(scaled, options),
      }
    }
    const rotations = rotationsWithin(theta, options.trainLength)
    return {
      pairs,
      none: of('none'),
      pi: of('pi'),
      ntk: of('ntk'),
      yarn: of('yarn'),
      untouched: rotations.filter((v) => v >= options.beta).length,
      interpolated: rotations.filter((v) => v <= options.alpha).length,
    }
  }, [options])
  const last = r.pairs.length - 1
  const s = options.factor
  const ntkWorst = Math.max(...r.ntk.range)
  const ntkWorstPair = r.ntk.range.indexOf(ntkWorst)

  const buildMultiplier = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'position interpolation', x: r.pairs, y: r.pi.multiplier, colour: t.tab0, width: 2 },
            { name: 'NTK-aware', x: r.pairs, y: r.ntk.multiplier, colour: t.tab1, width: 2 },
            { name: 'YaRN', x: r.pairs, y: r.yarn.multiplier, colour: t.tab2, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          title: 'new frequency over old, per pair',
          x: { label: 'pair $i$ (fast to slow)', limits: [0, last] },
          y: { label: "$\\theta'_i / \\theta_i$", scale: 'log', limits: [1 / (1.5 * s), 1.5] },
        },
      ),
    [r, last, s, t],
  )

  const buildRange = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'no scaling', x: r.pairs, y: r.none.range, colour: t.muted, dash: 'dashed', width: 1.5 },
            { name: 'position interpolation', x: r.pairs, y: r.pi.range, colour: t.tab0, width: 2 },
            { name: 'NTK-aware', x: r.pairs, y: r.ntk.range, colour: t.tab1, width: 2 },
            { name: 'YaRN', x: r.pairs, y: r.yarn.range, colour: t.tab2, width: 2.5, dash: 'dotted' },
          ]),
        ],
        {
          figure: fig,
          title: `angle range at ${formatNumber(Math.round(s * options.trainLength))} tokens over the trained range`,
          x: { label: 'pair $i$ (fast to slow)', limits: [0, last] },
          y: { label: 'range ratio (1 = no new angles)', scale: 'log', limits: [0.8, Math.max(1.5, 1.3 * s)] },
        },
      ),
    [r, last, s, options.trainLength, t],
  )

  const alphaAt = pairAtRotations(options.alpha, options.dim, options.base, options.trainLength)
  const betaAt = pairAtRotations(options.beta, options.dim, options.base, options.trainLength)
  const toRotations = (i: number) => rotationsAtPair(i, options.dim, options.base, options.trainLength)
  const round2 = (v: number) => Number(v.toPrecision(2))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rescaling rotary frequencies for a longer context"
      purpose="Compare how position interpolation, NTK-aware scaling and YaRN change each rotary frequency when a model trained on $L$ tokens is run on $s$ times as many."
      caption={`Each of the $d/2$ rotary pairs turns by $\\theta_i = b^{-2i/d}$ radians per token. Left: the factor by which each method multiplies $\\theta_i$; a factor below 1 squeezes neighbouring tokens closer in angle. Position interpolation divides every frequency by $s$. NTK-aware scaling raises the base to $b \\cdot s^{d/(d-2)}$, which leaves pair 0 alone and divides the last pair by $s$. YaRN leaves pairs that turn more than $\\beta$ times in $L$ tokens alone, divides pairs that turn fewer than $\\alpha$ times by $s$, and blends linearly in between. Right: the range of angles a pair reaches over the long context, divided by the range it reached in training (both capped at one full turn). Above 1, the pair meets angles it never saw. Without scaling the slow pairs reach up to $s$ times their trained range. Position interpolation and YaRN stay at 1; NTK-aware scaling overshoots in the slow-middle pairs. Drag the vertical lines $\\alpha$ and $\\beta$ on the left panel to move YaRN's boundaries.`}
      controls={
        <>
          <NumberField
            label="extension factor $s$"
            value={values.factor}
            onChange={(v) => set({ factor: v })}
            min={1}
            max={64}
            log
            ladder={[2, 4, 8, 32]}
          />
          <NumberField
            label="training length $L$"
            value={values.trainLength}
            onChange={(v) => set({ trainLength: v })}
            min={256}
            max={131072}
            integer
            log
            ladder={[2048, 4096, 8192]}
          />
          <NumberField
            label="head width $d$"
            value={values.dim}
            onChange={(v) => set({ dim: v })}
            min={16}
            max={256}
            step={16}
            integer
          />
          <NumberField
            label="base $b$"
            value={values.base}
            onChange={(v) => set({ base: v })}
            min={100}
            max={10_000_000}
            log
            ladder={[10_000, 500_000]}
            format={(v) => Math.round(v).toLocaleString()}
          />
          <NumberField
            label="YaRN $\alpha$ (rotations)"
            value={values.alpha}
            onChange={(v) => set({ alpha: Math.min(v, values.beta / 1.1) })}
            min={0.05}
            max={64}
            log
          />
          <NumberField
            label="YaRN $\beta$ (rotations)"
            value={values.beta}
            onChange={(v) => set({ beta: Math.max(v, values.alpha * 1.1) })}
            min={0.1}
            max={1024}
            log
          />
        </>
      }
      readouts={[
        { label: 'extended length $sL$', value: formatNumber(Math.round(s * options.trainLength)) },
        { label: "NTK-aware base $b'$", value: Math.round(ntkBase(options.dim, options.base, s)).toLocaleString() },
        {
          label: 'NTK-aware worst range ratio',
          value: `${formatNumber(ntkWorst, { digits: 3 })} (pair ${ntkWorstPair})`,
        },
        {
          label: 'YaRN pairs kept / blended / divided by $s$',
          value: `${r.untouched} / ${r.pairs.length - r.untouched - r.interpolated} / ${r.interpolated}`,
        },
        { label: 'YaRN logit multiplier $1/t$', value: formatNumber(yarnLogitScale(s), { digits: 3 }) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.25}
          build={buildMultiplier}
          overlay={
            <>
              <DraggableLine
                colour={t.tab3}
                axis="x"
                value={Math.min(last, Math.max(0, betaAt))}
                onChange={(i) => set({ beta: Math.max(round2(toRotations(i)), values.alpha * 1.1) })}
                min={0}
                max={last}
                label="$\beta$"
              />
              <DraggableLine
                colour={t.tab3}
                axis="x"
                value={Math.min(last, Math.max(0, alphaAt))}
                onChange={(i) => set({ alpha: Math.min(round2(toRotations(i)), values.beta / 1.1) })}
                min={0}
                max={last}
                label="$\alpha$"
              />
            </>
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildRange} />
      </div>
    </FigureFrame>
  )
}
