import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { estimatorMoments, passAtK, passAtKExact, passAtKPlugIn } from '../_shared/pass-at-k'

const clamp01 = (v: number) => Math.max(0, Math.min(1, v))

/** The unbiased and plug-in pass@k estimates from one problem's samples, and their mean and spread over repeated draws. */
export function PassAtK() {
  const t = useTokens()
  const { values, set } = useParams({ n: 10, c: 3, k: 5, p: 0.3 })
  const n = Math.max(1, Math.round(values.n))
  const c = Math.max(0, Math.min(n, Math.round(values.c)))
  const k = Math.max(1, Math.min(n, Math.round(values.k)))
  const { p } = values

  const ks = useMemo(() => Array.from({ length: n }, (_, i) => i + 1), [n])
  const estimates = useMemo(
    () => ({ unbiased: ks.map((j) => passAtK(n, c, j)), plugIn: ks.map((j) => passAtKPlugIn(n, c, j)) }),
    [ks, n, c],
  )
  const study = useMemo(() => {
    const m = ks.map((j) => estimatorMoments(n, p, j))
    return {
      truth: ks.map((j) => passAtKExact(p, j)),
      plugIn: m.map((s) => s.plugIn.mean),
      lower: m.map((s) => clamp01(s.unbiased.mean - s.unbiased.sd)),
      upper: m.map((s) => clamp01(s.unbiased.mean + s.unbiased.sd)),
      directLower: m.map((s) => clamp01(s.direct.mean - s.direct.sd)),
      directUpper: m.map((s) => clamp01(s.direct.mean + s.direct.sd)),
      at: estimatorMoments(n, p, k),
    }
  }, [ks, n, p, k])

  const buildSample = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unbiased estimate', x: ks, y: estimates.unbiased, colour: t.tab0, width: 2 },
            { name: 'plug-in $1 - (1 - c/n)^k$', x: ks, y: estimates.plugIn, colour: t.tab1, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'budget $k$', limits: [1, Math.max(2, n)] },
          y: { label: 'estimated pass@$k$', limits: [0, 1.02] },
        },
      ),
    [ks, estimates, n, t],
  )

  const buildDraws = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'direct estimate from $k$ samples, $\\pm 1$ sd',
              x: ks,
              lower: study.directLower,
              upper: study.directUpper,
              colour: t.muted,
              opacity: 0.15,
            },
            {
              name: 'unbiased estimate from $n$ samples, $\\pm 1$ sd',
              x: ks,
              lower: study.lower,
              upper: study.upper,
              colour: t.tab0,
              opacity: 0.25,
            },
          ]),
          lines([
            { name: 'true pass@$k$ = mean of the unbiased estimate', x: ks, y: study.truth, colour: t.fg, width: 2 },
            { name: 'mean of the plug-in estimate', x: ks, y: study.plugIn, colour: t.tab1, width: 2, dash: 'dashed' },
          ]),
          referenceLines({ x: [{ value: k, label: `$k$ = ${k}` }] }, { colour: t.muted, dash: 'dotted' }),
        ],
        {
          figure: fig,
          x: { label: 'budget $k$', limits: [1, Math.max(2, n)] },
          y: { label: 'pass@$k$ over repeated draws', limits: [0, 1.02] },
        },
      ),
    [ks, study, k, n, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Estimating pass@$k$"
      caption="Top: one problem with $n$ samples of which $c$ pass. The unbiased estimator $1 - \binom{n - c}{k} / \binom{n}{k}$ is the chance that $k$ samples drawn without replacement from the $n$ include a passing one; the plug-in estimate treats $c/n$ as the true pass rate and lies below it. Drag the vertical line to choose $k$. Bottom: if each sample passes with probability $p$, the count $c$ is binomial, and each estimator varies from one set of $n$ samples to the next. The unbiased estimator averages exactly to the true pass@$k$ (ink), the plug-in falls short of it, and both are far less variable than checking whether any of exactly $k$ samples passed (grey band)."
      controls={
        <>
          <NumberField
            label="samples $n$"
            value={n}
            onChange={(v) => set({ n: v, c: Math.min(values.c, v), k: Math.min(values.k, v) })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[10, 20, 100, 200]}
          />
          <NumberField
            label="passing samples $c$"
            value={c}
            onChange={(v) => set({ c: v })}
            min={0}
            max={n}
            step={1}
            integer
          />
          <NumberField
            label="pass probability $p$ of one sample"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.3, 0.6]}
          />
        </>
      }
      readouts={[
        { label: `unbiased pass@${k} from $c$ = ${c}`, value: formatNumber(passAtK(n, c, k)) },
        { label: 'plug-in estimate', value: formatNumber(passAtKPlugIn(n, c, k)) },
        { label: `true pass@${k} at $p$ = ${formatNumber(p)}`, value: formatNumber(passAtKExact(p, k)) },
        { label: 'mean of the plug-in', value: formatNumber(study.at.plugIn.mean) },
        {
          label: 'sd: unbiased / direct',
          value: `${formatNumber(study.at.unbiased.sd)} / ${formatNumber(study.at.direct.sd)}`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 240}
        narrowAspect={1.3}
        build={buildSample}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={k}
            onChange={(v) => set({ k: Math.max(1, Math.min(n, Math.round(v))) })}
            min={1}
            max={n}
            step={1}
            label="budget $k$"
          />
        }
      />
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={buildDraws} />
    </FigureFrame>
  )
}
