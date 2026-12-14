import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtr } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { sampleBinomial, twoProportionZ } from '../../_shared/ab'

const SRM_ALPHA = 0.001
/** 1 − Φ(z) loses all precision below about 1e-16, so smaller p-values are shown as this floor. */
const P_FLOOR = 1e-16
const LOSS_MAX = 0.3
const LOSSES = Array.from({ length: 61 }, (_, i) => (LOSS_MAX * i) / 60)

/** χ² goodness-of-fit test of observed arm sizes against an even split. With one degree of freedom χ² = z². */
function srmTest(na: number, nb: number): { chi2: number; p: number } {
  const chi2 = (na - nb) ** 2 / (na + nb)
  return { chi2, p: 2 * (1 - item(ndtr(Math.sqrt(chi2)))) }
}

/** Whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): [number, number] {
  const pos = values.filter((v) => v > 0 && Number.isFinite(v))
  if (pos.length === 0) return [1e-3, 1]
  return [10 ** Math.floor(Math.log10(Math.min(...pos))), 10 ** Math.ceil(Math.log10(Math.max(...pos)))]
}

/**
 * Both arms get the same page quality for everyone except slow-connection users in B, a share of whom leave before
 * being logged. The true effect is zero. Losing them shrinks arm B (a sample ratio mismatch) and removes low
 * converters from it, so B looks better than it is.
 */
export function SrmSimulator() {
  const t = useTokens()
  const { values, set } = useParams({
    assigned: 100000,
    loss: 0.2,
    slowShare: 0.3,
    slowRate: 0.04,
    fastRate: 0.12,
    seed: 1,
  })
  const { assigned, loss, slowShare, slowRate, fastRate, seed } = values

  // Expected values as a function of the loss rate: the bias in B − A and the SRM p-value.
  const curves = useMemo(() => {
    const rateA = slowShare * slowRate + (1 - slowShare) * fastRate
    const at = (l: number) => {
      const kept = slowShare * (1 - l)
      const nb = assigned * (kept + 1 - slowShare)
      const rateB = (kept * slowRate + (1 - slowShare) * fastRate) / (kept + 1 - slowShare)
      return { bias: rateB - rateA, srmP: Math.max(srmTest(assigned, nb).p, P_FLOOR) }
    }
    const vs = LOSSES.map(at)
    const x = LOSSES.map((l) => 100 * l)
    return { x, bias: vs.map((v) => 100 * v.bias), srm: vs.map((v) => v.srmP) }
  }, [assigned, slowShare, slowRate, fastRate])

  const r = useMemo(() => {
    const draws = new Generator(keyFromPath(0, seed))
    const uniform = () => item(draws.uniform([]))
    const slowA = sampleBinomial(assigned, slowShare, uniform)
    const slowB = sampleBinomial(assigned, slowShare, uniform)
    const keptSlowB = sampleBinomial(slowB, 1 - loss, uniform)
    const na = assigned
    const nb = keptSlowB + (assigned - slowB)
    const xa = sampleBinomial(slowA, slowRate, uniform) + sampleBinomial(assigned - slowA, fastRate, uniform)
    const xb = sampleBinomial(keptSlowB, slowRate, uniform) + sampleBinomial(assigned - slowB, fastRate, uniform)
    return { na, nb, srm: srmTest(na, nb), ab: twoProportionZ(xa, na, xb, nb, 0.05) }
  }, [assigned, slowShare, slowRate, fastRate, loss, seed])

  const xLimits: [number, number] = [0, 100 * LOSS_MAX]
  const biasY = useHeldRange(fitRange([...curves.bias, 100 * r.ab.ci[0], 100 * r.ab.ci[1], 0], [0, 1], 0.04))
  const buildBias = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'expected bias', x: curves.x, y: curves.bias, colour: t.tab1, width: 2 },
            {
              x: [100 * loss, 100 * loss, NaN, 0, 100 * LOSS_MAX],
              y: [100 * r.ab.ci[0], 100 * r.ab.ci[1], NaN, 0, 0],
              colour: t.muted,
              width: 1,
            },
          ]),
          points([
            {
              name: 'this experiment',
              x: [100 * loss],
              y: [100 * r.ab.diff],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'slow users lost from B (%)', limits: xLimits },
          y: { label: 'reported B − A (pp)', limits: biasY },
        },
      ),
    [curves, loss, r.ab, biasY, t],
  )

  const srmY = useHeldRange(decades([...curves.srm, SRM_ALPHA, Math.max(r.srm.p, P_FLOOR)]))
  const buildSrm = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'expected SRM p-value', x: curves.x, y: curves.srm, colour: t.tab0, width: 2 },
            {
              name: `SRM threshold ($p = ${SRM_ALPHA}$)`,
              x: [0, 100 * LOSS_MAX],
              y: [SRM_ALPHA, SRM_ALPHA],
              colour: t.tab2,
              dash: 'dashed',
              width: 2,
            },
          ]),
          points([
            {
              name: 'this experiment',
              x: [100 * loss],
              y: [Math.max(r.srm.p, P_FLOOR)],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'slow users lost from B (%)', limits: xLimits },
          y: { label: 'SRM p-value', scale: 'log', limits: srmY },
        },
      ),
    [curves, loss, r.srm.p, srmY, t],
  )

  const lossLine = (
    <DraggableLine
      colour={t.tab3}
      axis="x"
      value={100 * loss}
      onChange={(x) => set({ loss: Math.min(LOSS_MAX, Math.max(0, Math.round(x / 0.5) * 0.005)) })}
      min={0}
      max={100 * LOSS_MAX}
      step={0.5}
      label="loss"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Lost users, false wins"
      caption="The new page in arm B is exactly as good as the old one, but it loads slowly, and a share of slow-connection users leave before they are logged. Left: the lift that the A/B test then reports, against the loss rate, with this experiment's 95% interval; the true lift is zero. Right: the sample-ratio test's p-value on a log scale. Drag the line labelled loss. The ratio test flags the problem at losses too small to bias the result visibly."
      controls={
        <>
          <NumberField
            label="users assigned per arm"
            value={assigned}
            onChange={(v) => set({ assigned: v })}
            min={10000}
            max={500000}
            step={10000}
            integer
          />
          <NumberField
            label="loss of slow users in B"
            value={loss}
            onChange={(v) => set({ loss: v })}
            min={0}
            max={LOSS_MAX}
            step={0.005}
          />
          <NumberField
            label="share of slow users"
            value={slowShare}
            onChange={(v) => set({ slowShare: v })}
            min={0.05}
            max={0.6}
            step={0.05}
          />
          <NumberField
            label="slow users' conversion"
            value={slowRate}
            onChange={(v) => set({ slowRate: v })}
            min={0.01}
            max={0.2}
            step={0.01}
          />
          <NumberField
            label="fast users' conversion"
            value={fastRate}
            onChange={(v) => set({ fastRate: v })}
            min={0.01}
            max={0.3}
            step={0.01}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'logged A, B', value: `${r.na.toLocaleString()}, ${r.nb.toLocaleString()}` },
        { label: 'B share', value: `${((100 * r.nb) / (r.na + r.nb)).toFixed(2)}%` },
        {
          label: 'SRM χ², p',
          value: `${formatNumber(r.srm.chi2)}, ${r.srm.p < P_FLOOR ? '< 1e-16' : formatNumber(r.srm.p)}`,
        },
        { label: 'reported lift', value: `${(100 * r.ab.diff).toFixed(2)} pp` },
        { label: 'A/B p-value', value: formatNumber(r.ab.p) },
        { label: 'true lift', value: '0 pp' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 300} build={buildBias} overlay={lossLine} />
        <ResponsiveChart aspect={360 / 300} build={buildSrm} overlay={lossLine} />
      </div>
    </FigureFrame>
  )
}
