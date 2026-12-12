/**
 * Bode plot and stability margins of three open loops (omai-engine/systems `tf`, `bode`, `stabilityMargins`). The
 * delayed loop K e^{−0.5s}/(s + 1) is the rational part times a pure delay (omai's `tf` has no delay): the delay leaves
 * |L| alone and adds −ωτ to the phase, so its margins are read off the exact delayed phase (`brentq` at each
 * −180° − 360°k crossing, the gain margin closest to 0 dB).
 */
import { brentq } from 'omai-engine/numerics/roots'
import { bode, evalfr, type Lti, stabilityMargins, tf } from 'omai-engine/systems'
import { imag, item, real, toFlat } from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  ControlPanel,
  Equation,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const fmt = (v: number) => formatNumber(v)
const DEG = 180 / Math.PI

// ── Bode plot and stability margins ──────────────────────────────────────────────────────────────────────────────────

type LoopName = 'third' | 'lag' | 'delay'
const LOOPS: Record<LoopName, { label: string; num: number[]; den: number[]; delay: number; k: number }> = {
  third: { label: 'K / (s(s + 1)(s + 2))', num: [1], den: [1, 3, 2, 0], delay: 0, k: 2 },
  lag: { label: 'K / (s + 1)³', num: [1], den: [1, 3, 3, 1], delay: 0, k: 4 },
  delay: { label: 'K e^{−0.5s} / (s + 1)', num: [1], den: [1, 1], delay: 0.5, k: 1.5 },
}
const LOOP_OPTIONS = (Object.keys(LOOPS) as LoopName[]).map((value) => ({ value, label: LOOPS[value].label }))
const W = Array.from({ length: 600 }, (_, i) => 10 ** (-2 + (4 * i) / 599))
const W_RANGE: [number, number] = [W[0] ?? 0.01, W[W.length - 1] ?? 100]

/**
 * The margins of the loop L0(s) e^{−τs}: gain and phase margins (ratio, dB, degrees), their crossovers and the delay
 * margin (0 when the phase margin is not positive). A rational loop takes `stabilityMargins` as it is; with a delay, |L|
 * is unchanged, so the gain crossover is L0's and the phase there drops by ωτ, and the gain margin is read at every
 * crossing of −180° − 360°k by the delayed phase, keeping the one closest to 0 dB.
 */
function delayedMargins(L0: Lti, tau: number, phase: readonly number[]) {
  const m0 = stabilityMargins(L0)
  const delayMargin = (pm: number, wgc: number) =>
    Number.isFinite(pm) ? (pm > 0 ? pm / DEG / wgc : 0) : Number.POSITIVE_INFINITY
  if (tau === 0)
    return {
      gainMargin: m0.gm,
      gainMarginDb: 20 * Math.log10(m0.gm),
      phaseMargin: m0.pm,
      phaseCrossover: m0.wpc,
      gainCrossover: m0.wgc,
      delayMargin: delayMargin(m0.pm, m0.wgc),
    }
  // The delayed phase in degrees on the branch nearest `near` (the unwrapped grid phase), so Brent's method sees no jump.
  const total = (w: number, near: number) => {
    const h = evalfr(L0, { re: 0, im: w })
    const a = Math.atan2(item(imag(h)), item(real(h))) * DEG - w * tau * DEG
    return a + 360 * Math.round((near - a) / 360)
  }
  let best = { gm: Number.POSITIVE_INFINITY, wpc: Number.NaN }
  for (let i = 1; i < W.length; i++) {
    const p0 = phase[i - 1] ?? 0
    const p1 = phase[i] ?? 0
    const a = Math.floor((p0 + 180) / 360)
    const b = Math.floor((p1 + 180) / 360)
    if (a === b) continue
    const level = -180 + 360 * Math.max(a, b)
    const wpc = brentq((w) => total(w, (p0 + p1) / 2) - level, W[i - 1] ?? 0, W[i] ?? 0).root
    const h = evalfr(L0, { re: 0, im: wpc })
    const gm = 1 / Math.hypot(item(real(h)), item(imag(h)))
    if (Math.abs(Math.log(gm)) < Math.abs(Math.log(best.gm))) best = { gm, wpc }
  }
  const raw = Number.isFinite(m0.wgc) ? m0.pm - m0.wgc * tau * DEG : Number.POSITIVE_INFINITY
  const pm = Number.isFinite(raw) ? ((((raw + 180) % 360) + 360) % 360) - 180 : raw
  return {
    gainMargin: best.gm,
    gainMarginDb: 20 * Math.log10(best.gm),
    phaseMargin: pm,
    phaseCrossover: best.wpc,
    gainCrossover: m0.wgc,
    delayMargin: delayMargin(pm, m0.wgc),
  }
}

export function BodeMarginsSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ loop: 'third' as LoopName, logK: Math.log10(LOOPS.third.k) })
  const which = values.loop
  const logK = values.logK
  const L = useMemo(
    () =>
      tf(
        LOOPS[which].num.map((v) => v * 10 ** logK),
        LOOPS[which].den,
      ),
    [which, logK],
  )
  const tau = LOOPS[which].delay
  const b = useMemo(() => bode(L, W), [L])
  const db = useMemo(() => toFlat(b.mag), [b])
  // The delay adds −ωτ to the unwrapped phase.
  const phase = useMemo(() => toFlat(b.phase).map((p, i) => p - (W[i] ?? 0) * tau * DEG), [b, tau])
  const m = useMemo(() => delayedMargins(L, tau, phase), [L, tau, phase])
  const gmDb = m.gainMarginDb
  const hasGm = Number.isFinite(m.phaseCrossover)
  const hasPm = Number.isFinite(m.gainCrossover)
  const magRange = useHeldRange(padRange(extentOf([...db, 0]) ?? [-1, 1], 0.05), which)
  const phRange = useHeldRange(padRange(extentOf([...phase, -180]) ?? [-1, 1], 0.05), which)
  const buildMag = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [0] }, { colour: t.muted, dash: 'solid' }),
          lines([
            { name: '|L(jω)| (dB)', x: W, y: db, colour: t.tab0 },
            ...(hasGm
              ? [
                  {
                    name: 'gain margin',
                    x: [m.phaseCrossover, m.phaseCrossover],
                    y: [-gmDb, 0],
                    colour: t.tab3,
                    width: 3,
                    markers: true,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'ω (rad/s)', scale: 'log', limits: W_RANGE },
          y: { label: 'dB', limits: magRange },
        },
      ),
    [db, hasGm, m.phaseCrossover, gmDb, magRange, t],
  )
  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [-180] }, { colour: t.muted, dash: 'solid' }),
          lines([
            { name: '∠L(jω) (°)', x: W, y: phase, colour: t.tab1 },
            ...(hasPm
              ? [
                  {
                    name: 'phase margin',
                    x: [m.gainCrossover, m.gainCrossover],
                    y: [-180, m.phaseMargin - 180],
                    colour: t.tab4,
                    width: 3,
                    markers: true,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'ω (rad/s)', scale: 'log', limits: W_RANGE },
          y: { label: 'degrees', limits: phRange },
        },
      ),
    [phase, hasPm, m.gainCrossover, m.phaseMargin, phRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gain and phase margins on the Bode plot"
      purpose="The gain margin is how far |L| sits below 0 dB where the phase reaches −180°, and the phase margin how far the phase sits above −180° where |L| = 0 dB; raising the gain K shrinks both."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="open loop" columns={2}>
            <Select
              label="open loop L(s)"
              value={which}
              options={LOOP_OPTIONS}
              onChange={(v) => set({ loop: v, logK: Math.log10(LOOPS[v].k) })}
            />
            <NumberField
              label="log₁₀ gain K"
              value={logK}
              onChange={(v) => set({ logK: v })}
              min={-1}
              max={1.5}
              step={0.02}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'K', value: fmt(10 ** logK) },
        { label: 'phase crossover ω_pc', value: hasGm ? fmt(m.phaseCrossover) : 'none' },
        { label: 'gain crossover ω_gc', value: hasPm ? fmt(m.gainCrossover) : 'none' },
        { label: 'delay margin', value: Number.isFinite(m.delayMargin) ? `${fmt(m.delayMargin)} s` : '∞' },
        { label: 'closed loop', value: m.gainMargin > 1 && m.phaseMargin > 0 ? 'stable' : 'unstable' },
      ]}
      caption="The coloured vertical segments are the margins: on the magnitude panel from |L| up to 0 dB at the phase crossover, on the phase panel from −180° up to ∠L at the gain crossover. A negative margin (segment pointing the other way) means the unity-feedback loop is unstable. The delay adds −ωτ to the phase without changing the magnitude."
    >
      <div className="flex flex-col gap-2">
        <Equation>
          {tex`\text{GM} = -20\log_{10}|L(j\omega_{pc})| = ${live(hasGm ? fmt(gmDb) : '\\infty', { strong: true })}\,\text{dB}, \qquad \text{PM} = 180^\circ + \angle L(j\omega_{gc}) = ${live(Number.isFinite(m.phaseMargin) ? fmt(m.phaseMargin) : '\\infty', { strong: true })}^\circ`}
        </Equation>
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildMag} group="bode-margins" />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildPhase} group="bode-margins" />
      </div>
    </FigureFrame>
  )
}
