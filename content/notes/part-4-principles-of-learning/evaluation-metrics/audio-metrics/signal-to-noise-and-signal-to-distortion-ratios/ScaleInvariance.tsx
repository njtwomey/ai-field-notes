import { useCallback, useMemo, useState } from 'react'
import { scaleInvariantSdr, signalNoiseRatio } from 'omai-engine/metrics'
import { lstsq } from 'omai-engine/numerics/linalg'
import { Generator } from 'omai-engine/random'
import { dot, item, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, niceRange, padRange, unionRange, type Figure, type Range } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const N = 400
const T = Array.from({ length: N }, (_, n) => n)
// The reference is two tones; the interference a third; the noise is fixed per page load.
const REF = T.map((n) => Math.sin((2 * Math.PI * 5 * n) / N) + 0.5 * Math.sin((2 * Math.PI * 13 * n) / N))
const INTERFERENCE = T.map((n) => Math.sin((2 * Math.PI * 29 * n) / N + 0.7))
const NOISE = (() => {
  const g = new Generator(11)
  return T.map(() => item(g.normal([])))
})()
const GAINS = toFlat(linspace(0.05, 2, 80))
// The span of the reference and the interference, one row per sample.
const BASIS = REF.map((r, n) => [r, INTERFERENCE[n]])
const SHOWN = T.slice(0, 200)

const energy = (x: readonly number[]) => item(dot(x, x))
const db = (num: number, den: number) => 10 * Math.log10(num / Math.max(den, 1e-300))

function scores(g: number, a: number, b: number) {
  // The gain scales the whole estimate: a louder or quieter copy of the same separated signal.
  const est = T.map((n) => g * (REF[n] + a * INTERFERENCE[n] + b * NOISE[n]))
  const snr = signalNoiseRatio(REF, est).estimate.value
  // SI-SDR: project the estimate on the reference; everything else is error.
  const sisdr = scaleInvariantSdr(REF, est).estimate.value
  const alpha = item(dot(est, REF)) / energy(REF)
  const target = REF.map((v) => alpha * v)
  // BSS-eval-style split (gain-only distortion): project on span{reference, interference}; the rest is artefact.
  const [cs, ci] = toFlat(lstsq(BASIS, est))
  const proj = T.map((n) => cs * REF[n] + ci * INTERFERENCE[n])
  const interf = proj.map((v, n) => v - target[n])
  const artif = est.map((v, n) => v - proj[n])
  const sir = db(energy(target), energy(interf))
  const sar = db(energy(proj), energy(artif))
  return { est, alpha, target, snr, sisdr, sir, sar }
}

/** A range that only grows while the figure is open (aifn `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}
const fitOf = (values: readonly number[]): Range => niceRange(padRange(extentOf(values) ?? [-1, 1], 0.05))

/** SNR changes with the estimate's gain; SI-SDR does not, because it first rescales the reference to fit. */
export function ScaleInvariance() {
  const tk = useTokens()
  const { values, set } = useParams({ gain: 1, interference: 0.2, noise: 0.1 })
  const { gain, interference, noise } = values

  const s = useMemo(() => scores(gain, interference, noise), [gain, interference, noise])
  const curves = useMemo(() => {
    const rows = GAINS.map((g) => scores(g, interference, noise))
    return { snr: rows.map((r) => r.snr), sisdr: rows.map((r) => r.sisdr) }
  }, [interference, noise])

  const ampRange = useHeldRange(fitOf([...REF.slice(0, 200), ...s.est.slice(0, 200)]))
  const dbRange = useHeldRange(fitOf([...curves.snr, ...curves.sisdr]))

  const buildWaves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'reference s', x: SHOWN, y: REF.slice(0, 200), colour: tk.tab0, width: 2 },
            { name: 'estimate ŝ', x: SHOWN, y: s.est.slice(0, 200), colour: tk.tab1, width: 2 },
            {
              name: 'scaled target αs',
              x: SHOWN,
              y: s.target.slice(0, 200),
              colour: tk.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'sample', limits: [0, 199] }, y: { label: 'amplitude', limits: ampRange } },
      ),
    [s, ampRange, tk],
  )

  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'SNR', x: GAINS, y: curves.snr, colour: tk.tab0, width: 2 },
            { name: 'SI-SDR', x: GAINS, y: curves.sisdr, colour: tk.tab1, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'gain g', limits: [0.05, 2] }, y: { label: 'dB', limits: dbRange } },
      ),
    [curves, dbRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scale invariance"
      caption="The estimate is g·(s + a·interference + b·noise): a separated signal played back at gain g. SNR compares it with the reference as is, so a wrong gain counts as error and SNR peaks near g = 1. SI-SDR first finds the scale α that best fits the reference to the estimate and measures the error against αs, so it does not change with g at all. Drag the gain line, or raise the interference and noise to see both fall. SIR and SAR split the SI-SDR error into the interference part and the rest."
      controls={
        <>
          <NumberField
            label="gain g"
            value={gain}
            onChange={(v) => set({ gain: v })}
            min={0.05}
            max={2}
            step={0.01}
            slider={false}
          />
          <NumberField
            label="interference level a"
            value={interference}
            onChange={(v) => set({ interference: v })}
            min={0}
            max={1}
            step={0.01}
            slider={false}
          />
          <NumberField
            label="noise level b"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1}
            step={0.01}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'SNR (dB)', value: formatNumber(s.snr) },
        { label: 'SI-SDR (dB)', value: formatNumber(s.sisdr) },
        { label: 'α', value: formatNumber(s.alpha) },
        { label: 'SIR (dB)', value: formatNumber(s.sir) },
        { label: 'SAR (dB)', value: formatNumber(s.sar) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildWaves} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildGain}
          overlay={
            <DraggableLine
              axis="x"
              value={gain}
              onChange={(v) => set({ gain: v })}
              min={0.05}
              max={2}
              step={0.01}
              label="gain"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
