import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const X_MIN = -6
const X_MAX = 0
const N_POINTS = 241
const LOG_P = Array.from({ length: N_POINTS }, (_, i) => X_MIN + ((X_MAX - X_MIN) * i) / (N_POINTS - 1))
const X_RANGE: [number, number] = [X_MIN, X_MAX]
const Y_RANGE: [number, number] = [0, 1]

/** Population optimum of gBCE with sampling rate α and power β (β = 1 is plain BCE): βp / (βp + α(1 − p)). */
const predicted = (p: number, alpha: number, beta: number) => (beta * p) / (beta * p + alpha * (1 - p))

/** Sum of predicted probabilities over a catalogue whose true next-item distribution is Zipf, p_i ∝ 1/i. */
function zipfSum(n: number, alpha: number, beta: number) {
  let h = 0
  for (let i = 1; i <= n; i++) h += 1 / i
  let s = 0
  for (let i = 1; i <= n; i++) s += predicted(1 / (i * h), alpha, beta)
  return s
}

const pow10 = (v: number) => Math.round(10 ** v).toLocaleString('en-GB')
/** Read a typed number (commas allowed) and return it through `f`, or null when it is not a positive number. */
const parseVia = (f: (v: number) => number) => (text: string) => {
  const v = Number(text.replace(/,/g, ''))
  return text.trim() === '' || !Number.isFinite(v) || v <= 0 ? null : f(v)
}
const snap = (v: number) => Math.min(-0.01, Math.max(X_MIN, Number((Math.round(v / 0.01) * 0.01).toFixed(2))))

/**
 * The probability a model trained with binary cross-entropy and k uniform negatives assigns to an item, against the
 * item's true next-item probability, for plain BCE and for gBCE with calibration parameter t.
 */
export function OverconfidenceLab() {
  const tk = useTokens()
  const { values, set } = useParams({ logN: 4, logK: 0, t: 0.75, logP: -2 })
  const { logN, logK, t, logP } = values

  const n = Math.round(10 ** logN)
  const k = Math.min(2 ** logK, n - 1)
  const alpha = k / (n - 1)
  const beta = alpha * (t * (1 - 1 / alpha) + 1 / alpha)
  const p = 10 ** logP

  const curves = useMemo(() => {
    const ps = LOG_P.map((x) => 10 ** x)
    return { ps, bce: ps.map((v) => predicted(v, alpha, 1)), gbce: ps.map((v) => predicted(v, alpha, beta)) }
  }, [alpha, beta])

  const sums = useMemo(() => [zipfSum(n, alpha, 1), zipfSum(n, alpha, beta)], [n, alpha, beta])
  const logAlpha = Math.log10(alpha)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'calibrated, $q = p$',
              x: LOG_P,
              y: curves.ps,
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'BCE ($t = 0$)', x: LOG_P, y: curves.bce, colour: tk.tab0 },
            { name: 'gBCE', x: LOG_P, y: curves.gbce, colour: tk.tab1 },
          ]),
          points([
            {
              name: 'at $p$',
              x: [logP, logP],
              y: [predicted(p, alpha, 1), predicted(p, alpha, beta)],
              colour: tk.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
          ...(logAlpha > X_MIN ? [lines([{ x: [logAlpha, logAlpha], y: [0, 1], colour: tk.fg, width: 1 }])] : []),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10}$ true probability $p$', limits: X_RANGE },
          y: { label: 'predicted probability $q$', limits: Y_RANGE },
        },
      ),
    [curves, logP, p, alpha, beta, logAlpha, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Overconfidence from negative sampling"
      controls={
        <>
          <NumberField
            label="catalogue size $|I|$"
            value={logN}
            onChange={(v) => set({ logN: v })}
            min={2}
            max={6}
            step={0.1}
            format={pow10}
            parse={parseVia(Math.log10)}
          />
          <NumberField
            label="negatives per positive $k$"
            value={logK}
            onChange={(v) => set({ logK: v })}
            min={0}
            max={10}
            step={1}
            integer
            format={(v) => String(2 ** v)}
            parse={parseVia((v) => Math.round(Math.log2(v)))}
          />
          <NumberField label="calibration $t$" value={t} onChange={(v) => set({ t: v })} min={0} max={1} step={0.01} />
          <NumberField
            label="true probability $p$"
            value={logP}
            onChange={(v) => set({ logP: v })}
            min={X_MIN}
            max={-0.01}
            step={0.01}
            format={(v) => formatNumber(10 ** v)}
            parse={parseVia(Math.log10)}
          />
        </>
      }
      readouts={[
        { label: 'α', value: formatNumber(alpha) },
        { label: 'β', value: formatNumber(beta) },
        { label: 'q (BCE)', value: formatNumber(predicted(p, alpha, 1)) },
        { label: 'q (gBCE)', value: formatNumber(predicted(p, alpha, beta)) },
        { label: 'Zipf Σq (BCE)', value: formatNumber(sums[0]) },
        { label: 'Zipf Σq (gBCE)', value: formatNumber(sums[1]) },
      ]}
      caption="Each curve is the probability $q$ that a model converges to for an item, against the item's true next-item probability $p$ (log scale), when trained with binary cross-entropy on one positive and $k$ negatives drawn uniformly from the other items. The sampling rate is $\alpha = k / (|I| - 1)$, marked by the thin ink vertical line. Plain BCE (blue) gives $q = p / (p + \alpha(1 - p))$, which is close to 1 for every item with $p$ well above $\alpha$. gBCE (orange) raises the positive's sigmoid to the power $\beta = 1 - t(1 - \alpha)$; at $t = 1$ ($\beta = \alpha$) the model is calibrated and its curve meets the dashed grey diagonal $q = p$. Drag the vertical handle to move $p$; ink diamonds mark both models' $q$ there. The Zipf readouts sum $q$ over a catalogue whose true probabilities fall as $1/\text{rank}$; a calibrated model sums to 1."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab2}
            axis="x"
            value={logP}
            onChange={(v) => set({ logP: snap(v) })}
            min={X_MIN}
            max={-0.01}
            step={0.01}
            label="p"
          />
        }
      />
    </FigureFrame>
  )
}
