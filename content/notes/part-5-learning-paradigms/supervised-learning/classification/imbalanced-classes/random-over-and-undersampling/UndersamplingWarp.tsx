import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { expit, logit } from '../_shared/binormal'

const P = toFlat(linspace(0.0005, 0.9995, 400))
const Z = toFlat(linspace(-8, 8, 161))
const snapP = (v: number) => Number((Math.round(Math.min(0.999, Math.max(0.001, v)) / 0.001) * 0.001).toFixed(3))

/** Posterior after keeping each negative with probability β: p' = p / (p + β(1 − p)). */
const warp = (p: number, beta: number) => p / (p + beta * (1 - p))
/** The inverse map, which recovers the original posterior. */
const unwarp = (q: number, beta: number) => (beta * q) / (beta * q - q + 1)

/**
 * The map from the true posterior p to the posterior p' learnt after random undersampling of the majority class, on
 * probability axes or on log-odds axes, where it is a straight line shifted up by −log β.
 */
export function UndersamplingWarp() {
  const t = useTokens()
  const { values, set } = useParams({ beta: 0.1, p: 0.2, logOdds: false as boolean })
  const { beta, p, logOdds } = values

  const q = warp(p, beta)
  const pEquivalent = beta / (1 + beta)

  const curve = useMemo(
    () => (logOdds ? { x: Z, y: Z.map((z) => z - Math.log(beta)) } : { x: P, y: P.map((v) => warp(v, beta)) }),
    [logOdds, beta],
  )
  const mx = logOdds ? logit(p) : p
  const my = logOdds ? logit(q) : q

  const build = useCallback(
    (fig: Figure) => {
      const identity = logOdds ? [-8, 8] : [0, 1]
      return cartesian(
        [
          lines([
            {
              name: 'no resampling ($\\beta = 1$)',
              x: identity,
              y: identity,
              dash: 'dashed',
              colour: t.muted,
              width: 1,
              opacity: 0.7,
            },
            { name: 'after undersampling', x: curve.x, y: curve.y, colour: t.tab0 },
          ]),
          ...(!logOdds
            ? [referenceLines({ y: [{ value: 0.5, label: "$p' = 0.5$" }] }, { colour: t.muted, dash: 'dashed' })]
            : []),
          points([{ name: 'example', x: [mx], y: [my], colour: t.fg, symbol: 'diamond', size: 16 }]),
        ],
        {
          figure: fig,
          x: { label: logOdds ? 'logit $p$' : 'true posterior $p$', limits: logOdds ? [-8, 8] : [0, 1] },
          y: {
            label: logOdds ? "logit $p'$" : "posterior after undersampling $p'$",
            limits: logOdds ? [-8, 13] : [0, 1],
          },
        },
      )
    },
    [logOdds, curve, mx, my, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Undersampling warps the posterior"
      caption="Keep every positive and each negative with probability $\beta$. A model fitted to the undersampled data learns $p'$ instead of the true posterior $p$. Drag the vertical line to pick an example's true posterior. On probability axes the warp is a steep curve for small $\beta$; on log-odds axes it is the identity shifted up by $-\log\beta$, which is why a single subtraction undoes it."
      controls={
        <>
          <NumberField
            label="fraction of negatives kept $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={0.01}
            max={1}
            step={0.01}
          />
          <NumberField
            label="true posterior $p$"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0.001}
            max={0.999}
            step={0.001}
          />
          <Toggle label="log-odds axes" value={logOdds} onChange={(v) => set({ logOdds: v })} />
        </>
      }
      readouts={[
        { label: '$p$', value: formatNumber(p) },
        { label: "$p'$ after undersampling", value: formatNumber(q) },
        { label: "corrected $\\beta p' / (\\beta p' - p' + 1)$", value: formatNumber(unwarp(q, beta)) },
        { label: 'log-odds shift $-\\log\\beta$', value: formatNumber(-Math.log(beta)) },
        { label: "$p' = 0.5$ is $p$ =", value: formatNumber(pEquivalent) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={mx}
            min={logOdds ? -8 : 0}
            max={logOdds ? 8 : 1}
            label="true posterior"
            onChange={(x) => set({ p: snapP(logOdds ? expit(x) : x) })}
          />
        }
      />
    </FigureFrame>
  )
}
