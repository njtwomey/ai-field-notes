import { useMemo } from 'react'
import { FigureFrame, Select, useParams, useTokens } from 'omai-render/react'

type PipelineDesign = 'valid' | 'global_clean' | 'manual_test_clean'

const PIPELINE_DESIGN_OPTIONS: { value: PipelineDesign; label: string }[] = [
  { value: 'valid', label: 'rigorous pipeline (fit on train, frozen at serving)' },
  { value: 'global_clean', label: 'global cleaning leakage (clean before split)' },
  { value: 'manual_test_clean', label: 'manual test set cleaning (hand-edited test)' },
]

export function CleaningEvaluationFlowExplorer() {
  const { values, set } = useParams({ pipelineDesign: 'valid' as PipelineDesign })
  const t = useTokens()

  const results = useMemo(() => {
    if (values.pipelineDesign === 'valid') {
      return {
        trainCleaning: 'Automated rules fitted strictly on training partition',
        testCleaning: 'Frozen pipeline transforms raw test features automatically',
        servingCleaning: 'Identical frozen pipeline deployed in production API',
        testScore: '84.2% Accuracy (unbiased & honest)',
        prodScore: '83.9% Accuracy (matches test expectation)',
        optimismGap: '+0.3% (negligible)',
        status: 'Valid & Production-Ready',
        isSound: true,
      }
    }

    if (values.pipelineDesign === 'global_clean') {
      return {
        trainCleaning: 'Imputation & outlier thresholds fitted on full pooled dataset',
        testCleaning: 'Contaminated by training statistics during pooled pre-processing',
        servingCleaning: 'Inference crashes or drifts without pooled global statistics',
        testScore: '92.8% Accuracy (falsely optimistic)',
        prodScore: '71.4% Accuracy (severe real-world collapse)',
        optimismGap: '+21.4% (catastrophic leakage bias)',
        status: 'Flawed (Data Leakage)',
        isSound: false,
      }
    }

    // Manual test set cleaning:
    return {
      trainCleaning: 'Cleaned via ad-hoc scripts and outlier removal',
      testCleaning: 'Human analysts manually repaired or deleted difficult test anomalies',
      servingCleaning: 'Live API receives raw un-sanitized edge cases without human repair',
      testScore: '95.1% Accuracy (evaluates artificial clean world)',
      prodScore: '68.0% Accuracy (fails on real-world raw inputs)',
      optimismGap: '+27.1% (support truncation bias)',
      status: 'Flawed (Support Truncation)',
      isSound: false,
    }
  }, [values.pipelineDesign])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Impact of data cleaning protocols on evaluation validity and production performance"
      caption="What each cleaning protocol, chosen with the selector, does at three stages (training, the test features and the production API), with illustrative test and production accuracies in the readouts. Fitting the cleaning on the training data and freezing it gives a test accuracy within 0.3 points of production. Cleaning before the split leaks test statistics into training: 92.8% on test, 71.4% in production. Hand-editing the test set evaluates a cleaner world than production sees: 95.1% on test, 68.0% in production."
      exportFormats={[]}
      controls={
        <>
          <Select
            label="cleaning & evaluation protocol"
            value={values.pipelineDesign}
            options={PIPELINE_DESIGN_OPTIONS}
            onChange={(v) => set({ pipelineDesign: v })}
          />
        </>
      }
      readouts={[
        { label: 'protocol integrity', value: results.status },
        { label: 'reported test metric', value: results.testScore },
        { label: 'live production score', value: results.prodScore },
        { label: 'optimism bias gap', value: results.optimismGap },
      ]}
    >
      <div style={{ padding: '14px 16px', fontSize: '13px', lineHeight: 1.5 }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
          <thead>
            <tr style={{ borderBottom: '2px solid rgba(128,128,128,0.3)', fontWeight: 600 }}>
              <th style={{ padding: '6px 8px' }}>Lifecycle Stage</th>
              <th style={{ padding: '6px 8px' }}>Execution Protocol</th>
            </tr>
          </thead>
          <tbody>
            <tr style={{ borderBottom: '1px solid rgba(128,128,128,0.15)' }}>
              <td style={{ padding: '6px 8px', fontWeight: 600 }}>Training Set Clean</td>
              <td style={{ padding: '6px 8px' }}>{results.trainCleaning}</td>
            </tr>
            <tr style={{ borderBottom: '1px solid rgba(128,128,128,0.15)' }}>
              <td style={{ padding: '6px 8px', fontWeight: 600 }}>Test Evaluation Features</td>
              <td style={{ padding: '6px 8px' }}>{results.testCleaning}</td>
            </tr>
            <tr style={{ borderBottom: '1px solid rgba(128,128,128,0.15)' }}>
              <td style={{ padding: '6px 8px', fontWeight: 600 }}>Production Serving API</td>
              <td style={{ padding: '6px 8px' }}>{results.servingCleaning}</td>
            </tr>
            <tr style={{ borderBottom: '1px solid rgba(128,128,128,0.15)' }}>
              <td style={{ padding: '6px 8px', fontWeight: 600 }}>Generalisation Gap</td>
              <td
                style={{
                  padding: '6px 8px',
                  fontWeight: 600,
                  color: results.isSound ? t.tab2 : t.tab7,
                }}
              >
                {results.optimismGap} {results.isSound ? '(Reliable)' : '(Unreliable / Severe Overfitting)'}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </FigureFrame>
  )
}
