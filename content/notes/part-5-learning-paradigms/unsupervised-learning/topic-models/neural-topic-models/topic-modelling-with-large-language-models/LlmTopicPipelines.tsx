import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import { llmTopicSpec } from '../_shared/specs'

/** The two ways a language model enters topic modelling: as encoder and namer, or as the clusterer itself. */
export function LlmTopicPipelines() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Two pipelines for topic modelling with a language model"
      caption="Top: an encoder embeds every document, the embeddings are clustered, and a language model reads each cluster's keywords and a few representative documents and writes a name. The clusters are fixed before the model writes anything. Bottom: TopicGPT. A language model reads a random sample one document at a time and either reuses a topic from its growing list or adds a new one; near-duplicate topics are merged and rare ones dropped; the model then assigns every document to a topic and quotes the passage that supports it. Here the model decides what the topics are."
    >
      <Diagram
        spec={llmTopicSpec}
        ariaLabel="Two pipelines. Embed, cluster, label: documents to encoder to UMAP and HDBSCAN to keywords and representative documents to a language model that names each cluster. Prompt, merge, assign: a random sample to a language model that adds or reuses topics one document at a time, then merging and dropping topics, then a language model that assigns every document with a supporting quote."
      />
    </FigureFrame>
  )
}
