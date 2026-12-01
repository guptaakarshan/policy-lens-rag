export interface PolicyDocument {
  document_id: string
  filename: string
  size_bytes: number
  created_at: string
  chunk_count: number
  fallback_used: boolean
  indexing_latency_ms: number
}

export interface Citation {
  number: number
  filename: string
  page_number: number | null
  end_page: number | null
  text: string
  chunk_id: string
  rrf_score: number
}

export interface ChatResponse {
  document_id: string
  answer: string
  citations: Citation[]
  diagnostics: {
    candidate_count: number
    selected_count: number
    reranking_status: string
    reranking_latency_ms: number
    retrieval_latency_ms: number
  }
  generation_latency_ms: number
  total_latency_ms: number
}

export interface PolicyChunk {
  chunk_id: string
  metadata: {
    heading_hierarchy?: string[]
    subheading?: string | null
    main_heading?: string | null
  }
}

export interface Turn {
  id: number
  question: string
  response?: ChatResponse
  error?: string
}

