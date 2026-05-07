import { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

const API_BASE_URL = "http://127.0.0.1:8000";
const ACCEPTED_INPUT = "image/*,.pdf";

const SECTION_TITLES = {
  overview: "Overview",
  models: "Model Signals",
  document: "Document Intelligence",
  evidence: "Evidence",
  explainability: "Explainability",
  raw: "Raw Output",
};

const MODEL_LABELS = {
  forgery: "Forgery Detector",
  comofod: "Copy-Move Detector",
  embedding: "Handwriting Embedding",
};

const MODULE_SCORE_LABELS = {
  image: "Image",
  ocr: "OCR vs PDF",
  metadata: "Metadata",
  structure: "Structure",
};

const TOKEN_REGEX = /\d+\.\d+|\d+|[a-z]+/gi;
const MAX_TOKEN_PREVIEW = 400;

function normalizeToPercent(value) {
  if (value === null || value === undefined) {
    return null;
  }

  const numeric = Number(value);
  if (Number.isNaN(numeric)) {
    return null;
  }

  const normalized = numeric <= 1 ? numeric * 100 : numeric;
  return Math.max(0, Math.min(100, normalized));
}

function formatPercent(value, digits = 1) {
  const normalized = normalizeToPercent(value);
  if (normalized === null) {
    return "N/A";
  }
  return `${normalized.toFixed(digits)}%`;
}

function formatScore(value, digits = 4) {
  if (value === null || value === undefined) {
    return "N/A";
  }
  const numeric = Number(value);
  if (Number.isNaN(numeric)) {
    return String(value);
  }
  return numeric.toFixed(digits);
}

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) {
    return "N/A";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let unitIndex = 0;
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex += 1;
  }
  return `${value.toFixed(2)} ${units[unitIndex]}`;
}

function normalizeText(value) {
  if (!value) {
    return "";
  }
  return String(value)
    .toLowerCase()
    .replace(/[^a-z0-9\s.]/g, " ")
    .replace(/(?<!\d)\.(?!\d)/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenizeNormalizedText(value) {
  const normalized = normalizeText(value);
  if (!normalized) {
    return [];
  }
  return normalized.match(TOKEN_REGEX) || [];
}

function buildMismatchFlags(spans, side, length) {
  const flags = new Array(length).fill(null);
  if (!Array.isArray(spans)) {
    return flags;
  }

  spans.forEach((span) => {
    if (!span) {
      return;
    }
    const start = Number(side === "pdf" ? span.pdf_start : span.ocr_start);
    const end = Number(side === "pdf" ? span.pdf_end : span.ocr_end);
    if (Number.isNaN(start) || Number.isNaN(end)) {
      return;
    }
    for (let index = start; index < end && index < length; index += 1) {
      if (index >= 0) {
        flags[index] = span.type || "word_mismatch";
      }
    }
  });

  return flags;
}

function toHeatmapUrl(path) {
  if (!path) {
    return null;
  }

  const cleanedPath = String(path).replace(/^\/+/, "");
  return `${API_BASE_URL}/${cleanedPath}`;
}

function App() {
  const fileInputRef = useRef(null);

  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [dragActive, setDragActive] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activeSection, setActiveSection] = useState("overview");

  useEffect(() => {
    if (!file || !file.type.startsWith("image/")) {
      setPreviewUrl("");
      return undefined;
    }

    const url = URL.createObjectURL(file);
    setPreviewUrl(url);

    return () => {
      URL.revokeObjectURL(url);
    };
  }, [file]);

  const confidencePercent = useMemo(
    () => normalizeToPercent(result?.confidence),
    [result],
  );
  const finalScorePercent = useMemo(
    () => normalizeToPercent(result?.final_score),
    [result],
  );

  const resultTone = useMemo(() => {
    if (!result?.status) {
      return "unknown";
    }
    const status = String(result.status).toUpperCase();
    if (status === "REAL") {
      return "real";
    }
    if (status === "SUSPICIOUS") {
      return "suspicious";
    }
    return "unknown";
  }, [result]);

  const modelEntries = useMemo(
    () => Object.entries(result?.models || {}),
    [result],
  );

  const moduleScoreEntries = useMemo(
    () => Object.entries(result?.module_scores || {}),
    [result],
  );

  const contributionEntries = useMemo(
    () => Object.entries(result?.contribution || {}),
    [result],
  );

  const explanationList = useMemo(() => {
    if (Array.isArray(result?.explanations) && result.explanations.length > 0) {
      return result.explanations;
    }
    if (Array.isArray(result?.explanation)) {
      return result.explanation;
    }
    return [];
  }, [result]);

  const availableSections = useMemo(() => {
    if (!result) {
      return ["overview"];
    }

    const sections = ["overview"];

    if (modelEntries.length > 0) {
      sections.push("models");
    }

    if (result.file_type === "image" || result.file_type === "pdf") {
      sections.push("document");
    }

    if (
      result.heatmap_path ||
      result.anomalies ||
      (Array.isArray(result.pages) && result.pages.length > 0)
    ) {
      sections.push("evidence");
    }

    if (
      result.module_scores ||
      result.explanation ||
      result.explanations ||
      result.ocr_pdf_comparison
    ) {
      sections.push("explainability");
    }

    sections.push("raw");
    return sections;
  }, [result, modelEntries.length]);

  useEffect(() => {
    if (!availableSections.includes(activeSection)) {
      setActiveSection(availableSections[0]);
    }
  }, [activeSection, availableSections]);

  const pipelineSteps = useMemo(
    () => [
      {
        title: "Input Intake",
        detail: file ? "File attached" : "Waiting for file",
        state: file ? "done" : "idle",
      },
      {
        title: "Model Inference",
        detail: loading ? "Running multi-model pipeline" : "Awaiting analysis",
        state: loading ? "active" : result ? "done" : "idle",
      },
      {
        title: "Signal Fusion",
        detail: result ? "Final vote computed" : "Pending result",
        state: loading ? "active" : result ? "done" : "idle",
      },
      {
        title: "Output Assembly",
        detail: result ? "Sections rendered" : "No output yet",
        state: result ? "done" : "idle",
      },
    ],
    [file, loading, result],
  );

  const selectFile = (selectedFile) => {
    if (!selectedFile) {
      return;
    }

    setFile(selectedFile);
    setResult(null);
    setError(null);
    setActiveSection("overview");
  };

  const handleFileInputChange = (event) => {
    const selectedFile = event.target.files?.[0];
    selectFile(selectedFile);
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    setDragActive(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    setDragActive(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragActive(false);

    const selectedFile = event.dataTransfer.files?.[0];
    selectFile(selectedFile);
  };

  const resetWorkspace = () => {
    setFile(null);
    setResult(null);
    setError(null);
    setActiveSection("overview");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleUpload = async () => {
    if (!file) {
      setError("Please select an image or PDF file first.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Backend returned HTTP ${response.status}`);
      }

      const payload = await response.json();

      if (payload.status === "error") {
        throw new Error(payload.message || "Backend processing error");
      }

      setResult(payload);
      setActiveSection("overview");
    } catch (uploadError) {
      setError(uploadError.message || "Failed to connect to backend");
      console.error("MedForge upload error", uploadError);
    } finally {
      setLoading(false);
    }
  };

  const meterValue = confidencePercent ?? finalScorePercent ?? 0;
  const heatmapUrl = toHeatmapUrl(result?.heatmap_path);
  const anomalyHeatmapPercent = normalizeToPercent(result?.anomalies?.overall_score);
  const isHeatmapZeroPercent = Boolean(heatmapUrl) && anomalyHeatmapPercent === 0;
  const pipelineWarningText = String(result?.pipeline_warning || "");
  const isStructuralFailureOrFallback =
    result?.pdf_type === "structural_only" ||
    (/structural\s+analysis/i.test(pipelineWarningText) &&
      /fail|failed|failure/i.test(pipelineWarningText));
  const forceSuspiciousVerdict =
    isHeatmapZeroPercent || isStructuralFailureOrFallback;
  const displayedStatus = forceSuspiciousVerdict
    ? "SUSPICIOUS"
    : result?.status || "UNKNOWN";
  const displayedResultTone = forceSuspiciousVerdict ? "suspicious" : resultTone;
  const tamperingAnalysis = result?.tampering_analysis;
  const tamperingFlags = Array.isArray(tamperingAnalysis?.flags)
    ? tamperingAnalysis.flags
    : [];
  const ocrComparison = result?.ocr_pdf_comparison;
  const mismatchScorePercent = useMemo(
    () => normalizeToPercent(ocrComparison?.mismatch_score ?? result?.mismatch_score),
    [ocrComparison, result],
  );
  const mismatchSpans = useMemo(
    () => (Array.isArray(ocrComparison?.mismatch_spans)
      ? ocrComparison.mismatch_spans
      : []),
    [ocrComparison],
  );
  const pdfTokens = useMemo(() => {
    if (Array.isArray(ocrComparison?.pdf_tokens) && ocrComparison.pdf_tokens.length) {
      return ocrComparison.pdf_tokens;
    }
    return tokenizeNormalizedText(ocrComparison?.normalized_pdf_text || "");
  }, [ocrComparison]);
  const ocrTokens = useMemo(() => {
    if (Array.isArray(ocrComparison?.ocr_tokens) && ocrComparison.ocr_tokens.length) {
      return ocrComparison.ocr_tokens;
    }
    return tokenizeNormalizedText(ocrComparison?.normalized_ocr_text || "");
  }, [ocrComparison]);

  const renderTokenStream = (tokens, side) => {
    if (!Array.isArray(tokens) || tokens.length === 0) {
      return <p className="mf-muted">No tokens available.</p>;
    }

    const previewTokens = tokens.slice(0, MAX_TOKEN_PREVIEW);
    const flags = buildMismatchFlags(mismatchSpans, side, previewTokens.length);

    return (
      <>
        <div className="mf-token-stream">
          {previewTokens.map((token, index) => {
            const tokenType = flags[index];
            const className = tokenType
              ? `mf-token mf-token-${tokenType}`
              : "mf-token";
            return (
              <span key={`${side}-${index}`} className={className}>
                {token}
              </span>
            );
          })}
        </div>
        {tokens.length > MAX_TOKEN_PREVIEW && (
          <p className="mf-muted mf-token-limit">
            Showing first {MAX_TOKEN_PREVIEW} tokens.
          </p>
        )}
      </>
    );
  };

  return (
    <div className="mf-app">
      <div className="mf-backdrop-grid" />
      <div className="mf-orb mf-orb-one" />
      <div className="mf-orb mf-orb-two" />
      <div className="mf-orb mf-orb-three" />

      <main className="mf-shell">
        <header className="mf-surface mf-hero">
          <p className="mf-kicker">Forensic Intelligence Workspace</p>
          <h1>MedForge Analysis Studio</h1>
          <p>
            Advanced authenticity screening for medical documents with dedicated
            sections for upload intake, model output, OCR, PDF metadata, and
            forensic evidence.
          </p>
          <div className="mf-hero-tags">
            <span>Vision Ensemble</span>
            <span>OCR Extraction</span>
            <span>Digital + Scanned PDFs</span>
            <span>Heatmap Evidence</span>
          </div>
        </header>

        <section className="mf-layout">
          <aside className="mf-surface mf-control-panel">
            <div className="mf-panel-heading">
              <h2>Input Dock</h2>
              <p>Load a file and run the full backend pipeline.</p>
            </div>

            <div
              className={`mf-upload-zone ${dragActive ? "is-dragging" : ""}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
            >
              <input
                ref={fileInputRef}
                type="file"
                className="mf-hidden-input"
                accept={ACCEPTED_INPUT}
                onChange={handleFileInputChange}
              />

              <p className="mf-upload-lead">Drop image or PDF here</p>
              <p className="mf-upload-subtext">
                Or choose file manually and stream it to the MedForge API.
              </p>

              <div className="mf-upload-actions">
                <button
                  type="button"
                  className="mf-btn mf-btn-primary"
                  onClick={() => fileInputRef.current?.click()}
                >
                  Choose File
                </button>
                <button
                  type="button"
                  className="mf-btn mf-btn-ghost"
                  onClick={resetWorkspace}
                  disabled={!file && !result && !error}
                >
                  Reset
                </button>
              </div>
            </div>

            {file && (
              <div className="mf-file-card">
                <div>
                  <span className="mf-caption">Selected File</span>
                  <h3>{file.name}</h3>
                </div>
                <div className="mf-file-metadata">
                  <p>
                    <span>Type</span>
                    <strong>{file.type || "Unknown"}</strong>
                  </p>
                  <p>
                    <span>Size</span>
                    <strong>{formatBytes(file.size)}</strong>
                  </p>
                </div>
              </div>
            )}

            {previewUrl && (
              <figure className="mf-preview-card">
                <img src={previewUrl} alt="Selected input preview" />
                <figcaption>Input preview</figcaption>
              </figure>
            )}

            {error && <div className="mf-alert">{error}</div>}

            <button
              type="button"
              className={`mf-btn mf-btn-primary mf-analyze-button ${
                loading ? "is-loading" : ""
              }`}
              onClick={handleUpload}
              disabled={loading || !file}
            >
              {loading && <span className="mf-spinner" aria-hidden="true" />}
              {loading ? "Running Full Analysis" : "Run Full Analysis"}
            </button>

            <div className="mf-stepper">
              <h3>Pipeline Status</h3>
              <div className="mf-step-list">
                {pipelineSteps.map((step) => (
                  <article key={step.title} className={`mf-step ${step.state}`}>
                    <span className="mf-step-dot" aria-hidden="true" />
                    <div>
                      <p className="mf-step-title">{step.title}</p>
                      <p className="mf-step-detail">{step.detail}</p>
                    </div>
                  </article>
                ))}
              </div>
            </div>

            <div className="mf-supported">
              <h3>Supported Inputs</h3>
              <p>Images: JPG, JPEG, PNG, BMP, TIFF</p>
              <p>Documents: Digital PDF and scanned PDF</p>
            </div>
          </aside>

          <section className="mf-surface mf-results-panel">
            {!result ? (
              <div className="mf-empty-state">
                <h2>Output Sections Ready</h2>
                <p>
                  Upload a file to unlock dedicated result sections for model
                  signals, document intelligence, evidence, and raw response.
                </p>
                <div className="mf-empty-grid">
                  <article>
                    <h3>Overview</h3>
                    <p>Final verdict, confidence meter, and voting summary.</p>
                  </article>
                  <article>
                    <h3>Model Signals</h3>
                    <p>Forgery, CoMoFoD, and embedding score cards.</p>
                  </article>
                  <article>
                    <h3>Document Intelligence</h3>
                    <p>OCR blocks or PDF metadata and page-level insights.</p>
                  </article>
                  <article>
                    <h3>Evidence</h3>
                    <p>Heatmap visuals and anomaly summaries.</p>
                  </article>
                </div>
              </div>
            ) : (
              <>
                <div className={`mf-verdict-banner ${displayedResultTone}`}>
                  <div>
                    <p className="mf-overline">Primary Verdict</p>
                    <h2>{displayedStatus}</h2>
                    <p className="mf-verdict-description">
                      {displayedResultTone === "real"
                        ? "Signals indicate low forgery likelihood for this input."
                        : displayedResultTone === "suspicious"
                        ? "Multiple indicators flagged potential manipulation."
                        : "Verdict information is incomplete."}
                    </p>
                  </div>

                  <div
                    className="mf-meter"
                    style={{ "--meter-value": `${meterValue}%` }}
                    aria-label="Confidence meter"
                  >
                    <div className="mf-meter-inner">
                      <strong>{meterValue.toFixed(0)}%</strong>
                      <span>confidence</span>
                    </div>
                  </div>
                </div>

                <div className="mf-metric-grid">
                  <article>
                    <span>Final Score</span>
                    <strong>{formatPercent(result.final_score, 2)}</strong>
                  </article>
                  <article>
                    <span>Confidence</span>
                    <strong>{formatPercent(result.confidence, 1)}</strong>
                  </article>
                  <article>
                    <span>Votes</span>
                    <strong>
                      {result.verdict_votes ?? "N/A"}/
                      {result.verdict_votes_total ?? "N/A"}
                    </strong>
                  </article>
                  <article>
                    <span>Input Type</span>
                    <strong>{(result.file_type || "unknown").toUpperCase()}</strong>
                  </article>
                  {result.file_type === "pdf" && (
                    <article>
                      <span>PDF Tampering</span>
                      <strong>{formatPercent(tamperingAnalysis?.score, 1)}</strong>
                    </article>
                  )}
                </div>

                <nav className="mf-section-tabs" aria-label="Result sections">
                  {availableSections.map((section) => (
                    <button
                      key={section}
                      type="button"
                      className={
                        activeSection === section ? "is-active" : ""
                      }
                      onClick={() => setActiveSection(section)}
                    >
                      {SECTION_TITLES[section]}
                    </button>
                  ))}
                </nav>

                {activeSection === "overview" && (
                  <section className="mf-section">
                    <h3>Overview</h3>
                    {result.pipeline_warning && (
                      <p className="mf-warning" role="status">
                        {result.pipeline_warning}
                      </p>
                    )}
                    <div className="mf-overview-grid">
                      <article>
                        <span>File Name</span>
                        <strong>{result.file_name || file?.name || "N/A"}</strong>
                      </article>
                      <article>
                        <span>PDF Type</span>
                        <strong>{result.pdf_type || "Not PDF"}</strong>
                      </article>
                      <article>
                        <span>Pages Count</span>
                        <strong>{result.pages_count ?? "N/A"}</strong>
                      </article>
                      <article>
                        <span>Suspicious Pages</span>
                        <strong>
                          {result.pages_flagged_as_suspicious ?? "N/A"}
                        </strong>
                      </article>
                    </div>
                  </section>
                )}

                {activeSection === "models" && (
                  <section className="mf-section">
                    <h3>Model Signals</h3>
                    {modelEntries.length === 0 ? (
                      <p className="mf-muted">No model output available for this input.</p>
                    ) : (
                      <div className="mf-model-grid">
                        {modelEntries.map(([modelKey, modelValue], index) => {
                          const scorePercent = normalizeToPercent(modelValue) ?? 0;
                          return (
                            <article
                              key={modelKey}
                              className="mf-model-card"
                              style={{ animationDelay: `${index * 80}ms` }}
                            >
                              <div className="mf-model-head">
                                <span>{MODEL_LABELS[modelKey] || modelKey}</span>
                                <strong>{formatScore(modelValue)}</strong>
                              </div>
                              <div className="mf-progress-track" aria-hidden="true">
                                <span style={{ width: `${scorePercent}%` }} />
                              </div>
                              <p>{formatPercent(modelValue, 1)} suspicious score</p>
                            </article>
                          );
                        })}
                      </div>
                    )}
                  </section>
                )}

                {activeSection === "document" && (
                  <section className="mf-section">
                    <h3>Document Intelligence</h3>

                    {result.file_type === "pdf" && (
                      <article className="mf-block">
                        <h4>Structural Tampering Analysis</h4>
                        <div className="mf-anomaly-grid">
                          <p>
                            <span>Tampering score</span>
                            <strong>{formatPercent(tamperingAnalysis?.score, 1)}</strong>
                          </p>
                          <p>
                            <span>Flags found</span>
                            <strong>{tamperingFlags.length}</strong>
                          </p>
                          <p>
                            <span>Object count</span>
                            <strong>
                              {tamperingAnalysis?.metadata?.object_count ?? "N/A"}
                            </strong>
                          </p>
                          <p>
                            <span>Font count</span>
                            <strong>
                              {tamperingAnalysis?.metadata?.font_count ?? "N/A"}
                            </strong>
                          </p>
                        </div>

                        <div className="mf-chip-row" style={{ marginTop: "0.65rem" }}>
                          {tamperingFlags.length > 0 ? (
                            tamperingFlags.map((flag) => (
                              <span className="mf-chip" key={flag}>
                                {flag}
                              </span>
                            ))
                          ) : (
                            <span className="mf-chip">No structural anomalies flagged</span>
                          )}
                        </div>

                        <div className="mf-overview-grid" style={{ marginTop: "0.65rem" }}>
                          <article>
                            <span>Creator</span>
                            <strong>
                              {tamperingAnalysis?.metadata?.creator || "Unknown"}
                            </strong>
                          </article>
                          <article>
                            <span>Producer</span>
                            <strong>
                              {tamperingAnalysis?.metadata?.producer || "Unknown"}
                            </strong>
                          </article>
                          <article>
                            <span>Creation Date</span>
                            <strong>
                              {tamperingAnalysis?.metadata?.creation_date || "Unknown"}
                            </strong>
                          </article>
                          <article>
                            <span>Modification Date</span>
                            <strong>
                              {tamperingAnalysis?.metadata?.modification_date ||
                                "Unknown"}
                            </strong>
                          </article>
                        </div>

                        <div style={{ marginTop: "0.65rem" }}>
                          <h4 style={{ marginBottom: "0.45rem" }}>Embedded Text (Preview)</h4>
                          {tamperingAnalysis?.metadata?.embedded_text ? (
                            <pre className="mf-ocr-box">
                              {tamperingAnalysis.metadata.embedded_text}
                            </pre>
                          ) : (
                            <p className="mf-muted">No embedded text extracted.</p>
                          )}
                        </div>
                      </article>
                    )}

                    {result.file_type === "image" && (
                      <div className="mf-stack">
                        <article className="mf-block">
                          <h4>OCR Extraction</h4>
                          {result.ocr_text ? (
                            <pre className="mf-ocr-box">{result.ocr_text}</pre>
                          ) : (
                            <p className="mf-muted">
                              No OCR content extracted from this image.
                            </p>
                          )}
                        </article>

                        <article className="mf-block">
                          <h4>Anomaly Summary</h4>
                          {result.anomalies ? (
                            <div className="mf-anomaly-grid">
                              <p>
                                <span>Regions flagged</span>
                                <strong>{result.anomalies.count}</strong>
                              </p>
                              <p>
                                <span>Overall anomaly</span>
                                <strong>
                                  {formatPercent(result.anomalies.overall_score, 1)}
                                </strong>
                              </p>
                              <p>
                                <span>Regions tracked</span>
                                <strong>{result.anomalies.regions}</strong>
                              </p>
                            </div>
                          ) : (
                            <p className="mf-muted">No handwriting anomalies detected.</p>
                          )}
                        </article>
                      </div>
                    )}

                    {result.file_type === "pdf" && result.pdf_type === "digital" && (
                      <div className="mf-stack">
                        <article className="mf-block">
                          <h4>Metadata Signals</h4>
                          <div className="mf-overview-grid">
                            <article>
                              <span>Creator</span>
                              <strong>
                                {result.pdf_analysis?.metadata?.creator || "Unknown"}
                              </strong>
                            </article>
                            <article>
                              <span>Producer</span>
                              <strong>
                                {result.pdf_analysis?.metadata?.producer || "Unknown"}
                              </strong>
                            </article>
                            <article>
                              <span>Creation Date</span>
                              <strong>
                                {result.pdf_analysis?.metadata?.creation_date || "Unknown"}
                              </strong>
                            </article>
                            <article>
                              <span>Modification Date</span>
                              <strong>
                                {result.pdf_analysis?.metadata?.modification_date ||
                                  "Unknown"}
                              </strong>
                            </article>
                          </div>
                        </article>

                        <article className="mf-block">
                          <h4>Risk Notes</h4>
                          <div className="mf-chip-row">
                            <span className="mf-chip">
                              Risk level: {
                                result.pdf_analysis?.metadata_analysis?.risk_level ||
                                "unknown"
                              }
                            </span>
                            <span className="mf-chip">
                              Encrypted: {result.pdf_analysis?.structure?.is_encrypted
                                ? "yes"
                                : "no"}
                            </span>
                          </div>
                          <ul className="mf-note-list">
                            {(result.pdf_analysis?.metadata_analysis?.reasons || []).map(
                              (reason, index) => (
                                <li key={`${reason}-${index}`}>{reason}</li>
                              ),
                            )}
                            {(result.pdf_analysis?.structure?.notes || []).map(
                              (note, index) => (
                                <li key={`${note}-${index}`}>{note}</li>
                              ),
                            )}
                          </ul>
                        </article>
                      </div>
                    )}

                    {result.file_type === "pdf" && result.pdf_type === "scanned" && (
                      <div className="mf-stack">
                        <article className="mf-block">
                          <h4>Page-Level Intelligence</h4>
                          {Array.isArray(result.pages) && result.pages.length > 0 ? (
                            <div className="mf-page-list">
                              {result.pages.map((page, index) => {
                                const pageScore = normalizeToPercent(
                                  page.final_score ??
                                    page.confidence ??
                                    page.predictions?.ensemble,
                                );

                                return (
                                  <article key={`page-${index}`} className="mf-page-card">
                                    <header>
                                      <strong>
                                        Page {page.page_number || index + 1}
                                      </strong>
                                      <span>{page.status || page.verdict || "processed"}</span>
                                    </header>
                                    <p>
                                      Score: {pageScore === null
                                        ? "N/A"
                                        : `${pageScore.toFixed(1)}%`}
                                    </p>
                                    {page.error && <p>Error: {page.error}</p>}
                                  </article>
                                );
                              })}
                            </div>
                          ) : (
                            <p className="mf-muted">
                              Page-level details are unavailable in this response.
                            </p>
                          )}
                        </article>
                      </div>
                    )}
                  </section>
                )}

                {activeSection === "evidence" && (
                  <section className="mf-section">
                    <h3>Evidence</h3>

                    {heatmapUrl ? (
                      <article className="mf-block">
                        <h4>Heatmap Visualization</h4>
                        <div className="mf-heatmap-frame">
                          <img
                            src={heatmapUrl}
                            alt="Forgery heatmap"
                            onError={(event) => {
                              event.currentTarget.style.display = "none";
                            }}
                          />
                        </div>
                      </article>
                    ) : (
                      <article className="mf-block">
                        <h4>Heatmap Visualization</h4>
                        <p className="mf-muted">
                          No heatmap image is available for this output.
                        </p>
                      </article>
                    )}

                    <article className="mf-block">
                      <h4>Anomaly Evidence</h4>
                      {result.anomalies ? (
                        <div className="mf-anomaly-grid">
                          <p>
                            <span>Count</span>
                            <strong>{result.anomalies.count}</strong>
                          </p>
                          <p>
                            <span>Score</span>
                            <strong>
                              {formatPercent(result.anomalies.overall_score, 1)}
                            </strong>
                          </p>
                          <p>
                            <span>Regions</span>
                            <strong>{result.anomalies.regions}</strong>
                          </p>
                        </div>
                      ) : (
                        <p className="mf-muted">
                          No anomaly payload provided in backend response.
                        </p>
                      )}
                    </article>
                  </section>
                )}

                {activeSection === "explainability" && (
                  <section className="mf-section">
                    <h3>Explainability</h3>

                    <div className="mf-stack">
                      <article className="mf-block">
                        <h4>Module-wise Scores</h4>
                        {moduleScoreEntries.length === 0 ? (
                          <p className="mf-muted">No module scores available.</p>
                        ) : (
                          <div className="mf-model-grid">
                            {moduleScoreEntries.map(([key, value], index) => {
                              const scorePercent = normalizeToPercent(value) ?? 0;
                              return (
                                <article
                                  key={key}
                                  className="mf-model-card"
                                  style={{ animationDelay: `${index * 60}ms` }}
                                >
                                  <div className="mf-model-head">
                                    <span>{MODULE_SCORE_LABELS[key] || key}</span>
                                    <strong>{formatScore(value)}</strong>
                                  </div>
                                  <div className="mf-progress-track" aria-hidden="true">
                                    <span style={{ width: `${scorePercent}%` }} />
                                  </div>
                                  <p>{formatPercent(value, 1)} suspicious score</p>
                                </article>
                              );
                            })}
                          </div>
                        )}
                      </article>

                      <article className="mf-block">
                        <h4>Contribution Summary</h4>
                        {contributionEntries.length === 0 ? (
                          <p className="mf-muted">No contribution data available.</p>
                        ) : (
                          <div className="mf-chip-row">
                            {contributionEntries.map(([key, value]) => (
                              <span className="mf-chip" key={key}>
                                {MODULE_SCORE_LABELS[key] || key}: {value}
                              </span>
                            ))}
                          </div>
                        )}
                      </article>

                      <article className="mf-block">
                        <h4>Why this result?</h4>
                        {explanationList.length > 0 ? (
                          <ul className="mf-note-list">
                            {explanationList.map((item, index) => (
                              <li key={`ex-${index}`}>{item}</li>
                            ))}
                          </ul>
                        ) : (
                          <p className="mf-muted">No explanation available.</p>
                        )}
                      </article>

                      <article className="mf-block">
                        <h4>OCR vs PDF Text</h4>
                        <div className="mf-compare-grid">
                          <div>
                            <span className="mf-caption">OCR Text</span>
                            <pre className="mf-ocr-box">
                              {ocrComparison?.ocr_text || "No OCR text"}
                            </pre>
                          </div>
                          <div>
                            <span className="mf-caption">Embedded PDF Text</span>
                            <pre className="mf-ocr-box">
                              {ocrComparison?.pdf_text || "No embedded text"}
                            </pre>
                          </div>
                        </div>
                      </article>

                      <article className="mf-block">
                        <h4>Token-Level Comparison (Normalized)</h4>
                        <div className="mf-compare-grid">
                          <div>
                            <span className="mf-caption">OCR Tokens</span>
                            {renderTokenStream(ocrTokens, "ocr")}
                          </div>
                          <div>
                            <span className="mf-caption">PDF Tokens</span>
                            {renderTokenStream(pdfTokens, "pdf")}
                          </div>
                        </div>
                      </article>

                      <article className="mf-block">
                        <h4>Mismatch Highlights</h4>
                        {mismatchScorePercent !== null && (
                          <p className="mf-mismatch-score">
                            Mismatch score: {mismatchScorePercent.toFixed(1)}%
                          </p>
                        )}
                        {ocrComparison?.mismatches &&
                        ocrComparison.mismatches.length > 0 ? (
                          <div className="mf-mismatch-list">
                            {ocrComparison.mismatches.map((item, index) => (
                              <div key={`mm-${index}`} className="mf-mismatch-card">
                                <div className="mf-mismatch-meta">
                                  <span
                                    className={`mf-mismatch-type ${
                                      item.type || "word_mismatch"
                                    }`}
                                  >
                                    {item.type || "mismatch"}
                                  </span>
                                </div>
                                <span>PDF: {item.pdf || "(empty)"}</span>
                                <span>OCR: {item.ocr || "(empty)"}</span>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <p className="mf-muted">No mismatches detected.</p>
                        )}
                      </article>
                    </div>
                  </section>
                )}

                {activeSection === "raw" && (
                  <section className="mf-section">
                    <h3>Raw API Output</h3>
                    <pre className="mf-raw-json">{JSON.stringify(result, null, 2)}</pre>
                  </section>
                )}
              </>
            )}
          </section>
        </section>
      </main>
    </div>
  );
}

export default App;