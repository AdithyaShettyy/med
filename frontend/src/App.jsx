import { useState } from "react";
import "./App.css";

function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setResult(null);
      setError(null);
    }
  };

  const handleUpload = async () => {
    if (!file) {
      setError("Please select a file first");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setLoading(true);
    setError(null);

    try {
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Server error: ${response.status}`);
      }

      const data = await response.json();
      
      if (data.status === "error") {
        throw new Error(data.message || "Backend processing error");
      }
      
      setResult(data);
    } catch (err) {
      setError(err.message || "Error connecting to backend");
      console.error("Backend error:", err);
    } finally {
      setLoading(false);
    }
  };

  // Helper function to format confidence properly
  const getConfidenceValue = (confidence) => {
    if (!confidence && confidence !== 0) return "N/A";
    
    // If confidence is already > 100, it was multiplied. Divide back
    if (confidence > 100) {
      return Math.round(confidence).toFixed(0);
    }
    
    // If it's between 0-1, multiply by 100
    if (confidence <= 1) {
      return Math.round(confidence * 100).toFixed(0);
    }
    
    // Otherwise it's already 0-100
    return Math.round(confidence).toFixed(0);
  };

  return (
    <div style={styles.container}>
      <div style={styles.header}>
        <h1 style={styles.title}>MedForge</h1>
        <p style={styles.subtitle}>Document Authenticity Analysis</p>
      </div>

      {/* Upload Section */}
      <div style={styles.card}>
        <h2 style={styles.cardTitle}>Upload Document</h2>
        
        <div style={styles.inputContainer}>
          <label style={styles.label}>
            <input
              type="file"
              onChange={handleFileChange}
              accept="image/*,.pdf"
              style={styles.fileInput}
            />
            <span style={styles.inputLabel}>
              {file ? "✓ File selected" : "Choose file (Image or PDF)"}
            </span>
          </label>
        </div>

        {file && (
          <div style={styles.fileName}>
            <strong>Selected file:</strong> {file.name}
          </div>
        )}

        <button
          style={{
            ...styles.button,
            opacity: loading ? 0.6 : 1,
            cursor: loading ? "not-allowed" : "pointer",
          }}
          onClick={handleUpload}
          disabled={loading || !file}
        >
          {loading ? "Analyzing..." : "Analyze Document"}
        </button>

        {error && <div style={styles.error}>{error}</div>}
      </div>

      {/* Results Section */}
      {result && (
        <div style={styles.resultCard}>
          <h2 style={styles.resultTitle}>Analysis Results</h2>

          {/* Status */}
          <div style={styles.statusContainer}>
            <div
              style={{
                ...styles.statusBox,
                backgroundColor:
                  result.status === "REAL" ? "#d4edda" : "#f8d7da",
              }}
            >
              <p style={styles.statusLabel}>Status:</p>
              <p
                style={{
                  ...styles.statusValue,
                  color: result.status === "REAL" ? "#155724" : "#721c24",
                }}
              >
                {result.status}
              </p>
            </div>

            {result.confidence !== undefined && result.confidence !== null && (
              <div style={styles.confidenceBox}>
                <p style={styles.statusLabel}>Confidence:</p>
                <p style={styles.statusValue}>
                  {getConfidenceValue(result.confidence)}%
                </p>
              </div>
            )}
          </div>

          {/* Verdict Details */}
          {(result.final_score !== undefined || result.verdict_votes !== undefined) && (
            <div style={styles.verdictBox}>
              {result.final_score !== undefined && (
                <p style={{ margin: "5px 0" }}><strong>Final Score:</strong> {(result.final_score * 100).toFixed(2)}%</p>
              )}
              {result.verdict_votes !== undefined && (
                <p style={{ margin: "5px 0" }}><strong>Verdict Votes:</strong> {result.verdict_votes}/{result.verdict_votes_total || 3}</p>
              )}
            </div>
          )}

          {/* Model Scores */}
          {result.models && Object.keys(result.models).length > 0 && (
            <div style={styles.section}>
              <h3 style={styles.sectionTitle}>Model Scores</h3>
              <div style={styles.modelsGrid}>
                {Object.entries(result.models).map(([key, value]) => (
                  <div key={key} style={styles.modelItem}>
                    <span style={styles.modelKey}>{key}:</span>
                    <span style={styles.modelValue}>
                      {value === null || value === undefined
                        ? "N/A"
                        : typeof value === "number"
                        ? value.toFixed(4)
                        : JSON.stringify(value)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* OCR Text */}
          {result.ocr_text && (
            <div style={styles.section}>
              <h3 style={styles.sectionTitle}>Extracted Text (OCR)</h3>
              <div style={styles.textBox}>
                {typeof result.ocr_text === "string"
                  ? result.ocr_text
                      .split("\n")
                      .map((line, idx) => (
                        line.trim() && <div key={idx}>{line}</div>
                      ))
                  : JSON.stringify(result.ocr_text)}
              </div>
              <p style={styles.textNote}>Note: OCR text extraction may contain formatting variations depending on document quality</p>
            </div>
          )}

          {/* Heatmap */}
          {result.heatmap_path ? (
            <div style={styles.section}>
              <h3 style={styles.sectionTitle}>Heatmap Visualization</h3>
              <div style={styles.imageContainer}>
                <img
                  src={`http://127.0.0.1:8000/${result.heatmap_path}`}
                  alt="Analysis heatmap"
                  style={styles.image}
                  onError={(e) => {
                    e.target.style.display = "none";
                    e.target.parentElement.innerHTML +=
                      '<p style="color: #999; margin: 10px 0;">Heatmap image unavailable</p>';
                  }}
                  onLoad={(e) => {
                    console.log("Heatmap loaded successfully:", result.heatmap_path);
                  }}
                />
              </div>
            </div>
          ) : (
            <div style={styles.section}>
              <h3 style={styles.sectionTitle}>Anomaly Detection</h3>
              <div style={styles.infoBox}>
                {result.anomalies ? (
                  <>
                    <p><strong>Anomalies Found:</strong> {result.anomalies.count}</p>
                    <p><strong>Score:</strong> {(result.anomalies.overall_score * 100).toFixed(2)}%</p>
                    <p><strong>Regions:</strong> {result.anomalies.regions}</p>
                  </>
                ) : (
                  <p>✅ No anomalies detected - Document appears authentic</p>
                )}
              </div>
            </div>
          )}

          {/* New Analysis Button */}
          <button
            style={{
              ...styles.button,
              marginTop: "20px",
              backgroundColor: "#6c757d",
            }}
            onClick={() => {
              setFile(null);
              setResult(null);
              setError(null);
            }}
          >
            Analyze Another Document
          </button>
        </div>
      )}
    </div>
  );
}

const styles = {
  container: {
    minHeight: "100vh",
    padding: "20px",
    fontFamily:
      "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif",
    backgroundColor: "#f5f7fa",
  },
  header: {
    textAlign: "center",
    marginBottom: "40px",
  },
  title: {
    fontSize: "36px",
    fontWeight: "700",
    color: "#1a3a52",
    margin: "0 0 8px 0",
  },
  subtitle: {
    fontSize: "14px",
    color: "#7a8a99",
    margin: "0",
  },
  card: {
    background: "#fff",
    padding: "30px",
    borderRadius: "8px",
    boxShadow: "0 1px 3px rgba(0, 0, 0, 0.12)",
    maxWidth: "500px",
    margin: "0 auto 30px",
  },
  cardTitle: {
    fontSize: "18px",
    fontWeight: "600",
    color: "#1a3a52",
    marginTop: "0",
    marginBottom: "20px",
  },
  inputContainer: {
    marginBottom: "20px",
  },
  label: {
    display: "block",
    cursor: "pointer",
  },
  fileInput: {
    display: "none",
  },
  inputLabel: {
    display: "block",
    padding: "12px",
    border: "2px solid #e1e8ed",
    borderRadius: "6px",
    textAlign: "center",
    color: "#7a8a99",
    fontSize: "14px",
    transition: "all 0.3s ease",
  },
  fileName: {
    fontSize: "13px",
    color: "#28a745",
    marginBottom: "15px",
    padding: "10px",
    backgroundColor: "#f0f9f5",
    borderRadius: "4px",
  },
  button: {
    width: "100%",
    padding: "12px",
    border: "none",
    backgroundColor: "#007bff",
    color: "white",
    borderRadius: "6px",
    fontSize: "14px",
    fontWeight: "600",
    cursor: "pointer",
    transition: "background-color 0.3s ease",
  },
  error: {
    marginTop: "12px",
    padding: "12px",
    backgroundColor: "#fff3cd",
    color: "#856404",
    borderRadius: "4px",
    fontSize: "13px",
    border: "1px solid #ffc107",
  },
  resultCard: {
    background: "#fff",
    padding: "30px",
    borderRadius: "8px",
    boxShadow: "0 1px 3px rgba(0, 0, 0, 0.12)",
    maxWidth: "700px",
    margin: "0 auto",
  },
  resultTitle: {
    fontSize: "22px",
    fontWeight: "600",
    color: "#1a3a52",
    marginTop: "0",
    marginBottom: "25px",
    borderBottom: "2px solid #e1e8ed",
    paddingBottom: "12px",
  },
  statusContainer: {
    display: "flex",
    gap: "15px",
    marginBottom: "25px",
    flexWrap: "wrap",
  },
  statusBox: {
    flex: "1",
    minWidth: "150px",
    padding: "15px",
    borderRadius: "6px",
    textAlign: "center",
  },
  confidenceBox: {
    flex: "1",
    minWidth: "150px",
    padding: "15px",
    backgroundColor: "#e7f3ff",
    borderRadius: "6px",
    textAlign: "center",
  },
  verdictBox: {
    backgroundColor: "#f0f4f8",
    padding: "12px 15px",
    borderRadius: "6px",
    fontSize: "13px",
    color: "#1a3a52",
    marginBottom: "20px",
    border: "1px solid #d0dce5",
  },
  statusLabel: {
    margin: "0 0 5px 0",
    fontSize: "12px",
    fontWeight: "600",
    color: "#666",
    textTransform: "uppercase",
    letterSpacing: "0.5px",
  },
  statusValue: {
    margin: "0",
    fontSize: "24px",
    fontWeight: "700",
  },
  section: {
    marginBottom: "25px",
  },
  sectionTitle: {
    fontSize: "14px",
    fontWeight: "600",
    color: "#1a3a52",
    marginTop: "0",
    marginBottom: "12px",
    textTransform: "uppercase",
    letterSpacing: "0.5px",
  },
  modelsGrid: {
    backgroundColor: "#f9fafb",
    padding: "12px",
    borderRadius: "6px",
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))",
    gap: "12px",
  },
  modelItem: {
    display: "flex",
    justifyContent: "space-between",
    padding: "8px",
    fontSize: "13px",
    borderBottom: "1px solid #e1e8ed",
  },
  modelKey: {
    fontWeight: "600",
    color: "#1a3a52",
  },
  modelValue: {
    color: "#7a8a99",
    fontFamily: "monospace",
  },
  textBox: {
    backgroundColor: "#f9fafb",
    padding: "15px",
    borderRadius: "6px",
    fontSize: "13px",
    lineHeight: "1.6",
    color: "#333",
    maxHeight: "200px",
    overflowY: "auto",
    border: "1px solid #e1e8ed",
    whiteSpace: "pre-wrap",
    wordBreak: "break-word",
    fontFamily: "monospace",
  },
  textNote: {
    fontSize: "12px",
    color: "#999",
    marginTop: "8px",
    fontStyle: "italic",
  },
  imageContainer: {
    backgroundColor: "#f9fafb",
    padding: "12px",
    borderRadius: "6px",
    textAlign: "center",
  },
  infoBox: {
    backgroundColor: "#e8f5e9",
    padding: "15px",
    borderRadius: "6px",
    border: "1px solid #4caf50",
    fontSize: "14px",
    lineHeight: "1.8",
    color: "#2e7d32",
  },
  image: {
    maxWidth: "100%",
    borderRadius: "4px",
    maxHeight: "400px",
  },
};

export default App;
