import { useState } from "react";

export default function TestPage() {
  const [file, setFile] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleFileChange = (e) => {
    console.log("📂 Dosya seçildi:", e.target.files[0]);
    setFile(e.target.files[0]);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    console.log("📂 Dosya sürükle-bırak ile geldi:", e.dataTransfer.files[0]);
    setFile(e.dataTransfer.files[0]);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const handleSubmit = async () => {
    if (!file) {
      alert("Lütfen bir dosya yükleyin!");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    console.log("🚀 Backend'e istek gönderiliyor. Dosya:", file.name);

    try {
      setLoading(true);
      const res = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        body: formData,
      });

      console.log("📡 Backend'ten yanıt alındı. Status:", res.status);

      if (!res.ok) {
        const errText = await res.text();
        console.error("❌ Backend hata cevabı:", errText);
        throw new Error("Sunucu hatası!");
      }

      const data = await res.json();
      console.log("✅ Backend JSON cevabı:", data);

      setResults(data);
    } catch (err) {
      console.error("🔥 Fetch sırasında hata:", err);
      alert("Dosya gönderilirken hata oluştu!");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div
      style={{
        minHeight: "100vh",
        background: "linear-gradient(180deg,#f8f9ff,#e9ecef)",
        display: "flex",
        justifyContent: "center",
        alignItems: "center",
        padding: "40px",
      }}
    >
      <div
        style={{
          width: "800px",
          background: "#fff",
          padding: "40px",
          borderRadius: "12px",
          boxShadow: "0 4px 20px rgba(0,0,0,0.1)",
        }}
      >
        <h2>Pilling Görüntüsü Yükle</h2>
        <p>Görüntüyü yüklemek için kutucuğa tıklayın veya sürükleyip bırakın.</p>

        {/* Upload Alanı */}
        <div
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          style={{
            border: "2px dashed #999",
            borderRadius: "8px",
            padding: "40px",
            textAlign: "center",
            marginBottom: "20px",
            background: "#fafafa",
            cursor: "pointer",
          }}
          onClick={() => document.getElementById("fileInput").click()}
        >
          <input
            id="fileInput"
            type="file"
            onChange={handleFileChange}
            style={{ display: "none" }}
          />
          <p>
            {file
              ? `Seçilen dosya: ${file.name}`
              : "Yüklemek için tıklayın veya sürükleyip bırakın"}
          </p>
        </div>

        <button
          onClick={handleSubmit}
          style={{
            padding: "12px 24px",
            background: "#6c63ff",
            color: "#fff",
            border: "none",
            borderRadius: "8px",
            cursor: "pointer",
          }}
        >
          {loading ? "Analiz Ediliyor..." : "Analize Gönder"}
        </button>

        {/* Sonuçları Göster */}
        {results && (
          <div style={{ marginTop: "30px" }}>
            <h3>Sonuçlar</h3>
            <div style={{ display: "flex", gap: "20px", marginTop: "20px" }}>
              <div>
                <h4>Mask</h4>
                <img
                  src={`http://127.0.0.1:5000${results.mask}`}
                  alt="Mask"
                  style={{
                    maxWidth: "350px",
                    borderRadius: "8px",
                    border: "1px solid #ccc",
                  }}
                />
                <a
                  href={`http://127.0.0.1:5000${results.mask}`}
                  download={`${file.name}_mask.png`}
                  style={{
                    display: "inline-block",
                    marginTop: "10px",
                    padding: "8px 16px",
                    background: "#6c63ff",
                    color: "#fff",
                    borderRadius: "6px",
                    textDecoration: "none",
                    fontWeight: "bold",
                    textAlign: "center",
                  }}
                >
                  İndir
                </a>
              </div>
              <div>
                <h4>Overlay</h4>
                <img
                  src={`http://127.0.0.1:5000${results.overlay}`}
                  alt="Overlay"
                  style={{
                    maxWidth: "350px",
                    borderRadius: "8px",
                    border: "1px solid #ccc",
                  }}
                />
                <a
                  href={`http://127.0.0.1:5000${results.overlay}`}
                  download={`${file.name}_overlay.png`}
                  style={{
                    display: "inline-block",
                    marginTop: "10px",
                    padding: "8px 16px",
                    background: "#6c63ff",
                    color: "#fff",
                    borderRadius: "6px",
                    textDecoration: "none",
                    fontWeight: "bold",
                    textAlign: "center",
                  }}
                >
                  İndir
                </a>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
