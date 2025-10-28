import { Link } from "react-router-dom";

export default function Home() {
  return (
    <main>
      {/* Hero Kısmı */}
      <section
        style={{
          height: "100vh", // ekranın tamamını kapla
          width: "100%", 
          display: "flex",
          flexDirection: "column",
          justifyContent: "center",
          alignItems: "flex-start", // 👈 sola hizala
          padding: "60px 80px", // soldan biraz boşluk bırak
          backgroundImage: "url('/indir.jpg')", 
          backgroundSize: "cover",
          backgroundPosition: "center",
          backgroundRepeat: "no-repeat",
          color: "#000",
        }}
      >
        <h1 style={{ textAlign: "left" }}>Pilling Segmentasyon Demo</h1>
        <p style={{ maxWidth: "600px", margin: "16px 0", textAlign: "left" }}>
          Kumaş üzerindeki pilling bölgelerini yapay zeka ile tespit edip maske
          ve overlay gösteriyoruz.
        </p>
        <div style={{ marginTop: 20, textAlign: "left" }}>
          <Link to="/test">
            <button style={btnBlack}>Teste Geç</button>
          </Link>
          <a href="#steps">
            <button style={btnBlack}>Nasıl Çalışır?</button>
          </a>
        </div>
      </section>

      {/* 4 Adım kısmı */}
      <section
        id="steps"
        style={{
          background: "linear-gradient(180deg, #f8f9ff 0%, #e9ecef 100%)",
          minHeight: "100vh",
          padding: "80px 20px",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        <h2>Sistem Nasıl Çalışır?</h2>
        <p>Pilling tespiti süreci 4 basit adımda gerçekleşir.</p>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: "24px",
            maxWidth: "900px",
            margin: "40px auto",
          }}
        >
          <Step
            title="1. Görüntüyü Yükle"
            desc="Kumaş görüntünü sisteme yükle veya sürükleyip bırak."
          />
          <Step
            title="2. Model Çalışır"
            desc="Yapay zeka modeli görüntüyü işleyerek pilling bölgelerini bulur."
          />
          <Step
            title="3. Sonucu Gör"
            desc="Maske ve overlay görselleri otomatik olarak oluşturulur."
          />
          <Step
            title="4. Analiz Et"
            desc="Elde edilen sonuçlardan pilling yoğunluğunu analiz edebilirsin."
          />
        </div>
      </section>
    </main>
  );
}

function Step({ title, desc }) {
  return (
    <div
      style={{
        background: "#fff",
        padding: "20px",
        borderRadius: "12px",
        boxShadow: "0 4px 12px rgba(0,0,0,0.15)",
      }}
    >
      <h3>{title}</h3>
      <p>{desc}</p>
    </div>
  );
}

const btnBlack = {
  padding: "10px 16px",
  margin: "0 8px",
  background: "#111",
  color: "#fff",
  border: 0,
  borderRadius: "8px",
  cursor: "pointer",
};
