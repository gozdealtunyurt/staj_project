export default function About() {
  const techs = [
    { name: "React", color: "#000" },
    { name: "Flask", color: "#000" },
    { name: "PyTorch", color: "#000" },
    { name: "Albumentations", color: "#000" },
  ];

  return (
    <main style={{ padding: "60px 20px", background: "linear-gradient(135deg,rgb(91, 91, 94),rgb(191, 190, 194))", color: "white", minHeight: "100vh" }}>
      <h1 style={{ textAlign: "center" }}>Kullanılan Teknolojiler</h1>
      <p style={{ textAlign: "center", marginBottom: "40px" }}>
        Projemizde modern teknolojiler kullanarak güçlü bir yapay zeka tabanlı pilling tespit sistemi geliştirdik.
      </p>
      <div style={{ display: "flex", justifyContent: "center", gap: "24px", flexWrap: "wrap" }}>
        {techs.map((t, i) => (
          <div key={i} style={{ background: "rgba(247, 235, 235, 0.1)", padding: "20px 40px", borderRadius: "12px", fontWeight: "600", fontSize: "18px" }}>
            <span style={{ color: t.color }}>{t.name}</span>
          </div>
        ))}
      </div>
    </main>
  );
}
 